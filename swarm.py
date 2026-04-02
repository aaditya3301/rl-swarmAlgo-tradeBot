"""
Swarm Orchestrator
====================
Spawns N agents, manages rate limits, triggers RL adaptation.
NOT a central controller - agents run independently.
This just handles lifecycle and shared resources.
"""

import asyncio
import signal
import sys
import time
import logging
from datetime import datetime, timezone
from typing import List, Dict

from pybit.unified_trading import HTTP

import config
from pheromone import PheromoneBoard
from agent import TradingAgent
from rl_engine import RLEngine

# =====================================================================
# LOGGING
# =====================================================================

def setup_logging():
    logger = logging.getLogger("swarm")
    logger.setLevel(getattr(logging, config.LOG_LEVEL))
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler(
        stream=open(sys.stdout.fileno(), mode="w", encoding="utf-8", closefd=False)
    )
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    fh = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Also configure sub-loggers
    for name in ["swarm.agent", "swarm.rl"]:
        sub = logging.getLogger(name)
        sub.setLevel(getattr(logging, config.LOG_LEVEL))
        sub.addHandler(ch)
        sub.addHandler(fh)

    return logger

log = setup_logging()


# =====================================================================
# SWARM
# =====================================================================

class Swarm:
    def __init__(self):
        self.client = HTTP(
            demo=config.DEMO,
            api_key=config.API_KEY,
            api_secret=config.API_SECRET,
        )

        # Shared resources (ant colony infrastructure)
        self.board = PheromoneBoard(
            max_signals=config.PHEROMONE_WINDOW,
            decay=config.PHEROMONE_DECAY,
        )
        self.order_semaphore = asyncio.Semaphore(config.MAX_ORDERS_PER_SEC)
        self.option_chain_cache: Dict = {"options": [], "fetched_at": 0}

        # RL engine
        self.rl = RLEngine(self.board, self.client)

        # Agents
        self.agents: List[TradingAgent] = []
        for i in range(config.NUM_AGENTS):
            agent = TradingAgent(
                agent_id=i,
                client=self.client,
                board=self.board,
                order_semaphore=self.order_semaphore,
                option_chain_cache=self.option_chain_cache,
            )
            self.agents.append(agent)

        # Global tracking
        self.all_trades: List[Dict] = []
        self.running = False
        self.total_trades = 0
        self.last_rl_at_trade = 0

    # -----------------------------------------------------------------
    # SETUP
    # -----------------------------------------------------------------

    def setup(self):
        log.info("Verifying account...")

        if "YOUR_API" in config.API_KEY:
            log.error("Set your API keys in config.py")
            sys.exit(1)

        try:
            resp = self.client.get_wallet_balance(accountType="UNIFIED")
            if resp["retCode"] == 0:
                equity = resp["result"]["list"][0].get("totalEquity", "0")
                available = resp["result"]["list"][0].get("totalAvailableBalance", "0")
                log.info(f"Equity: ${float(equity):,.2f} | Available: ${float(available):,.2f}")
            else:
                log.error(f"Wallet error: {resp['retMsg']}")
                sys.exit(1)
        except Exception as e:
            log.error(f"Account error: {e}")
            sys.exit(1)

    # -----------------------------------------------------------------
    # SHARED DATA: Option chain + underlying price
    # -----------------------------------------------------------------

    def refresh_chain(self):
        """Fetch option chain once, shared by all agents."""
        now = time.time()
        if now - self.option_chain_cache["fetched_at"] < 60:
            return

        try:
            all_opts = []
            cursor = ""
            while True:
                params = {"category": "option", "baseCoin": config.BASE_COIN, "limit": 1000}
                if cursor:
                    params["cursor"] = cursor
                resp = self.client.get_instruments_info(**params)
                if resp["retCode"] != 0:
                    break
                all_opts.extend(resp["result"]["list"])
                cursor = resp["result"].get("nextPageCursor", "")
                if not cursor:
                    break

            self.option_chain_cache["options"] = all_opts
            self.option_chain_cache["fetched_at"] = now
            log.info(f"Option chain refreshed: {len(all_opts)} contracts")
        except Exception as e:
            log.warning(f"Chain refresh error: {e}")

    def get_underlying_price(self) -> float:
        try:
            resp = self.client.get_tickers(
                category="linear", symbol=f"{config.BASE_COIN}USDT"
            )
            if resp["retCode"] == 0 and resp["result"]["list"]:
                return float(resp["result"]["list"][0]["lastPrice"])
        except Exception as e:
            log.warning(f"Price error: {e}")
        return 0.0

    # -----------------------------------------------------------------
    # AGENT RUNNER
    # -----------------------------------------------------------------

    async def run_agent_loop(self, agent: TradingAgent):
        """
        Run one agent continuously. Each agent has its own async loop.
        Staggered start to avoid rate limit bursts.
        """
        # Stagger start: each agent waits agent_id * stagger seconds
        await asyncio.sleep(agent.agent_id * config.AGENT_STAGGER_SEC)

        log.info(f"[A{agent.agent_id:>2}] Started (params: {agent.get_params()})")

        while self.running:
            try:
                # Safety: global trade limit
                if self.total_trades >= config.MAX_DAILY_TRADES_TOTAL:
                    await asyncio.sleep(60)
                    continue

                # Safety: global loss limit
                global_pnl = await self.board.get_global_pnl()
                if global_pnl <= -config.MAX_DAILY_LOSS_USDT:
                    await asyncio.sleep(60)
                    continue

                # Get shared market data
                price = self.get_underlying_price()
                if price <= 0:
                    await asyncio.sleep(5)
                    continue

                # Refresh chain (shared)
                self.refresh_chain()

                # --- PHEROMONE READ: Check nearby winners before trading ---
                nearby = await self.board.get_nearby_winners(agent.get_params(), limit=3)
                if nearby and len(nearby) >= 2:
                    # Subtle local adaptation: if nearby winners have different params,
                    # nudge slightly toward them (small learning rate)
                    avg_tp = sum(s.params.get("tp_pct", 6) for s in nearby) / len(nearby)
                    avg_sl = sum(s.params.get("sl_pct", 2) for s in nearby) / len(nearby)
                    p = agent.get_params()
                    # Nudge 5% toward nearby winners
                    lr = 0.05
                    p["tp_pct"] = round(p["tp_pct"] + lr * (avg_tp - p["tp_pct"]), 1)
                    p["sl_pct"] = round(p["sl_pct"] + lr * (avg_sl - p["sl_pct"]), 1)
                    # Clamp
                    lo_tp, hi_tp = config.PARAM_BOUNDS["tp_pct"]
                    lo_sl, hi_sl = config.PARAM_BOUNDS["sl_pct"]
                    p["tp_pct"] = max(lo_tp, min(hi_tp, p["tp_pct"]))
                    p["sl_pct"] = max(lo_sl, min(hi_sl, p["sl_pct"]))
                    agent.set_params(p)

                # --- EXECUTE TRADE ---
                trade = await agent.run_one_cycle(price)

                if trade:
                    self.all_trades.append(trade)
                    self.total_trades += 1

                    # Check if RL adaptation should trigger
                    total = await self.board.get_total_trades()
                    if total - self.last_rl_at_trade >= config.RL_EVAL_EVERY_N_TRADES:
                        self.last_rl_at_trade = total
                        await self.rl.adapt(self.agents)

                # Cooldown
                await asyncio.sleep(config.COOLDOWN_AFTER_TRADE_SEC)

            except Exception as e:
                log.error(f"[A{agent.agent_id:>2}] Loop error: {e}")
                await asyncio.sleep(10)

    # -----------------------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------------------

    def print_summary(self):
        log.info("")
        log.info("=" * 80)
        log.info("  SWARM SESSION SUMMARY")
        log.info("=" * 80)

        if not self.all_trades:
            log.info("  No trades executed.")
            log.info("=" * 80)
            return

        # Global stats
        total_pnl = sum(t["net_pnl"] for t in self.all_trades)
        total_trades = len(self.all_trades)
        wins = sum(1 for t in self.all_trades if t["net_pnl"] >= 0)
        losses = total_trades - wins
        win_rate = (wins / total_trades * 100) if total_trades > 0 else 0

        log.info(f"  Total Trades:   {total_trades}")
        log.info(f"  Wins / Losses:  {wins}W / {losses}L ({win_rate:.0f}% win rate)")
        log.info(f"  TOTAL PnL:      ${total_pnl:.4f}")
        log.info("")

        # Per-agent breakdown
        agent_stats = {}
        for t in self.all_trades:
            aid = t["agent_id"]
            if aid not in agent_stats:
                agent_stats[aid] = {"trades": 0, "pnl": 0.0, "wins": 0}
            agent_stats[aid]["trades"] += 1
            agent_stats[aid]["pnl"] += t["net_pnl"]
            if t["net_pnl"] >= 0:
                agent_stats[aid]["wins"] += 1

        # Sort by PnL
        sorted_agents = sorted(agent_stats.items(), key=lambda x: x[1]["pnl"], reverse=True)

        log.info(f"  {'Agent':<8} {'Trades':<8} {'W/L':<8} {'PnL':<12} {'Params'}")
        log.info(f"  {'-'*8} {'-'*8} {'-'*8} {'-'*12} {'-'*40}")

        for aid, stats in sorted_agents:
            agent = next((a for a in self.agents if a.agent_id == aid), None)
            params_str = ""
            if agent:
                p = agent.get_params()
                params_str = (
                    f"tp={p['tp_pct']} sl={p['sl_pct']} "
                    f"off={p['strike_offset']} exp={p['min_hours_to_expiry']}h"
                )
            l = stats["trades"] - stats["wins"]
            marker = "+" if stats["pnl"] >= 0 else ""
            log.info(
                f"  A{aid:<6} {stats['trades']:<8} "
                f"{stats['wins']}W/{l}L   "
                f"{marker}${stats['pnl']:<10.4f}  {params_str}"
            )

        log.info("")

        # Trade-by-trade log
        log.info(f"  {'#':<4} {'Time':<10} {'Agent':<7} {'Net PnL':<12} {'CALL':<20} {'PUT':<20}")
        log.info(f"  {'-'*4} {'-'*10} {'-'*7} {'-'*12} {'-'*20} {'-'*20}")

        for i, t in enumerate(self.all_trades, 1):
            call_str = "---"
            put_str = "---"
            if t.get("call_entry"):
                call_str = f"${t['call_entry']:.0f}->${(t['call_exit'] or 0):.0f}"
            if t.get("put_entry"):
                put_str = f"${t['put_entry']:.0f}->${(t['put_exit'] or 0):.0f}"

            m = "+" if t["net_pnl"] >= 0 else ""
            log.info(
                f"  {i:<4} {t['time']:<10} A{t['agent_id']:<5} "
                f"{m}${t['net_pnl']:<10.4f}  {call_str:<20} {put_str}"
            )

        log.info("=" * 80)

    # -----------------------------------------------------------------
    # MAIN
    # -----------------------------------------------------------------

    async def run(self):
        log.info("=" * 80)
        log.info("  SWARM OPTIONS TRADING SYSTEM")
        log.info(f"  Agents: {config.NUM_AGENTS} | Underlying: {config.BASE_COIN}")
        log.info(f"  Architecture: Ant Colony (local context + shared pheromone board)")
        log.info(f"  RL: Capital shift + Parameter mutation every {config.RL_EVAL_EVERY_N_TRADES} trades")
        log.info(f"  Initial params: TP={config.INITIAL_PARAMS['tp_pct']}% SL={config.INITIAL_PARAMS['sl_pct']}%")
        log.info(f"  Env: {'DEMO' if config.DEMO else 'MAINNET'}")
        log.info("=" * 80)

        self.setup()

        # Initial market regime detection
        await self.rl.update_market_regime()

        self.running = True

        def shutdown(sig, frame):
            log.info("Shutdown signal received - closing all positions...")
            self.running = False

        signal.signal(signal.SIGINT, shutdown)
        signal.signal(signal.SIGTERM, shutdown)

        # Launch all agents as concurrent tasks
        tasks = [
            asyncio.create_task(self.run_agent_loop(agent))
            for agent in self.agents
        ]

        log.info(f"All {config.NUM_AGENTS} agents launched (staggered by {config.AGENT_STAGGER_SEC}s)")

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            pass
        finally:
            self.print_summary()
            log.info("Swarm shutdown complete")


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    swarm = Swarm()
    asyncio.run(swarm.run())
