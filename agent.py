"""
Trading Agent - One Ant in the Colony
========================================
Each agent:
  - Has its own LOCAL parameters (TP, SL, strike, expiry)
  - Reads from the pheromone board (shared context)
  - Deposits trade results onto the board
  - Adapts slightly based on nearby winners
  - Has NO knowledge of the global state or other agents' internals
"""

import asyncio
import time
import logging
from typing import Optional, Dict, List
from datetime import datetime, timezone

from pybit.unified_trading import HTTP

import config
from pheromone import PheromoneBoard, TradeSignal

log = logging.getLogger("swarm.agent")


# =====================================================================
# Re-export helpers used by agents
# =====================================================================

class LegStatus:
    PENDING = "PENDING"
    ACTIVE = "ACTIVE"
    TP_HIT = "TP_HIT"
    SL_HIT = "SL_HIT"
    CLOSED = "CLOSED"
    FAILED = "FAILED"


class OptionLeg:
    def __init__(self, symbol: str, option_type: str, strike: float):
        self.symbol = symbol
        self.option_type = option_type
        self.strike = strike
        self.order_id: Optional[str] = None
        self.status = LegStatus.PENDING
        self.entry_premium: Optional[float] = None
        self.current_bid: Optional[float] = None
        self.qty_filled: float = 0.0

    @property
    def pnl_pct(self) -> Optional[float]:
        if self.entry_premium and self.current_bid and self.entry_premium > 0:
            return ((self.current_bid - self.entry_premium) / self.entry_premium) * 100
        return None

    @property
    def pnl_usd(self) -> float:
        if self.entry_premium and self.current_bid:
            return (self.current_bid - self.entry_premium) * self.qty_filled
        return 0.0


class TradingAgent:
    def __init__(
        self,
        agent_id: int,
        client: HTTP,
        board: PheromoneBoard,
        order_semaphore: asyncio.Semaphore,
        option_chain_cache: Dict,
    ):
        self.agent_id = agent_id
        self.client = client
        self.board = board
        self._sem = order_semaphore
        self._chain_cache = option_chain_cache  # Shared, not per-agent

        # Local parameters (start identical, RL diverges)
        self._params = dict(config.INITIAL_PARAMS)
        self.capital_weight = 1.0

        # Current trade state
        self.call_leg: Optional[OptionLeg] = None
        self.put_leg: Optional[OptionLeg] = None
        self.trade_entry_time: Optional[float] = None
        self.is_trading = False

        # Local stats
        self.local_trade_count = 0
        self.local_pnl = 0.0

    # -----------------------------------------------------------------
    # PARAM ACCESS
    # -----------------------------------------------------------------

    def get_params(self) -> Dict:
        return dict(self._params)

    def set_params(self, params: Dict):
        for k, v in params.items():
            if k in self._params:
                self._params[k] = v

    @property
    def tag(self) -> str:
        return f"[A{self.agent_id:>2}]"

    # -----------------------------------------------------------------
    # STRIKE / EXPIRY SELECTION
    # -----------------------------------------------------------------

    def find_contracts(self, underlying_price: float) -> tuple:
        """Find best CALL and PUT from shared option chain cache."""
        chain = self._chain_cache.get("options", [])
        if not chain or underlying_price <= 0:
            return None, None

        offset = self._params["strike_offset"]
        min_hours = self._params["min_hours_to_expiry"]
        now_ms = int(time.time() * 1000)
        min_expiry_ms = now_ms + (min_hours * 3600 * 1000)

        # Group by expiry
        expiries = {}
        for opt in chain:
            if opt["status"] != "Trading":
                continue
            delivery = int(opt["deliveryTime"])
            if delivery <= min_expiry_ms:
                continue
            expiries.setdefault(delivery, []).append(opt)

        if not expiries:
            return None, None

        chosen_expiry = min(expiries.keys())
        contracts = expiries[chosen_expiry]

        target_call = underlying_price + offset
        target_put = underlying_price - offset

        calls = [o for o in contracts if o["optionsType"] == "Call"]
        puts = [o for o in contracts if o["optionsType"] == "Put"]

        best_call = min(calls, key=lambda o: abs(self._strike(o) - target_call)) if calls else None
        best_put = min(puts, key=lambda o: abs(self._strike(o) - target_put)) if puts else None

        return best_call, best_put

    @staticmethod
    def _strike(opt: Dict) -> float:
        return float(opt["symbol"].split("-")[2])

    # -----------------------------------------------------------------
    # ORDER EXECUTION (rate-limited via semaphore)
    # -----------------------------------------------------------------

    async def _place_buy(self, symbol: str, qty: str) -> Optional[dict]:
        """Buy option with rate limiting."""
        async with self._sem:
            try:
                # Get ask price first
                resp = self.client.get_tickers(category="option", symbol=symbol)
                if resp["retCode"] != 0 or not resp["result"]["list"]:
                    return None

                tick = resp["result"]["list"][0]
                ask = float(tick.get("ask1Price") or 0)
                bid = float(tick.get("bid1Price") or 0)

                if ask <= 0:
                    return None

                spread_pct = ((ask - bid) / ask * 100) if bid > 0 else 99

                link_id = f"s{self.agent_id}-{int(time.time()*1000)}"

                resp = self.client.place_order(
                    category="option",
                    symbol=symbol,
                    side="Buy",
                    orderType="Limit",
                    qty=qty,
                    price=str(ask),
                    timeInForce="GTC",
                    orderLinkId=link_id,
                )

                if resp["retCode"] != 0:
                    log.warning(f"{self.tag} Buy failed: {resp['retMsg']}")
                    return None

                return {
                    "orderId": resp["result"]["orderId"],
                    "ask": ask,
                    "bid": bid,
                    "spread_pct": spread_pct,
                }
            except Exception as e:
                log.warning(f"{self.tag} Buy error: {e}")
                return None

    async def _place_sell(self, symbol: str, qty: str) -> Optional[str]:
        """Sell option with rate limiting."""
        async with self._sem:
            try:
                link_id = f"s{self.agent_id}-c-{int(time.time()*1000)}"
                resp = self.client.place_order(
                    category="option",
                    symbol=symbol,
                    side="Sell",
                    orderType="Market",
                    qty=qty,
                    timeInForce="IOC",
                    reduceOnly=True,
                    orderLinkId=link_id,
                )
                if resp["retCode"] == 0:
                    return resp["result"]["orderId"]
                log.warning(f"{self.tag} Sell failed: {resp['retMsg']}")
            except Exception as e:
                log.warning(f"{self.tag} Sell error: {e}")
            return None

    def _get_fill_price(self, order_id: str) -> Optional[float]:
        """Get fill price of an order."""
        try:
            resp = self.client.get_order_history(category="option", orderId=order_id)
            if resp["retCode"] == 0 and resp["result"]["list"]:
                order = resp["result"]["list"][0]
                avg = float(order.get("avgPrice") or 0)
                if avg > 0 and order.get("orderStatus") == "Filled":
                    return avg
        except Exception:
            pass
        return None

    # -----------------------------------------------------------------
    # MAIN TRADE CYCLE
    # -----------------------------------------------------------------

    async def run_one_cycle(self, underlying_price: float) -> Optional[Dict]:
        """
        Execute one complete trade cycle:
        1. Find contracts
        2. Buy CALL + PUT
        3. Monitor premiums
        4. Close on TP/SL/timeout
        5. Deposit result to pheromone board
        
        Returns trade record dict or None if no trade.
        """
        if self.is_trading:
            return None

        self.is_trading = True
        tp = self._params["tp_pct"]
        sl = self._params["sl_pct"]
        timeout = self._params["trade_duration_sec"]
        qty = self._params["order_qty"]

        # Scale qty by capital weight
        effective_qty = qty  # Keep as string, capital_weight affects future iterations

        try:
            # 1. Find contracts
            call_info, put_info = self.find_contracts(underlying_price)
            if not call_info or not put_info:
                return None

            call_sym = call_info["symbol"]
            put_sym = put_info["symbol"]

            log.info(
                f"{self.tag} ENTRY: C={call_sym.split('-')[2]} P={put_sym.split('-')[2]} "
                f"tp={tp}% sl={sl}% timeout={timeout}s"
            )

            # 2. Buy CALL
            call_result = await self._place_buy(call_sym, effective_qty)
            if not call_result:
                return None

            # 3. Buy PUT
            put_result = await self._place_buy(put_sym, effective_qty)
            if not put_result:
                # Rollback call
                await self._place_sell(call_sym, effective_qty)
                return None

            # 4. Create legs
            self.call_leg = OptionLeg(call_sym, "Call", self._strike(call_info))
            self.call_leg.order_id = call_result["orderId"]

            self.put_leg = OptionLeg(put_sym, "Put", self._strike(put_info))
            self.put_leg.order_id = put_result["orderId"]

            self.trade_entry_time = time.time()

            # 5. Wait for fills
            await asyncio.sleep(2)
            for attempt in range(4):
                all_filled = True
                for leg in [self.call_leg, self.put_leg]:
                    if leg.status != LegStatus.PENDING:
                        continue
                    fill = self._get_fill_price(leg.order_id)
                    if fill and fill > 0:
                        leg.entry_premium = fill
                        leg.qty_filled = float(effective_qty)
                        leg.status = LegStatus.ACTIVE
                    else:
                        all_filled = False
                if all_filled:
                    break
                await asyncio.sleep(1.5)

            # Cancel unfilled
            for leg in [self.call_leg, self.put_leg]:
                if leg.status == LegStatus.PENDING:
                    try:
                        self.client.cancel_order(
                            category="option", symbol=leg.symbol, orderId=leg.order_id
                        )
                    except Exception:
                        pass
                    leg.status = LegStatus.FAILED

            active = [l for l in [self.call_leg, self.put_leg] if l.status == LegStatus.ACTIVE]
            if not active:
                return None

            # 6. Monitor loop
            while True:
                elapsed = time.time() - self.trade_entry_time

                for leg in [self.call_leg, self.put_leg]:
                    if leg.status != LegStatus.ACTIVE:
                        continue

                    # Get current bid
                    try:
                        resp = self.client.get_tickers(category="option", symbol=leg.symbol)
                        if resp["retCode"] == 0 and resp["result"]["list"]:
                            tick = resp["result"]["list"][0]
                            bid = float(tick.get("bid1Price") or 0)
                            mark = float(tick.get("markPrice") or 0)
                            leg.current_bid = bid if bid > 0 else mark
                    except Exception:
                        continue

                    pnl = leg.pnl_pct
                    if pnl is None:
                        continue

                    # TP/SL check
                    if pnl >= tp:
                        await self._close_leg(leg, "TP")
                    elif pnl <= -sl:
                        await self._close_leg(leg, "SL")

                # Timeout check
                if elapsed >= timeout:
                    for leg in [self.call_leg, self.put_leg]:
                        if leg.status == LegStatus.ACTIVE:
                            try:
                                resp = self.client.get_tickers(category="option", symbol=leg.symbol)
                                if resp["retCode"] == 0 and resp["result"]["list"]:
                                    bid = float(resp["result"]["list"][0].get("bid1Price") or 0)
                                    if bid > 0:
                                        leg.current_bid = bid
                            except Exception:
                                pass
                            await self._close_leg(leg, "TIMEOUT")

                # Check if all done
                all_done = all(
                    l.status != LegStatus.ACTIVE
                    for l in [self.call_leg, self.put_leg]
                )
                if all_done:
                    break

                await asyncio.sleep(1.5)

            # 7. Compute results and deposit pheromone
            call_pnl = self.call_leg.pnl_usd if self.call_leg else 0
            put_pnl = self.put_leg.pnl_usd if self.put_leg else 0
            net_pnl = call_pnl + put_pnl

            self.local_pnl += net_pnl
            self.local_trade_count += 1

            # Deposit signal to pheromone board
            signal = TradeSignal(
                agent_id=self.agent_id,
                timestamp=time.time(),
                params=self.get_params(),
                pnl=net_pnl,
                call_pnl=call_pnl,
                put_pnl=put_pnl,
            )
            await self.board.deposit_signal(signal)

            trade_record = {
                "agent_id": self.agent_id,
                "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                "call_sym": self.call_leg.symbol if self.call_leg else None,
                "put_sym": self.put_leg.symbol if self.put_leg else None,
                "call_entry": self.call_leg.entry_premium if self.call_leg else None,
                "call_exit": self.call_leg.current_bid if self.call_leg else None,
                "call_status": self.call_leg.status if self.call_leg else None,
                "put_entry": self.put_leg.entry_premium if self.put_leg else None,
                "put_exit": self.put_leg.current_bid if self.put_leg else None,
                "put_status": self.put_leg.status if self.put_leg else None,
                "call_pnl": call_pnl,
                "put_pnl": put_pnl,
                "net_pnl": net_pnl,
                "params": self.get_params(),
            }

            log.info(
                f"{self.tag} DONE: net=${net_pnl:+.4f} "
                f"(C=${call_pnl:+.4f} P=${put_pnl:+.4f}) | "
                f"cumulative=${self.local_pnl:.4f}"
            )

            return trade_record

        except Exception as e:
            log.error(f"{self.tag} Cycle error: {e}")
            return None

        finally:
            self.call_leg = None
            self.put_leg = None
            self.trade_entry_time = None
            self.is_trading = False

    async def _close_leg(self, leg: OptionLeg, reason: str):
        """Close a single option leg."""
        order_id = await self._place_sell(leg.symbol, str(leg.qty_filled))
        if order_id:
            leg.status = reason
            log.debug(
                f"{self.tag} {leg.option_type} {reason}: "
                f"${leg.entry_premium:.0f}->${leg.current_bid:.0f}"
            )
