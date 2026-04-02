"""
RL Engine - Swarm Adaptation Layer
=====================================
Runs periodically (not continuously). Not a central controller.
Think of it as "environmental pressure" that causes the swarm to evolve.

1. Market Regime Detection - reads price data, updates pheromone board
2. Capital Shift - top agents get more capital, bottom agents get less
3. Mutation - bottom agents copy winning params + Gaussian noise
"""

import random
import logging
import statistics
from typing import Dict, List, Optional, TYPE_CHECKING

from pybit.unified_trading import HTTP

import config
from pheromone import (
    PheromoneBoard, MarketRegime, Volatility, Trend, AgentScore
)

if TYPE_CHECKING:
    from agent import TradingAgent

log = logging.getLogger("swarm.rl")


class RLEngine:
    def __init__(self, board: PheromoneBoard, client: HTTP):
        self.board = board
        self.client = client
        self.adaptation_count = 0
        self._price_history: List[float] = []

    # -----------------------------------------------------------------
    # MARKET REGIME DETECTION
    # -----------------------------------------------------------------

    async def update_market_regime(self):
        """
        Detect current market regime from recent price action.
        Writes to pheromone board so all agents can read it.
        """
        try:
            resp = self.client.get_kline(
                category="linear",
                symbol=f"{config.BASE_COIN}USDT",
                interval="1",
                limit=config.REGIME_LOOKBACK_CANDLES,
            )

            if resp["retCode"] != 0:
                return

            candles = resp["result"]["list"]
            if len(candles) < 5:
                return

            # Candles are newest-first: [open, high, low, close, volume, turnover]
            closes = [float(c[4]) for c in candles]
            highs = [float(c[2]) for c in candles]
            lows = [float(c[3]) for c in candles]

            # ATR (Average True Range) for volatility
            true_ranges = []
            for i in range(len(candles) - 1):
                tr = max(
                    highs[i] - lows[i],
                    abs(highs[i] - closes[i + 1]),
                    abs(lows[i] - closes[i + 1]),
                )
                true_ranges.append(tr)

            atr = statistics.mean(true_ranges) if true_ranges else 0
            current_price = closes[0]
            atr_pct = (atr / current_price * 100) if current_price > 0 else 0

            # Volatility classification
            if atr_pct > 0.15:
                vol = Volatility.HIGH
            elif atr_pct < 0.05:
                vol = Volatility.LOW
            else:
                vol = Volatility.MEDIUM

            # Trend detection (price momentum over lookback)
            oldest_price = closes[-1]
            momentum = ((current_price - oldest_price) / oldest_price * 100) if oldest_price > 0 else 0

            if momentum > 0.3:
                trend = Trend.UP
            elif momentum < -0.3:
                trend = Trend.DOWN
            else:
                trend = Trend.SIDEWAYS

            regime = MarketRegime(
                volatility=vol,
                trend=trend,
                underlying_price=current_price,
                atr_1m=atr,
                price_momentum=momentum,
            )

            await self.board.update_regime(regime)
            log.info(
                f"Regime: vol={vol.value}, trend={trend.value}, "
                f"ATR=${atr:.2f} ({atr_pct:.3f}%), momentum={momentum:+.2f}%"
            )

        except Exception as e:
            log.warning(f"Regime detection error: {e}")

    # -----------------------------------------------------------------
    # ADAPTATION: Capital Shift + Mutation
    # -----------------------------------------------------------------

    async def adapt(self, agents: List["TradingAgent"]):
        """
        Run one RL adaptation cycle.
        Called after every N total trades across the swarm.
        """
        self.adaptation_count += 1
        log.info(f"=== RL Adaptation Cycle #{self.adaptation_count} ===")

        # 1. Decay pheromones
        await self.board.decay_signals()

        # 2. Update market regime
        await self.update_market_regime()

        # 3. Get agent scores
        scores = await self.board.get_agent_scores()
        if len(scores) < 3:
            log.info("Not enough agent data for adaptation yet")
            return

        # 4. Rank agents by Sharpe ratio (risk-adjusted return)
        ranked = sorted(
            agents,
            key=lambda a: scores.get(a.agent_id, AgentScore(agent_id=a.agent_id)).sharpe,
            reverse=True,
        )

        # Log rankings
        log.info("Agent Rankings (by Sharpe):")
        for i, agent in enumerate(ranked):
            s = scores.get(agent.agent_id, AgentScore(agent_id=agent.agent_id))
            marker = ">>>" if i < 5 else ("   " if i < 10 else "xxx")
            log.info(
                f"  {marker} Agent {agent.agent_id:>2}: "
                f"PnL=${s.total_pnl:>8.4f} | "
                f"Sharpe={s.sharpe:>6.3f} | "
                f"W/L={s.wins}/{s.losses} | "
                f"capital={s.capital_weight:.2f}x"
            )

        # 5. Capital shift
        self._shift_capital(ranked, scores)

        # 6. Mutation (bottom N agents copy from top N + noise)
        self._mutate_agents(ranked, scores)

        # 7. Read regime and let agents adjust
        regime = await self.board.get_regime()
        self._regime_based_hints(agents, regime)

        log.info(f"=== Adaptation complete ===\n")

    def _shift_capital(
        self, ranked: List["TradingAgent"], scores: Dict[int, AgentScore]
    ):
        """
        Multi-armed bandit style: shift capital toward winners.
        Top 5 get more, bottom 5 get less, middle stays stable.
        """
        n = len(ranked)
        strength = config.CAPITAL_SHIFT_STRENGTH

        for i, agent in enumerate(ranked):
            s = scores.get(agent.agent_id, AgentScore(agent_id=agent.agent_id))

            if i < n // 3:
                # Top third: increase capital
                s.capital_weight = min(2.0, s.capital_weight + strength * 0.1)
            elif i >= 2 * n // 3:
                # Bottom third: decrease capital
                s.capital_weight = max(0.3, s.capital_weight - strength * 0.1)
            # Middle third: unchanged

            agent.capital_weight = s.capital_weight

        log.info("Capital shifted: top agents get more, bottom agents get less")

    def _mutate_agents(
        self, ranked: List["TradingAgent"], scores: Dict[int, AgentScore]
    ):
        """
        Bottom agents copy a random top agent's params + Gaussian noise.
        This is how the swarm explores the parameter space.
        """
        n = len(ranked)
        n_mutate = max(1, int(n * config.MUTATION_RATE))

        top_agents = ranked[:n // 3]
        bottom_agents = ranked[-n_mutate:]

        for agent in bottom_agents:
            # Pick a random winner to copy from
            donor = random.choice(top_agents)
            donor_params = donor.get_params()

            # Apply Gaussian noise to each parameter
            new_params = {}
            for key, value in donor_params.items():
                if key in config.PARAM_BOUNDS:
                    lo, hi = config.PARAM_BOUNDS[key]
                    noise_std = (hi - lo) * config.MUTATION_NOISE
                    noisy = float(value) + random.gauss(0, noise_std)
                    # Clamp to bounds
                    noisy = max(lo, min(hi, noisy))
                    # Round appropriately
                    if key in ("strike_offset", "trade_duration_sec"):
                        noisy = int(round(noisy))
                    elif key == "min_hours_to_expiry":
                        noisy = max(1, int(round(noisy)))
                    else:
                        noisy = round(noisy, 1)
                    new_params[key] = noisy
                else:
                    new_params[key] = value

            old_params = agent.get_params()
            agent.set_params(new_params)

            log.info(
                f"  Mutated Agent {agent.agent_id}: "
                f"copied from Agent {donor.agent_id} "
                f"(tp={old_params['tp_pct']}->{new_params['tp_pct']}, "
                f"sl={old_params['sl_pct']}->{new_params['sl_pct']}, "
                f"offset={old_params['strike_offset']}->{new_params['strike_offset']})"
            )

    def _regime_based_hints(
        self, agents: List["TradingAgent"], regime: MarketRegime
    ):
        """
        Subtle regime-based nudges. Not overriding agent params,
        just providing environmental pressure.
        """
        if regime.volatility == Volatility.HIGH:
            log.info("Regime hint: HIGH volatility - wider SL may help")
        elif regime.volatility == Volatility.LOW:
            log.info("Regime hint: LOW volatility - tight range, TP may be hard to hit")

        if regime.trend == Trend.UP:
            log.info("Regime hint: UPTREND - calls may outperform puts")
        elif regime.trend == Trend.DOWN:
            log.info("Regime hint: DOWNTREND - puts may outperform calls")
