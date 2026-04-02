"""
Pheromone Board - Shared Context Layer
========================================
Ant-colony inspired: agents deposit signals, other agents read them.
No agent has global context. Each reads what's relevant locally.

Signals:
  - Trade results (which param combos are winning/losing)
  - Market regime (volatility, trend direction)
  - Performance rankings (decayed over time)
"""

import asyncio
import time
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum


class Volatility(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Trend(Enum):
    UP = "up"
    DOWN = "down"
    SIDEWAYS = "sideways"


@dataclass
class MarketRegime:
    volatility: Volatility = Volatility.MEDIUM
    trend: Trend = Trend.SIDEWAYS
    underlying_price: float = 0.0
    atr_1m: float = 0.0            # Average True Range (1-min)
    price_momentum: float = 0.0     # % change over lookback
    updated_at: float = 0.0


@dataclass
class TradeSignal:
    """A pheromone deposit from one agent's trade."""
    agent_id: int
    timestamp: float
    params: Dict                    # The params this agent used
    pnl: float                      # Net PnL of the trade
    call_pnl: float = 0.0
    put_pnl: float = 0.0
    regime_at_entry: Optional[MarketRegime] = None
    strength: float = 1.0           # Decays over time


@dataclass
class AgentScore:
    """Running performance score for an agent."""
    agent_id: int
    total_pnl: float = 0.0
    trade_count: int = 0
    wins: int = 0
    losses: int = 0
    avg_pnl: float = 0.0
    sharpe: float = 0.0             # PnL / stddev (risk-adjusted)
    capital_weight: float = 1.0     # Relative capital allocation (1.0 = base)


class PheromoneBoard:
    """
    Thread-safe shared context. Agents read/write without knowing the full picture.
    
    Each agent can:
      - deposit_signal(): Write its trade result
      - read_signals(): Read recent signals (filtered by relevance)
      - get_regime(): Get current market regime
      - get_nearby_winners(): Get winning params from agents with similar config
    """

    def __init__(self, max_signals: int = 50, decay: float = 0.95):
        self._lock = asyncio.Lock()
        self._signals: deque = deque(maxlen=max_signals)
        self._regime = MarketRegime()
        self._agent_scores: Dict[int, AgentScore] = {}
        self._decay = decay
        self._total_trades = 0

    # -----------------------------------------------------------------
    # WRITE: Agents deposit pheromones
    # -----------------------------------------------------------------

    async def deposit_signal(self, signal: TradeSignal):
        """Agent deposits its trade result onto the board."""
        async with self._lock:
            signal.regime_at_entry = MarketRegime(
                volatility=self._regime.volatility,
                trend=self._regime.trend,
                underlying_price=self._regime.underlying_price,
            )
            self._signals.append(signal)
            self._total_trades += 1

            # Update agent score
            score = self._agent_scores.get(signal.agent_id)
            if score is None:
                score = AgentScore(agent_id=signal.agent_id)
                self._agent_scores[signal.agent_id] = score

            score.total_pnl += signal.pnl
            score.trade_count += 1
            if signal.pnl >= 0:
                score.wins += 1
            else:
                score.losses += 1
            score.avg_pnl = score.total_pnl / score.trade_count if score.trade_count > 0 else 0

            # Compute simple Sharpe-like ratio
            agent_pnls = [
                s.pnl for s in self._signals if s.agent_id == signal.agent_id
            ]
            if len(agent_pnls) >= 3:
                mean = statistics.mean(agent_pnls)
                std = statistics.stdev(agent_pnls)
                score.sharpe = mean / std if std > 0 else 0.0

    async def update_regime(self, regime: MarketRegime):
        """Update the shared market regime (any agent can do this)."""
        async with self._lock:
            self._regime = regime

    # -----------------------------------------------------------------
    # READ: Agents read pheromones (local context only)
    # -----------------------------------------------------------------

    async def get_regime(self) -> MarketRegime:
        """Read current market regime."""
        async with self._lock:
            return MarketRegime(
                volatility=self._regime.volatility,
                trend=self._regime.trend,
                underlying_price=self._regime.underlying_price,
                atr_1m=self._regime.atr_1m,
                price_momentum=self._regime.price_momentum,
                updated_at=self._regime.updated_at,
            )

    async def read_signals(self, limit: int = 20) -> List[TradeSignal]:
        """Read the most recent trade signals."""
        async with self._lock:
            return list(self._signals)[-limit:]

    async def get_nearby_winners(
        self, my_params: Dict, similarity_threshold: float = 0.3, limit: int = 5
    ) -> List[TradeSignal]:
        """
        Get winning signals from agents with SIMILAR params to mine.
        This is the ant 'follow the pheromone trail' behavior.
        Agents don't see all winners - only those in their neighborhood.
        """
        async with self._lock:
            winners = [s for s in self._signals if s.pnl > 0 and s.strength > 0.1]

            # Score similarity
            scored = []
            for sig in winners:
                sim = self._param_similarity(my_params, sig.params)
                if sim >= similarity_threshold:
                    scored.append((sim * sig.strength * sig.pnl, sig))

            scored.sort(key=lambda x: x[0], reverse=True)
            return [s for _, s in scored[:limit]]

    async def get_agent_scores(self) -> Dict[int, AgentScore]:
        """Get all agent scores (used by RL engine only during adaptation)."""
        async with self._lock:
            return dict(self._agent_scores)

    async def get_total_trades(self) -> int:
        async with self._lock:
            return self._total_trades

    async def get_global_pnl(self) -> float:
        async with self._lock:
            return sum(s.total_pnl for s in self._agent_scores.values())

    # -----------------------------------------------------------------
    # DECAY: Pheromones evaporate over time
    # -----------------------------------------------------------------

    async def decay_signals(self):
        """Reduce strength of old signals. Called by RL engine periodically."""
        async with self._lock:
            for sig in self._signals:
                sig.strength *= self._decay

    # -----------------------------------------------------------------
    # INTERNALS
    # -----------------------------------------------------------------

    @staticmethod
    def _param_similarity(p1: Dict, p2: Dict) -> float:
        """
        Compute normalized similarity between two param sets.
        Returns 0.0 (totally different) to 1.0 (identical).
        """
        from config import PARAM_BOUNDS

        keys = ["tp_pct", "sl_pct", "strike_offset", "min_hours_to_expiry", "trade_duration_sec"]
        total_diff = 0.0
        count = 0

        for key in keys:
            if key in p1 and key in p2 and key in PARAM_BOUNDS:
                lo, hi = PARAM_BOUNDS[key]
                rng = hi - lo
                if rng > 0:
                    diff = abs(float(p1[key]) - float(p2[key])) / rng
                    total_diff += diff
                    count += 1

        if count == 0:
            return 0.0
        avg_diff = total_diff / count
        return max(0.0, 1.0 - avg_diff)
