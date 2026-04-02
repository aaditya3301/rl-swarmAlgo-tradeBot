"""
Swarm Options Trading System - Configuration
==============================================
15 agents, ant-colony architecture, RL-driven parameter evolution.
"""

# -- API Credentials --
API_KEY = "sBeh2hTASXgL4kXLS4"
API_SECRET = "0kUW0UM6kcsP8sKZIJa4hdcC8v5vS5e5wqwK"

# -- Environment --
DEMO = True

# -- Underlying --
BASE_COIN = "BTC"

# -- Agent Count --
NUM_AGENTS = 15

# -- Starting Parameters (all agents begin identical, RL diverges them) --
INITIAL_PARAMS = {
    "tp_pct": 6.0,
    "sl_pct": 2.0,
    "strike_offset": 0,          # 0 = ATM straddle
    "min_hours_to_expiry": 12,
    "trade_duration_sec": 60,
    "order_qty": "0.01",
}

# -- Parameter Mutation Ranges (RL will explore within these bounds) --
PARAM_BOUNDS = {
    "tp_pct":               (2.0, 15.0),
    "sl_pct":               (1.0, 8.0),
    "strike_offset":        (0, 2000),    # $0 (ATM) to $2000 OTM
    "min_hours_to_expiry":  (4, 168),     # 4h to 1 week
    "trade_duration_sec":   (30, 300),    # 30s to 5min
}

# -- RL Settings --
RL_EVAL_EVERY_N_TRADES = 5       # Run RL adaptation after every N total trades
MUTATION_RATE = 0.3               # 30% of bottom agents mutate each cycle
MUTATION_NOISE = 0.15             # Gaussian noise std as fraction of param range
CAPITAL_SHIFT_STRENGTH = 0.2     # How aggressively to shift capital (0=none, 1=all-in)

# -- Pheromone Settings --
PHEROMONE_DECAY = 0.95            # Signals decay by 5% each RL cycle
PHEROMONE_WINDOW = 50             # Keep last 50 trade signals

# -- Market Regime Detection --
REGIME_LOOKBACK_CANDLES = 20      # 1-min candles for volatility/trend
VOLATILITY_THRESHOLD_HIGH = 0.8   # Percentile for "high vol"
VOLATILITY_THRESHOLD_LOW = 0.3    # Percentile for "low vol"

# -- Rate Limiting --
MAX_ORDERS_PER_SEC = 8            # Stay under Bybit's 10/s limit
AGENT_STAGGER_SEC = 3.0           # Minimum seconds between agent entries

# -- Safety --
MAX_DAILY_TRADES_TOTAL = 200      # Across ALL agents
MAX_DAILY_LOSS_USDT = 100.0
COOLDOWN_AFTER_TRADE_SEC = 10

# -- Logging --
LOG_FILE = "swarm_scalper.log"
LOG_LEVEL = "INFO"
DRY_RUN = False
