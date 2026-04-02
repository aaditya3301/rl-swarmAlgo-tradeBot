# Swarm Options Trading System

A lightweight multi-agent options trading bot for Bybit.

It launches multiple independent agents that:
- trade option pairs (call + put),
- share recent outcomes through a pheromone board,
- periodically adapt strategy parameters via a simple RL layer.

## Features

- Async swarm execution with staggered agent starts
- Shared pheromone board for local winner-following behavior
- Periodic adaptation (capital shift + parameter mutation)
- Global safety limits (max daily trades, max daily loss)
- Console and file logging

## Project Files

- `swarm.py`: orchestrator and program entrypoint
- `agent.py`: per-agent trade lifecycle
- `pheromone.py`: shared signal board and scores
- `rl_engine.py`: adaptation logic and market regime updates
- `config.py`: API, risk, and tuning settings
- `requirements.txt`: Python dependencies

## Requirements

- Python 3.10+
- Bybit API key/secret

## Quick Start

1. Create and activate a virtual environment.

```bash
python -m venv venv
# Windows (PowerShell)
venv\Scripts\Activate.ps1
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Update settings in `config.py`.

- Set `API_KEY` and `API_SECRET`
- Keep `DEMO = True` for paper trading
- Review risk limits (`MAX_DAILY_TRADES_TOTAL`, `MAX_DAILY_LOSS_USDT`)

4. Run the swarm.

```bash
python swarm.py
```

## Output

- Live logs in terminal
- Session log file: `swarm_scalper.log`

## Safety Notes

- Start in demo mode and validate behavior before any live deployment.
- Never commit real API credentials to source control.
- This project is educational and does not guarantee profitability.