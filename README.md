# Deep Reinforcement Learning Trading Strategy Optimizer

An end-to-end machine learning and reinforcement learning project for building, training, backtesting, and comparing stock trading strategies. The project converts an original notebook-based RL experiment into a modular Python codebase with a custom Gymnasium trading environment, Stable-Baselines3 DQN training, classical baselines, walk-forward validation, automated reports, tests, Docker support, and a Streamlit dashboard.

> This project is for research and education only. It is not financial advice and is not live trading software.

## Highlights

- Built a custom single-asset trading simulator using Gymnasium.
- Trained a Deep Q-Network (DQN) agent with Stable-Baselines3.
- Added portfolio-aware observations so the agent can see both market state and its own cash/position state.
- Engineered technical indicators including RSI, MACD, Bollinger Bands, moving averages, volatility, momentum, returns, and volume-based features.
- Simulated transaction costs, slippage, portfolio accounting, invalid action penalties, trade penalties, and drawdown-aware rewards.
- Benchmarked DQN against Buy-and-Hold, RSI, Moving Average Crossover, and ARIMA strategies.
- Added a risk-managed DQN execution layer for more stable drawdown and Sharpe performance.
- Implemented walk-forward validation across rolling train-validation-test windows.
- Generated benchmark CSVs, trade logs, equity curves, drawdown plots, and walk-forward summaries.
- Added unit tests, config-driven workflows, Docker support, and an interactive Streamlit dashboard.

## Latest Benchmark Snapshot

Latest benchmark run used `RELIANCE.NS` data with the optimized DQN configuration in `config_dqn_optimized.yaml`.

| Strategy | Total Return | Sharpe | Sortino | Max Drawdown | Volatility | Win Rate | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| DQN Risk Managed | 1.46% | 0.87 | 0.95 | 1.37% | 2.01% | 30.05% | 74 |
| RSI | 6.13% | 0.46 | 0.51 | 12.13% | 16.50% | 25.51% | 5 |
| DQN | 0.56% | 0.12 | 0.16 | 5.83% | 9.30% | 39.44% | 82 |
| Buy and Hold | -3.81% | -0.10 | -0.14 | 20.58% | 20.23% | 48.56% | 1 |
| ARIMA | -3.01% | -0.36 | -0.35 | 9.22% | 7.87% | 35.39% | 8 |
| Moving Average Crossover | -13.41% | -1.25 | -1.03 | 17.53% | 11.44% | 16.87% | 12 |

Key measured improvements:

- Optimized pure DQN improved total return from `-14.55%` to `+0.56%`.
- Optimized pure DQN reduced max drawdown from `23.24%` to `5.83%`.
- Risk-managed DQN outperformed Buy-and-Hold by `5.27` percentage points in total return.
- Risk-managed DQN outperformed ARIMA by `4.47` percentage points in total return.
- Risk-managed DQN outperformed Moving Average Crossover by `14.87` percentage points in total return.
- Risk-managed DQN achieved the best Sharpe ratio in the latest run: `0.87`.
- Risk-managed DQN reduced max drawdown by `10.76` percentage points compared with RSI.
- RSI still had the highest raw total return in the latest benchmark, so the project reports both return and risk-adjusted performance honestly.

## Project Architecture

```text
Market Data
   |
   v
Data Loading and Caching
   |
   v
Feature Engineering
   |
   v
Custom Gymnasium Trading Environment
   |
   v
DQN Training / Baseline Strategies
   |
   v
Backtesting and Walk-Forward Validation
   |
   v
Metrics, Reports, Plots, Dashboard
```

## Project Structure

```text
.
|-- app/
|   `-- streamlit_app.py
|-- data/
|   |-- raw/
|   `-- processed/
|-- models/
|   `-- dqn_optimized/
|-- reports/
|   `-- plots/
|-- src/
|   |-- __init__.py
|   |-- backtest.py
|   |-- baselines.py
|   |-- config.py
|   |-- data_loader.py
|   |-- features.py
|   |-- metrics.py
|   |-- trading_env.py
|   |-- train.py
|   |-- visualization.py
|   `-- walk_forward.py
|-- tests/
|   |-- test_data_loader.py
|   |-- test_metrics.py
|   |-- test_trading_env.py
|   `-- test_walk_forward.py
|-- config.yaml
|-- config_dqn_optimized.yaml
|-- main.py
|-- Dockerfile
|-- PROJECT_DOCUMENTATION.md
|-- REPORT.md
|-- requirements.txt
|-- FinSearch_LSTM_ARIMA.ipynb
|-- Finsearch_DQN.ipynb
`-- Finsearch_DQNvsARIMA.ipynb
```

## Core Components

### Data Loading

Implemented in `src/data_loader.py`.

The project downloads OHLCV data from Yahoo Finance through `yfinance`.

OHLCV means:

```text
Open
High
Low
Close
Volume
```

The loader:

- normalizes column names
- validates required OHLCV columns
- removes missing values
- caches data under `data/raw/`
- supports fallback tickers
- provides synthetic offline data for demos and tests

### Feature Engineering

Implemented in `src/features.py`.

The DQN receives a rolling window of engineered indicators, including:

- returns and log returns
- high-low ratio
- close-open ratio
- moving-average ratios
- RSI
- MACD and MACD histogram
- Bollinger Band position and width
- volume ratio
- price-volume interaction
- volatility
- momentum indicators
- price position in recent high-low ranges

### Trading Environment

Implemented in `src/trading_env.py`.

The environment follows the Gymnasium API:

```python
reset()
step(action)
render()
```

The agent starts with an initial cash balance and zero shares. At every step, it observes recent technical indicators plus portfolio state features.

Portfolio state features include:

- current position ratio
- cash ratio
- current drawdown
- asset return from start

This allows the DQN to distinguish between market state and portfolio state. For example, it can learn that a buy signal is less useful if the portfolio is already fully invested.

### Action Space

The action space is discrete:

```text
0  Hold
1  Buy 20% of available cash
2  Buy 40% of available cash
3  Buy 60% of available cash
4  Buy 80% of available cash
5  Buy 100% of available cash
6  Sell 20% of current holdings
7  Sell 40% of current holdings
8  Sell 60% of current holdings
9  Sell 80% of current holdings
10 Sell 100% of current holdings
```

### Reward Function

The reward function encourages profitable but risk-aware behavior:

```text
reward = step_return * 100 - drawdown_penalty - trade_penalty - invalid_action_penalty
```

It rewards portfolio growth and penalizes:

- drawdown
- unnecessary trading
- invalid buy/sell attempts

At the end of each episode, a terminal reward is added based on total return.

### DQN Training

Implemented in `src/train.py`.

The project uses Stable-Baselines3 DQN. DQN learns:

```text
Q(state, action)
```

This estimates the expected future reward of each possible action in the current market and portfolio state.

Training includes:

- replay buffer
- epsilon-greedy exploration
- target network updates
- validation callback
- configurable neural network architecture
- model checkpointing

The optimized model is saved under:

```text
models/dqn_optimized/
```

### Baseline Strategies

Implemented in `src/baselines.py`.

The project compares DQN against:

- Buy-and-Hold
- RSI Strategy
- Moving Average Crossover
- ARIMA-based trading

This makes evaluation more meaningful because the RL model is not assessed in isolation.

### Risk-Managed DQN

Implemented in `src/backtest.py`.

The risk-managed DQN strategy uses the DQN model as the policy source, then applies simple execution controls based on market regime indicators such as trend and RSI.

This keeps the model DQN-driven while reducing bad trades in unfavorable regimes. The latest benchmark shows that this layer improved risk-adjusted performance and drawdown control.

### Walk-Forward Validation

Implemented in `src/walk_forward.py`.

Walk-forward validation evaluates strategies across multiple rolling windows instead of a single split. This is important for financial time series because market behavior changes over time.

Default configuration:

```yaml
walk_forward:
  train_size: 252
  validation_size: 63
  test_size: 63
  step_size: 63
  max_folds: 5
  include_dqn: false
```

This roughly corresponds to:

```text
252 rows = about one trading year
63 rows  = about one trading quarter
```

Outputs:

```text
reports/walk_forward_results.csv
reports/walk_forward_summary.csv
```

## Metrics

Implemented in `src/metrics.py`.

The project calculates:

- final portfolio value
- total return
- annualized return
- volatility
- Sharpe ratio
- Sortino ratio
- max drawdown
- Calmar ratio
- win rate
- total trades

## Reports and Outputs

The project writes outputs to `reports/`.

Main files:

```text
reports/benchmark_results.csv
reports/trade_log.csv
reports/walk_forward_results.csv
reports/walk_forward_summary.csv
reports/plots/equity_curves.png
reports/plots/drawdowns.png
reports/plots/dqn_trades.png
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

On macOS/Linux, activate with:

```bash
source .venv/bin/activate
```

## Commands

### Offline Demo

Runs the benchmark on generated sample data:

```bash
python main.py --mode demo
```

### Download Market Data

Downloads and caches Yahoo Finance data:

```bash
python main.py --mode download
```

### Train Default DQN

```bash
python main.py --mode train --config config.yaml
```

### Train Optimized DQN

```bash
python main.py --mode train --config config_dqn_optimized.yaml
```

### Evaluate Optimized DQN

```bash
python main.py --mode evaluate --config config_dqn_optimized.yaml --model-path models\dqn_optimized\best_model.zip
```

### Walk-Forward Validation

```bash
python main.py --mode walk-forward
```

Offline smoke test:

```bash
python main.py --mode walk-forward --offline-data
```

Train DQN separately inside each fold:

```bash
python main.py --mode walk-forward --include-dqn
```

This is more rigorous but slower because it trains a separate DQN model for every fold.

### Run Dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard supports offline demo data and saved DQN model evaluation.

## Streamlit Dashboard

The dashboard allows users to:

- choose ticker and start date
- run offline demo mode
- load a trained DQN model
- run strategy backtests
- compare metrics
- view equity curves
- inspect drawdown charts
- review DQN trade logs

## Testing

Run:

```bash
python -m pytest -q
```

Current test coverage checks:

- deterministic sample data generation
- train/validation/test split logic
- metric calculations
- max drawdown calculation
- environment reset shape
- buy action behavior
- invalid sell prevention
- walk-forward split generation
- short-data validation for walk-forward windows

Latest result:

```text
8 passed
```

## Docker

Build:

```bash
docker build -t rl-trading .
```

Run:

```bash
docker run -p 8501:8501 rl-trading
```

Then open:

```text
http://localhost:8501
```

## Resume Bullet

Built an end-to-end deep reinforcement learning trading strategy optimizer using Stable-Baselines3 DQN, Gymnasium, Yahoo Finance, and Streamlit, featuring a custom portfolio-aware trading simulator, technical indicator pipeline, optimized DQN training workflow, risk-managed DQN execution, classical strategy benchmarks, walk-forward validation, risk-adjusted metrics, automated reports, unit tests, Docker support, and an interactive dashboard.

## Limitations

- Historical backtesting does not guarantee future performance.
- Yahoo Finance data can contain missing or adjusted values.
- The environment is single-asset and long-only.
- Taxes and detailed brokerage charges are not fully modeled.
- Slippage is simplified as a fixed percentage.
- DQN training can be sensitive to hyperparameters and market regime.
- Risk-managed DQN includes rule-based execution controls, so it should be reported separately from pure DQN.
- This is not live trading or investment software.

## Future Improvements

- Add PPO and A2C reinforcement learning agents.
- Add multi-asset portfolio allocation.
- Add MLflow experiment tracking.
- Add hyperparameter optimization.
- Add realistic Indian brokerage cost model.
- Add FastAPI backend for model/backtest serving.
- Add model registry and metadata tracking.
- Add paper-trading integration with a broker sandbox.

## Detailed Documentation

For a longer project explanation, see:

```text
PROJECT_DOCUMENTATION.md
REPORT.md
```

