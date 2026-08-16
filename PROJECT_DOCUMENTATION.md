# Deep Reinforcement Learning Trading Strategy Optimizer

## 1. Project Overview

This project is an end-to-end machine learning and reinforcement learning system for researching stock trading strategies. It starts from historical market data, converts that data into technical indicators, trains a Deep Q-Network agent inside a custom trading simulator, compares the agent against classical baseline strategies, and produces reports, plots, and a Streamlit dashboard.

The project is designed as a research/backtesting system. It is not live trading software and should not be treated as financial advice. Its purpose is to demonstrate how reinforcement learning can be applied to sequential decision-making in financial markets, while also showing good software engineering practices such as modular code, configuration files, tests, reporting, and a dashboard.

## 2. Problem Statement

In stock trading, a trader repeatedly faces the question:

```text
Given recent market behavior, should I buy, sell, or hold?
```

Traditional forecasting models such as ARIMA or LSTM try to predict future prices. However, predicting price is not exactly the same as making profitable trading decisions. A model can have decent prediction accuracy but still make poor trades after transaction costs, drawdowns, and timing errors.

This project approaches the problem as a reinforcement learning task:

```text
Instead of only predicting the next price, train an agent to directly choose trading actions that improve portfolio value over time.
```

The agent learns by interacting with a simulated stock market environment. It receives rewards when its portfolio performs well and penalties when it experiences drawdowns or poor returns.

## 3. Main Objectives

The project has the following objectives:

- Build a custom trading environment using Gymnasium.
- Train a Deep Q-Network agent using Stable-Baselines3.
- Use real OHLCV market data from Yahoo Finance.
- Engineer useful market features such as RSI, MACD, Bollinger Bands, momentum, returns, volatility, and moving-average ratios.
- Simulate realistic trading constraints such as cash balance, holdings, transaction costs, slippage, and invalid trade prevention.
- Compare DQN against classical baselines such as buy-and-hold, moving-average crossover, RSI, and ARIMA.
- Evaluate strategies using professional trading metrics such as Sharpe ratio, Sortino ratio, Calmar ratio, max drawdown, annualized return, and win rate.
- Generate benchmark CSVs, trade logs, plots, and a Streamlit dashboard.
- Convert the original notebook-based project into a placement-ready software project.

## 4. Project Structure

```text
.
|-- app/
|   `-- streamlit_app.py
|-- data/
|   |-- processed/
|   `-- raw/
|-- models/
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
|   `-- visualization.py
|-- tests/
|   |-- test_data_loader.py
|   |-- test_metrics.py
|   `-- test_trading_env.py
|-- config.yaml
|-- Dockerfile
|-- main.py
|-- README.md
|-- REPORT.md
|-- requirements.txt
|-- FinSearch_LSTM_ARIMA.ipynb
|-- Finsearch_DQN.ipynb
`-- Finsearch_DQNvsARIMA.ipynb
```

## 5. File-by-File Explanation

### `main.py`

`main.py` is the command-line entry point. It connects configuration, data loading, training, backtesting, metrics, and visualization.

Supported modes:

```text
download   Download and cache market data.
train      Download data, train DQN, backtest, and save reports.
evaluate   Load a saved DQN model, backtest it, and compare baselines.
demo       Use offline synthetic data and run a baseline benchmark.
```

Example commands:

```bash
python main.py --mode demo
python main.py --mode download
python main.py --mode train --config config.yaml
python main.py --mode evaluate --model-path models/final_model.zip
```

Main workflow:

```text
Load config
Load or generate data
Split data into train/validation/test
Train or load DQN model if required
Run strategy backtests
Calculate metrics
Save reports and plots
```

### `config.yaml`

`config.yaml` stores project settings in one place.

It controls:

- ticker and date range
- fallback tickers
- train/validation/test split
- initial balance
- transaction cost
- slippage
- observation window size
- DQN training hyperparameters
- output directories

This makes the project experiment-friendly because values can be changed without editing source code.

### `src/config.py`

This file defines configuration dataclasses:

```text
DataConfig
EnvironmentConfig
TrainingConfig
ReportsConfig
AppConfig
```

The function `load_config()` reads `config.yaml` and converts it into Python objects used by the rest of the project.

### `src/data_loader.py`

This file handles data ingestion.

Important functions:

```python
download_market_data()
train_validation_test_split()
generate_sample_data()
```

`download_market_data()` downloads OHLCV data from Yahoo Finance using `yfinance`.

OHLCV means:

```text
Open
High
Low
Close
Volume
```

The function also:

- normalizes column names to lowercase
- checks that required columns exist
- removes missing values
- caches downloaded data in `data/raw/`
- tries fallback tickers if the main ticker fails

`generate_sample_data()` creates deterministic synthetic market-like data. This is useful for tests and offline demos.

### `src/features.py`

This file builds technical indicators from raw OHLCV data.

The main function is:

```python
build_features()
```

It creates:

```text
returns
log_returns
high_low_ratio
close_open_ratio
moving-average ratios
RSI
MACD
MACD histogram
Bollinger Band position
Bollinger Band width
volume ratio
price-volume interaction
volatility
momentum indicators
price position in recent high-low ranges
```

These features give the model information about trend, momentum, volatility, volume behavior, and overbought/oversold conditions.

### `src/trading_env.py`

This is the core reinforcement learning environment. It defines `StockTradingEnv`, a custom Gymnasium environment.

In reinforcement learning terms:

```text
Agent       = DQN model
Environment = StockTradingEnv
State       = rolling window of technical indicators
Action      = buy, sell, or hold decision
Reward      = portfolio return adjusted for drawdown
Episode     = one pass through historical market data
```

The agent starts with an initial cash balance and zero shares. At every time step, it observes recent market features and chooses one action.

Action space:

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

Portfolio value:

```text
portfolio_value = cash_balance + shares_held * current_price
```

The environment tracks:

```text
balance
shares_held
current_step
portfolio_history
action_history
reward_history
trade_history
max_portfolio_value
```

Trade execution includes:

- transaction cost
- slippage
- cash constraints
- invalid sell prevention
- trade history logging

Each trade record includes:

```text
date
step
action
shares
price
cash_flow
balance
shares_held
portfolio_value
```

## 6. Reward Function

The reward function encourages profit and discourages drawdown.

At every step:

```text
step_return = (new_portfolio_value - previous_portfolio_value) / previous_portfolio_value
drawdown = (max_portfolio_value - new_portfolio_value) / max_portfolio_value
reward = step_return * 100 - drawdown * 50
```

Meaning:

- if portfolio value rises, reward increases
- if portfolio value falls from its previous peak, reward decreases
- the agent is pushed toward risk-aware profit, not reckless trading

At the end of an episode:

```text
terminal_reward = total_return * 200
```

This makes final portfolio performance matter strongly.

## 7. DQN Training

Training is implemented in `src/train.py`.

Important functions:

```python
make_env()
train_dqn()
load_dqn_model()
```

The model used is Stable-Baselines3 DQN.

DQN learns:

```text
Q(state, action)
```

This means:

```text
For the current market state, estimate how valuable each possible action is.
```

The DQN is suitable because the action space is discrete. The model chooses one action from a fixed list rather than outputting a continuous quantity.

Training uses:

- replay buffer
- epsilon-greedy exploration
- target network updates
- validation callback
- neural network policy

The trained model is saved as:

```text
models/final_model.zip
```

## 8. Backtesting

Backtesting is implemented in `src/backtest.py`.

Important functions:

```python
run_dqn_backtest()
run_all_strategies()
save_benchmark_outputs()
```

DQN backtesting flow:

```text
Load test data
Reset environment
Get current observation
Ask DQN for the best action
Execute action in the environment
Record portfolio value and trades
Repeat until the test data ends
```

The same test period is also used for baseline strategies so the comparison is fair.

## 9. Baseline Strategies

Baselines are implemented in `src/baselines.py`.

They are included because a DQN model should be compared against simpler strategies.

### Buy and Hold

Invest all capital at the beginning and hold until the end.

### Moving Average Crossover

Buy when the short moving average crosses above the long moving average. Sell when the short moving average crosses below the long moving average.

### RSI Strategy

Buy when RSI suggests the asset is oversold. Sell when RSI suggests it is overbought.

### ARIMA Strategy

Fit an ARIMA model on recent returns. Buy if predicted return is strongly positive, sell if predicted return is strongly negative, otherwise hold.

## 10. Walk-Forward Validation

Walk-forward validation is implemented in `src/walk_forward.py`.

This improves the project beyond a single train/test split. In financial machine learning, one fixed test period can be misleading because market behavior changes over time. A strategy may perform well in one period but fail in another. Walk-forward validation checks whether the strategy is stable across multiple rolling historical windows.

The process is:

```text
Fold 1:
Train on period A
Validate on period B
Test on period C

Fold 2:
Move the window forward
Train on a newer period
Validate on the next period
Test on the next unseen period

Fold 3:
Move forward again
Repeat
```

The settings are controlled in `config.yaml`:

```yaml
walk_forward:
  train_size: 252
  validation_size: 63
  test_size: 63
  step_size: 63
  max_folds: 5
  include_dqn: false
```

Meaning:

```text
train_size:
Number of rows used for training in each fold.

validation_size:
Number of rows used for validation in each fold.

test_size:
Number of rows used for final evaluation in each fold.

step_size:
How far the rolling window moves after each fold.

max_folds:
Maximum number of folds to run.

include_dqn:
Whether to train a fresh DQN model inside every fold.
```

The default values roughly represent:

```text
252 rows = about one trading year
63 rows  = about one trading quarter
```

Commands:

```bash
python main.py --mode walk-forward
python main.py --mode walk-forward --offline-data
python main.py --mode walk-forward --include-dqn
```

The `--offline-data` option uses generated sample data, which is useful for smoke testing without internet access.

The `--include-dqn` option trains and evaluates a separate DQN model for every fold. This is more rigorous but slower because model training happens multiple times.

Generated outputs:

```text
reports/walk_forward_results.csv
reports/walk_forward_summary.csv
```

`walk_forward_results.csv` stores fold-level metrics. Each row represents one strategy in one fold.

`walk_forward_summary.csv` aggregates each strategy across folds using mean, standard deviation, minimum, and maximum values.

This helps answer:

```text
Did the strategy work across multiple market periods, or only in one lucky test window?
```

For interviews, this is an important feature because it shows awareness of time-series validation, market regime changes, and overfitting risk.

## 11. Metrics

Metrics are implemented in `src/metrics.py`.

The project calculates:

```text
final_value
total_return_pct
annualized_return_pct
volatility_pct
sharpe_ratio
sortino_ratio
max_drawdown_pct
calmar_ratio
win_rate_pct
total_trades
```

Metric meanings:

```text
Final value:
Final portfolio value at the end of the backtest.

Total return:
Percentage gain or loss over the full test period.

Annualized return:
Return converted into yearly terms.

Volatility:
How much portfolio returns fluctuate.

Sharpe ratio:
Risk-adjusted return using total volatility.

Sortino ratio:
Risk-adjusted return using downside volatility.

Max drawdown:
Worst fall from a previous portfolio peak.

Calmar ratio:
Annualized return divided by max drawdown.

Win rate:
Percentage of time steps with positive returns.

Total trades:
Number of executed trades.
```

## 12. Reports and Plots

Reports are saved in:

```text
reports/
```

Generated files:

```text
reports/benchmark_results.csv
reports/trade_log.csv
reports/plots/equity_curves.png
reports/plots/drawdowns.png
reports/plots/dqn_trades.png
```

Plot meanings:

```text
Equity curve:
Shows portfolio value over time for each strategy.

Drawdown plot:
Shows how far each strategy falls from its previous portfolio peak.

DQN trade plot:
Shows DQN buy and sell points on the price chart.
```

## 13. Streamlit Dashboard

The dashboard is implemented in `app/streamlit_app.py`.

Run it with:

```bash
streamlit run app/streamlit_app.py
```

The dashboard allows the user to:

- enter ticker
- choose start date
- use offline demo data
- provide DQN model path
- run a backtest
- view metrics table
- view portfolio value chart
- view drawdown chart
- inspect DQN trades

This makes the project presentable because recruiters or interviewers can interact with a working app instead of only reading code.

## 14. Testing

Tests are in the `tests/` directory.

They check:

```text
data split sizes
metric calculation
max drawdown calculation
environment observation shape
buy action execution
invalid sell prevention
walk-forward split generation
short-data validation for walk-forward windows
```

Run:

```bash
python -m pytest -q
```

Expected result:

```text
8 passed
```

## 15. Original Notebooks

The original notebooks are preserved:

```text
Finsearch_DQN.ipynb
Finsearch_DQNvsARIMA.ipynb
FinSearch_LSTM_ARIMA.ipynb
```

They represent the experimentation phase. The modular codebase represents the production-style research pipeline built from those ideas.

## 16. Complete Workflow

The full workflow is:

```text
1. Load configuration
2. Download or generate market data
3. Clean and normalize OHLCV columns
4. Split data into train, validation, and test
5. Build technical indicators
6. Create the trading environment
7. Train the DQN model
8. Save the trained model
9. Backtest DQN on unseen test data
10. Run baseline strategies
11. Calculate performance metrics
12. Save CSV reports
13. Generate plots
14. Show results in Streamlit dashboard
15. Optionally run walk-forward validation across multiple rolling windows
```

## 17. Workflow by Command

### Demo Mode

```bash
python main.py --mode demo
```

What happens:

```text
Synthetic market data is generated.
Data is split.
DQN is skipped because no trained model is loaded.
Baseline strategies are run.
Metrics are calculated.
Reports and plots are saved.
```

### Download Mode

```bash
python main.py --mode download
```

What happens:

```text
Ticker is read from config.yaml.
Yahoo Finance data is downloaded.
Columns are cleaned.
Data is saved in data/raw/.
Fallback tickers are tried if needed.
```

### Walk-Forward Mode

```bash
python main.py --mode walk-forward
```

What happens:

```text
Market data is loaded.
Multiple rolling train/validation/test windows are created.
Each baseline strategy is evaluated on every test window.
Fold-level metrics are saved.
Aggregate mean, standard deviation, minimum, and maximum metrics are saved.
```

Offline smoke test:

```bash
python main.py --mode walk-forward --offline-data
```

Full DQN walk-forward run:

```bash
python main.py --mode walk-forward --include-dqn
```

The `--include-dqn` option trains a separate DQN model for every fold. This is more rigorous but much slower than baseline-only walk-forward validation.

Generated files:

```text
reports/walk_forward_results.csv
reports/walk_forward_summary.csv
```

### Train Mode

```bash
python main.py --mode train --config config.yaml
```

What happens:

```text
Market data is loaded.
Data is split into train/validation/test.
Training and validation environments are created.
DQN is trained.
The final model is saved.
DQN and baselines are backtested.
Reports and plots are generated.
```

### Evaluate Mode

```bash
python main.py --mode evaluate --model-path models/final_model.zip
```

What happens:

```text
Market data is loaded.
Saved DQN model is loaded.
DQN is tested on the test split.
Baselines are tested on the same test split.
Metrics and reports are generated.
```

## 18. Strengths

This project is strong for placements because it combines:

- machine learning
- reinforcement learning
- financial time series
- data engineering
- feature engineering
- backtesting
- model evaluation
- walk-forward validation
- dashboard development
- testing
- Dockerization
- documentation

It is structured like a real software project rather than only a notebook.

## 19. Limitations

Important limitations:

- Historical performance does not guarantee future performance.
- Yahoo Finance data may have missing or adjusted values.
- The environment is single-asset and long-only.
- Taxes and exact brokerage charges are not modeled.
- Slippage is simplified as a fixed percentage.
- DQN can overfit to historical data.
- Walk-forward validation is implemented, but DQN walk-forward mode can be computationally expensive because it trains one model per fold.
- This is not live trading software.

## 20. Future Improvements

Possible improvements:

- Add PPO and A2C reinforcement learning agents.
- Add multi-stock portfolio allocation.
- Add MLflow experiment tracking.
- Add hyperparameter tuning.
- Add FastAPI backend.
- Add model metadata files.
- Add more realistic brokerage charges.
- Add stop-loss and take-profit rules.
- Add paper-trading integration with a broker sandbox.

## 21. Interview Explanation

A concise interview explanation:

```text
I built an end-to-end reinforcement learning trading strategy optimizer. The project downloads stock data, engineers technical indicators, creates a custom Gymnasium trading environment, and trains a DQN agent to make buy, sell, or hold decisions. I compare the RL strategy against buy-and-hold, moving-average crossover, RSI, and ARIMA baselines using metrics such as Sharpe ratio, Sortino ratio, max drawdown, annualized return, and win rate. I also added walk-forward validation to test strategy robustness across multiple rolling market windows. The project includes a CLI workflow, automated reports, unit tests, Docker support, and a Streamlit dashboard.
```

## 22. Resume Bullet

Recommended resume bullet:

```text
Built an end-to-end deep reinforcement learning trading strategy optimizer using Stable-Baselines3, Gymnasium, and Yahoo Finance data, featuring a custom trading simulator, technical indicator pipeline, DQN training workflow, classical strategy benchmarks, walk-forward validation, risk-adjusted metrics, automated reports, unit tests, Docker support, and a Streamlit dashboard.
```

## 23. Final Summary

This project takes a basic RL trading notebook and turns it into a complete research-grade software project. It demonstrates the full lifecycle of an ML/RL system:

```text
data ingestion
feature engineering
environment design
model training
backtesting
walk-forward validation
baseline comparison
metric calculation
report generation
dashboarding
testing
deployment preparation
```

That complete workflow is what makes it suitable as a placement or resume project.
