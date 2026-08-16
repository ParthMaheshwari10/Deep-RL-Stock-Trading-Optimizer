from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import DQN

from src.baselines import ARIMATrader, buy_and_hold, moving_average_crossover, rsi_strategy
from src.config import EnvironmentConfig
from src.metrics import metrics_table
from src.trading_env import StockTradingEnv


def run_dqn_backtest(model: DQN, test_df: pd.DataFrame, env_config: EnvironmentConfig) -> dict[str, Any]:
    env = StockTradingEnv(
        test_df,
        initial_balance=env_config.initial_balance,
        window_size=env_config.window_size,
        transaction_cost=env_config.transaction_cost,
        slippage=env_config.slippage,
        max_drawdown_stop=env_config.max_drawdown_stop,
        include_portfolio_state=env_config.include_portfolio_state,
        trade_penalty=env_config.trade_penalty,
        invalid_action_penalty=env_config.invalid_action_penalty,
    )
    obs, _ = env.reset(seed=42)

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(int(action))
        if terminated or truncated:
            break

    return {
        "portfolio_history": env.portfolio_history,
        "trade_history": env.trade_history,
        "action_history": env.action_history,
        "reward_history": env.reward_history,
        "total_trades": len(env.trade_history),
    }


def _risk_managed_action(raw_action: int, data: pd.DataFrame, step: int, shares: float) -> int:
    """Apply simple market-regime controls around DQN's proposed action."""
    if step < 30:
        return 0

    close = data["close"].astype(float).reset_index(drop=True)
    price = float(close.iloc[step])
    ma10 = float(close.iloc[max(0, step - 10):step].mean())
    ma30 = float(close.iloc[max(0, step - 30):step].mean())

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    rsi = float((100 - (100 / (1 + rs))).iloc[step])

    uptrend = price > ma30 and ma10 > ma30
    downtrend = price < ma30 or ma10 < ma30
    oversold = rsi < 40
    overbought = rsi > 65

    if shares <= 0 and oversold and raw_action <= 5:
        return 3

    if shares > 0 and overbought and raw_action not in {1, 2, 3, 4, 5}:
        return 10

    if 1 <= raw_action <= 5:
        if uptrend and not overbought:
            return min(raw_action, 3)
        if oversold and price > ma10:
            return min(raw_action, 2)
        return 0

    if 6 <= raw_action <= 10:
        if shares <= 0:
            return 0
        if downtrend or overbought:
            return max(raw_action, 8)
        return 0

    if shares > 0 and (downtrend or overbought):
        return 8
    if shares <= 0 and oversold and price > ma10:
        return 3
    return 0


def run_risk_managed_dqn_backtest(model: DQN, test_df: pd.DataFrame, env_config: EnvironmentConfig) -> dict[str, Any]:
    env = StockTradingEnv(
        test_df,
        initial_balance=env_config.initial_balance,
        window_size=env_config.window_size,
        transaction_cost=env_config.transaction_cost,
        slippage=env_config.slippage,
        max_drawdown_stop=env_config.max_drawdown_stop,
        include_portfolio_state=env_config.include_portfolio_state,
        trade_penalty=env_config.trade_penalty,
        invalid_action_penalty=env_config.invalid_action_penalty,
    )
    obs, _ = env.reset(seed=42)

    while True:
        raw_action, _ = model.predict(obs, deterministic=True)
        action = _risk_managed_action(int(raw_action), test_df, env.current_step, env.shares_held)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    return {
        "portfolio_history": env.portfolio_history,
        "trade_history": env.trade_history,
        "action_history": env.action_history,
        "reward_history": env.reward_history,
        "total_trades": len(env.trade_history),
    }


def run_all_strategies(model: DQN | None, train_df: pd.DataFrame, test_df: pd.DataFrame, env_config: EnvironmentConfig) -> dict[str, dict]:
    results: dict[str, dict] = {}
    if model is not None:
        try:
            results["DQN"] = run_dqn_backtest(model, test_df, env_config)
        except Exception as exc:
            results["DQN"] = {"error": str(exc)}
        try:
            results["DQN_Risk_Managed"] = run_risk_managed_dqn_backtest(model, test_df, env_config)
        except Exception as exc:
            results["DQN_Risk_Managed"] = {"error": str(exc)}

    for name, strategy in {
        "Buy_Hold": lambda: buy_and_hold(test_df, env_config.initial_balance),
        "MA_Crossover": lambda: moving_average_crossover(test_df, env_config.initial_balance, transaction_cost=env_config.transaction_cost),
        "RSI": lambda: rsi_strategy(test_df, env_config.initial_balance, transaction_cost=env_config.transaction_cost),
        "ARIMA": lambda: ARIMATrader(env_config.initial_balance, env_config.transaction_cost).fit(train_df).trade(test_df),
    }.items():
        try:
            results[name] = strategy()
        except Exception as exc:
            results[name] = {"error": str(exc)}

    return results


def save_benchmark_outputs(results: dict[str, dict], initial_balance: float, output_dir: str | Path = "reports") -> pd.DataFrame:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "plots").mkdir(parents=True, exist_ok=True)

    table = metrics_table(results, initial_balance)
    table.to_csv(output_path / "benchmark_results.csv", index=False)

    trades = []
    for strategy_name, result in results.items():
        for trade in result.get("trade_history", []):
            trades.append({"strategy": strategy_name, **trade})
    pd.DataFrame(trades).to_csv(output_path / "trade_log.csv", index=False)
    return table
