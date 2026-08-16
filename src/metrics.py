from __future__ import annotations

import numpy as np
import pandas as pd


def equity_returns(portfolio_values: list[float] | np.ndarray) -> np.ndarray:
    values = np.asarray(portfolio_values, dtype=float)
    if len(values) < 2:
        return np.array([])
    returns = np.diff(values) / values[:-1]
    return returns[np.isfinite(returns)]


def max_drawdown(portfolio_values: list[float] | np.ndarray) -> float:
    values = np.asarray(portfolio_values, dtype=float)
    if len(values) == 0:
        return 0.0
    peak = np.maximum.accumulate(values)
    drawdowns = (peak - values) / peak
    return float(np.max(drawdowns) * 100)


def calculate_metrics(
    portfolio_values: list[float] | np.ndarray,
    initial_balance: float,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    values = np.asarray(portfolio_values, dtype=float)
    if len(values) == 0:
        raise ValueError("portfolio_values cannot be empty")

    returns = equity_returns(values)
    final_value = float(values[-1])
    total_return = (final_value - initial_balance) / initial_balance
    annualized_return = ((final_value / initial_balance) ** (periods_per_year / max(len(values), 1)) - 1)

    volatility = float(np.std(returns) * np.sqrt(periods_per_year)) if len(returns) else 0.0
    excess_returns = returns - (risk_free_rate / periods_per_year)
    sharpe = float(np.mean(excess_returns) / np.std(returns) * np.sqrt(periods_per_year)) if len(returns) > 1 and np.std(returns) > 0 else 0.0
    downside = returns[returns < 0]
    sortino = float(np.mean(excess_returns) / np.std(downside) * np.sqrt(periods_per_year)) if len(downside) > 1 and np.std(downside) > 0 else 0.0
    drawdown = max_drawdown(values)
    calmar = float((annualized_return * 100) / drawdown) if drawdown > 0 else 0.0
    win_rate = float(np.mean(returns > 0) * 100) if len(returns) else 0.0

    return {
        "final_value": final_value,
        "total_return_pct": float(total_return * 100),
        "annualized_return_pct": float(annualized_return * 100),
        "volatility_pct": float(volatility * 100),
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown_pct": drawdown,
        "calmar_ratio": calmar,
        "win_rate_pct": win_rate,
    }


def metrics_table(results: dict[str, dict], initial_balance: float) -> pd.DataFrame:
    rows = []
    for strategy_name, result in results.items():
        if "error" in result:
            continue
        values = result.get("portfolio_history", [])
        if not values:
            continue
        row = {"strategy": strategy_name, **calculate_metrics(values, initial_balance)}
        row["total_trades"] = result.get("total_trades", 0)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("sharpe_ratio", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()

