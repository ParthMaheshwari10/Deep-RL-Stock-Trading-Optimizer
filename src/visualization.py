from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_equity_curves(results: dict[str, dict], output_path: str | Path | None = None):
    fig, ax = plt.subplots(figsize=(12, 7))
    for strategy_name, result in results.items():
        values = result.get("portfolio_history")
        if values:
            ax.plot(values, label=strategy_name, linewidth=2)
    ax.set_title("Portfolio Value Comparison")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Portfolio Value")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
    return fig


def plot_drawdowns(results: dict[str, dict], output_path: str | Path | None = None):
    fig, ax = plt.subplots(figsize=(12, 6))
    for strategy_name, result in results.items():
        values = result.get("portfolio_history")
        if not values:
            continue
        values_array = np.asarray(values, dtype=float)
        peak = np.maximum.accumulate(values_array)
        drawdown = (values_array - peak) / peak * 100
        ax.plot(drawdown, label=strategy_name, linewidth=2)
    ax.set_title("Drawdown Comparison")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
    return fig


def plot_price_with_trades(test_df: pd.DataFrame, trade_history: list[dict], output_path: str | Path | None = None):
    fig, ax = plt.subplots(figsize=(12, 7))
    prices = test_df["close"].reset_index(drop=True)
    ax.plot(prices, color="black", linewidth=1.8, label="Close")

    buys = [trade for trade in trade_history if trade.get("action") == "buy"]
    sells = [trade for trade in trade_history if trade.get("action") == "sell"]
    if buys:
        ax.scatter([trade["step"] for trade in buys], [trade["price"] for trade in buys], marker="^", color="green", label="Buy", s=70)
    if sells:
        ax.scatter([trade["step"] for trade in sells], [trade["price"] for trade in sells], marker="v", color="red", label="Sell", s=70)

    ax.set_title("Price With Trade Signals")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Price")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
    return fig
