from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from src.backtest import run_all_strategies
from src.config import EnvironmentConfig, TrainingConfig, WalkForwardConfig
from src.metrics import metrics_table
from src.train import train_dqn


def create_walk_forward_splits(
    df: pd.DataFrame,
    train_size: int,
    validation_size: int,
    test_size: int,
    step_size: int,
    max_folds: int | None = None,
) -> list[dict[str, Any]]:
    """Create rolling train/validation/test splits using row counts."""
    if min(train_size, validation_size, test_size, step_size) <= 0:
        raise ValueError("train_size, validation_size, test_size, and step_size must be positive")

    total_window = train_size + validation_size + test_size
    if len(df) < total_window:
        raise ValueError(
            f"Need at least {total_window} rows for walk-forward validation, got {len(df)}"
        )

    splits = []
    start = 0
    fold = 1
    while start + total_window <= len(df):
        train_start = start
        train_end = train_start + train_size
        validation_end = train_end + validation_size
        test_end = validation_end + test_size

        splits.append(
            {
                "fold": fold,
                "train": df.iloc[train_start:train_end].copy(),
                "validation": df.iloc[train_end:validation_end].copy(),
                "test": df.iloc[validation_end:test_end].copy(),
                "train_start": df.index[train_start],
                "train_end": df.index[train_end - 1],
                "validation_start": df.index[train_end],
                "validation_end": df.index[validation_end - 1],
                "test_start": df.index[validation_end],
                "test_end": df.index[test_end - 1],
            }
        )

        fold += 1
        if max_folds is not None and len(splits) >= max_folds:
            break
        start += step_size

    return splits


def _format_date(value) -> str:
    return value.strftime("%Y-%m-%d") if hasattr(value, "strftime") else str(value)


def run_walk_forward_validation(
    df: pd.DataFrame,
    env_config: EnvironmentConfig,
    training_config: TrainingConfig,
    walk_config: WalkForwardConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    """Run walk-forward validation and return detailed and aggregate metrics."""
    splits = create_walk_forward_splits(
        df,
        train_size=walk_config.train_size,
        validation_size=walk_config.validation_size,
        test_size=walk_config.test_size,
        step_size=walk_config.step_size,
        max_folds=walk_config.max_folds,
    )

    all_rows: list[dict[str, Any]] = []
    fold_results: dict[str, dict] = {}

    for split in splits:
        model = None
        fold_number = split["fold"]
        if walk_config.include_dqn:
            fold_model_dir = Path(training_config.model_dir) / "walk_forward" / f"fold_{fold_number}"
            fold_training_config = replace(
                training_config,
                model_dir=str(fold_model_dir),
                seed=training_config.seed + fold_number,
            )
            model = train_dqn(split["train"], split["validation"], env_config, fold_training_config)

        results = run_all_strategies(model, split["train"], split["test"], env_config)
        fold_results[f"fold_{fold_number}"] = results
        fold_table = metrics_table(results, env_config.initial_balance)

        for row in fold_table.to_dict("records"):
            all_rows.append(
                {
                    "fold": fold_number,
                    "train_start": _format_date(split["train_start"]),
                    "train_end": _format_date(split["train_end"]),
                    "validation_start": _format_date(split["validation_start"]),
                    "validation_end": _format_date(split["validation_end"]),
                    "test_start": _format_date(split["test_start"]),
                    "test_end": _format_date(split["test_end"]),
                    **row,
                }
            )

    detailed = pd.DataFrame(all_rows)
    if detailed.empty:
        return detailed, pd.DataFrame(), fold_results

    metric_columns = [
        "final_value",
        "total_return_pct",
        "annualized_return_pct",
        "volatility_pct",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown_pct",
        "calmar_ratio",
        "win_rate_pct",
        "total_trades",
    ]
    aggregate = (
        detailed.groupby("strategy")[metric_columns]
        .agg(["mean", "std", "min", "max"])
        .round(4)
    )
    aggregate.columns = ["_".join(column).strip("_") for column in aggregate.columns]
    aggregate = aggregate.reset_index().sort_values("sharpe_ratio_mean", ascending=False)
    return detailed, aggregate, fold_results


def save_walk_forward_outputs(
    detailed: pd.DataFrame,
    aggregate: pd.DataFrame,
    output_dir: str | Path = "reports",
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(output_path / "walk_forward_results.csv", index=False)
    aggregate.to_csv(output_path / "walk_forward_summary.csv", index=False)

