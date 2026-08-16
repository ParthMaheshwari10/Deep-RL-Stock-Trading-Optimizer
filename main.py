from __future__ import annotations

import argparse
from pathlib import Path

from src.backtest import run_all_strategies, save_benchmark_outputs
from src.config import load_config
from src.data_loader import download_market_data, generate_sample_data, train_validation_test_split
from src.train import load_dqn_model, train_dqn
from src.visualization import plot_drawdowns, plot_equity_curves, plot_price_with_trades
from src.walk_forward import run_walk_forward_validation, save_walk_forward_outputs


def parse_args():
    parser = argparse.ArgumentParser(description="End-to-end RL trading strategy project")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config")
    parser.add_argument(
        "--mode",
        choices=["download", "train", "evaluate", "demo", "walk-forward"],
        default="demo",
        help="Workflow to run",
    )
    parser.add_argument("--model-path", default=None, help="Path to a saved Stable-Baselines3 DQN model")
    parser.add_argument(
        "--include-dqn",
        action="store_true",
        help="Train and evaluate DQN inside each walk-forward fold. This can be slow.",
    )
    parser.add_argument(
        "--offline-data",
        action="store_true",
        help="Use generated sample data for workflows that normally download market data.",
    )
    return parser.parse_args()


def load_or_generate_data(config, demo: bool = False):
    if demo:
        return generate_sample_data(rows=360)
    return download_market_data(config.data)


def main():
    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(config.reports.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "download":
        df = download_market_data(config.data)
        print(f"Downloaded {len(df)} rows for {config.data.ticker}")
        return

    demo = args.mode == "demo" or args.offline_data
    if args.mode == "walk-forward" and demo:
        minimum_rows = (
            config.walk_forward.train_size
            + config.walk_forward.validation_size
            + config.walk_forward.test_size
            + (config.walk_forward.step_size * max((config.walk_forward.max_folds or 1) - 1, 0))
        )
        df = generate_sample_data(rows=max(520, minimum_rows))
    else:
        df = load_or_generate_data(config, demo=demo)

    if args.mode == "walk-forward":
        if args.include_dqn:
            config.walk_forward.include_dqn = True
        detailed, aggregate, _ = run_walk_forward_validation(
            df, config.environment, config.training, config.walk_forward
        )
        save_walk_forward_outputs(detailed, aggregate, output_dir)
        if aggregate.empty:
            print("No walk-forward results generated.")
        else:
            print(aggregate.to_string(index=False))
            print(f"\nSaved walk-forward reports to: {output_dir.resolve()}")
        return

    train_df, validation_df, test_df = train_validation_test_split(
        df, config.data.train_ratio, config.data.validation_ratio
    )

    model = None
    if args.mode == "train":
        model = train_dqn(train_df, validation_df, config.environment, config.training)
    elif args.mode == "evaluate":
        model_path = args.model_path or Path(config.training.model_dir) / "final_model.zip"
        model = load_dqn_model(model_path, test_df, config.environment)

    results = run_all_strategies(model, train_df, test_df, config.environment)
    table = save_benchmark_outputs(results, config.environment.initial_balance, output_dir)

    plot_equity_curves(results, output_dir / "plots" / "equity_curves.png")
    plot_drawdowns(results, output_dir / "plots" / "drawdowns.png")
    if "DQN" in results and "trade_history" in results["DQN"]:
        plot_price_with_trades(test_df, results["DQN"]["trade_history"], output_dir / "plots" / "dqn_trades.png")

    if table.empty:
        print("No benchmark results generated.")
    else:
        print(table.to_string(index=False))
        print(f"\nSaved reports to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
