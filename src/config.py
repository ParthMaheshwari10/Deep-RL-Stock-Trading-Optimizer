from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    ticker: str = "RELIANCE.NS"
    start_date: str = "2020-01-01"
    end_date: str | None = None
    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    fallback_tickers: list[str] = field(
        default_factory=lambda: ["NIFTYBEES.NS", "^NSEI", "^NSEBANK", "TCS.NS", "INFY.NS"]
    )


@dataclass
class EnvironmentConfig:
    initial_balance: float = 100000.0
    window_size: int = 20
    transaction_cost: float = 0.001
    slippage: float = 0.0005
    max_drawdown_stop: float | None = 0.45
    include_portfolio_state: bool = True
    trade_penalty: float = 0.02
    invalid_action_penalty: float = 0.05


@dataclass
class TrainingConfig:
    total_timesteps: int = 150000
    learning_rate: float = 5e-4
    buffer_size: int = 50000
    learning_starts: int = 10000
    batch_size: int = 64
    gamma: float = 0.99
    exploration_fraction: float = 0.30
    exploration_final_eps: float = 0.02
    target_update_interval: int = 1000
    seed: int = 42
    model_dir: str = "models"
    net_arch: list[int] = field(default_factory=lambda: [512, 512, 256])
    verbose: int = 1


@dataclass
class ReportsConfig:
    output_dir: str = "reports"


@dataclass
class WalkForwardConfig:
    train_size: int = 252
    validation_size: int = 63
    test_size: int = 63
    step_size: int = 63
    max_folds: int | None = 5
    include_dqn: bool = False


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    reports: ReportsConfig = field(default_factory=ReportsConfig)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)


def _dataclass_from_dict(cls: type, values: dict[str, Any]):
    valid = {field_name for field_name in cls.__dataclass_fields__}
    return cls(**{key: value for key, value in values.items() if key in valid})


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        return AppConfig()

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return AppConfig(
        data=_dataclass_from_dict(DataConfig, raw.get("data", {})),
        environment=_dataclass_from_dict(EnvironmentConfig, raw.get("environment", {})),
        training=_dataclass_from_dict(TrainingConfig, raw.get("training", {})),
        reports=_dataclass_from_dict(ReportsConfig, raw.get("reports", {})),
        walk_forward=_dataclass_from_dict(WalkForwardConfig, raw.get("walk_forward", {})),
    )
