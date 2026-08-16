from __future__ import annotations

from datetime import datetime
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import DataConfig


REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(col[0]).lower() for col in df.columns]
    else:
        df.columns = [str(col).lower() for col in df.columns]

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    cleaned = df[REQUIRED_COLUMNS].copy()
    cleaned.index = pd.to_datetime(cleaned.index)
    cleaned = cleaned.astype(float).dropna()
    return cleaned


def download_market_data(config: DataConfig, cache_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Download OHLCV data with local CSV caching and ticker fallbacks."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    end = config.end_date or datetime.now().strftime("%Y-%m-%d")
    tickers = [config.ticker] + [ticker for ticker in config.fallback_tickers if ticker != config.ticker]

    last_error: Exception | None = None
    for ticker in tickers:
        safe_name = ticker.replace("^", "index_").replace(".", "_")
        file_path = cache_path / f"{safe_name}_{config.start_date}_{end}.csv"

        if file_path.exists():
            return _normalize_ohlcv(pd.read_csv(file_path, index_col=0, parse_dates=True))

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df = yf.download(ticker, start=config.start_date, end=end, progress=False)
            cleaned = _normalize_ohlcv(df)
            if len(cleaned) < 100:
                raise ValueError(f"Only {len(cleaned)} usable rows for {ticker}")
            cleaned.to_csv(file_path)
            return cleaned
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"Unable to download market data. Last error: {last_error}")


def train_validation_test_split(
    df: pd.DataFrame, train_ratio: float = 0.70, validation_ratio: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0 <= validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1")

    n_rows = len(df)
    train_end = int(n_rows * train_ratio)
    validation_end = int(n_rows * (train_ratio + validation_ratio))
    return df.iloc[:train_end].copy(), df.iloc[train_end:validation_end].copy(), df.iloc[validation_end:].copy()


def generate_sample_data(rows: int = 320, seed: int = 42) -> pd.DataFrame:
    """Create deterministic OHLCV data for tests and offline demos."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=rows)
    returns = rng.normal(loc=0.0006, scale=0.015, size=rows)
    close = 100 * np.exp(np.cumsum(returns))
    open_ = close * (1 + rng.normal(0, 0.003, rows))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.012, rows))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.012, rows))
    volume = rng.integers(500000, 3000000, rows)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )

