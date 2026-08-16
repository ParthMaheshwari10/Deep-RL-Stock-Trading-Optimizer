from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float)
    volume = df["volume"].astype(float)

    features = pd.DataFrame(index=df.index)
    features["returns"] = close.pct_change()
    features["log_returns"] = np.log(close / close.shift(1))
    features["high_low_ratio"] = (high - low) / (close + 1e-8)
    features["close_open_ratio"] = (close - open_) / (open_ + 1e-8)

    for period in [5, 10, 20, 50]:
        moving_average = close.rolling(period).mean()
        features[f"ma_{period}_ratio"] = close / (moving_average + 1e-8) - 1

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    features["rsi_normalized"] = (rsi - 50) / 50

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    features["macd_normalized"] = macd / (close + 1e-8)
    features["macd_signal_normalized"] = signal / (close + 1e-8)
    features["macd_histogram"] = (macd - signal) / (close + 1e-8)

    bb_middle = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    features["bb_position"] = (close - bb_middle) / (bb_std + 1e-8)
    features["bb_width"] = (2 * bb_std) / (bb_middle + 1e-8)

    volume_average = volume.rolling(20).mean()
    features["volume_ratio"] = volume / (volume_average + 1e-8) - 1
    features["price_volume"] = features["returns"] * features["volume_ratio"]
    features["volatility"] = close.rolling(20).std() / (close.rolling(20).mean() + 1e-8)

    for period in [3, 5, 10, 20]:
        features[f"momentum_{period}"] = close.pct_change(period)

    for period in [10, 20, 50]:
        period_high = high.rolling(period).max()
        period_low = low.rolling(period).min()
        features[f"price_position_{period}"] = (close - period_low) / (period_high - period_low + 1e-8)

    return features.replace([np.inf, -np.inf], np.nan).fillna(0.0)

