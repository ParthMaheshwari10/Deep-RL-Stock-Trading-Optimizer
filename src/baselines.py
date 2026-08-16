from __future__ import annotations

from typing import Any
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def buy_and_hold(test_data: pd.DataFrame, initial_balance: float = 100000.0) -> dict[str, Any]:
    prices = test_data["close"].astype(float)
    shares = initial_balance / prices.iloc[0]
    portfolio_values = (shares * prices).tolist()
    return {
        "portfolio_history": portfolio_values,
        "final_portfolio_value": float(portfolio_values[-1]),
        "total_trades": 1,
        "trade_history": [{"action": "buy", "step": 0, "shares": float(shares), "price": float(prices.iloc[0])}],
    }


def moving_average_crossover(
    test_data: pd.DataFrame,
    initial_balance: float = 100000.0,
    short_window: int = 10,
    long_window: int = 30,
    transaction_cost: float = 0.001,
) -> dict[str, Any]:
    prices = test_data["close"].astype(float).reset_index(drop=True)
    short_ma = prices.rolling(short_window).mean()
    long_ma = prices.rolling(long_window).mean()
    balance = initial_balance
    shares = 0.0
    portfolio_history = [initial_balance]
    trades = []

    for i in range(1, len(prices)):
        price = float(prices.iloc[i])
        if i >= long_window:
            crossed_up = short_ma.iloc[i] > long_ma.iloc[i] and short_ma.iloc[i - 1] <= long_ma.iloc[i - 1]
            crossed_down = short_ma.iloc[i] < long_ma.iloc[i] and short_ma.iloc[i - 1] >= long_ma.iloc[i - 1]

            if crossed_up and balance > 0:
                shares_to_buy = balance / (price * (1 + transaction_cost))
                cost = shares_to_buy * price * (1 + transaction_cost)
                balance -= cost
                shares += shares_to_buy
                trades.append({"step": i, "action": "buy", "shares": shares_to_buy, "price": price})
            elif crossed_down and shares > 0:
                proceeds = shares * price * (1 - transaction_cost)
                trades.append({"step": i, "action": "sell", "shares": shares, "price": price})
                balance += proceeds
                shares = 0.0

        portfolio_history.append(float(balance + shares * price))

    return {
        "portfolio_history": portfolio_history,
        "final_portfolio_value": float(portfolio_history[-1]),
        "total_trades": len(trades),
        "trade_history": trades,
    }


def rsi_strategy(
    test_data: pd.DataFrame,
    initial_balance: float = 100000.0,
    lower_threshold: float = 30,
    upper_threshold: float = 70,
    transaction_cost: float = 0.001,
) -> dict[str, Any]:
    prices = test_data["close"].astype(float).reset_index(drop=True)
    delta = prices.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))

    balance = initial_balance
    shares = 0.0
    portfolio_history = [initial_balance]
    trades = []

    for i in range(1, len(prices)):
        price = float(prices.iloc[i])
        signal = rsi.iloc[i]
        if signal < lower_threshold and balance > 0:
            shares_to_buy = balance / (price * (1 + transaction_cost))
            cost = shares_to_buy * price * (1 + transaction_cost)
            balance -= cost
            shares += shares_to_buy
            trades.append({"step": i, "action": "buy", "shares": shares_to_buy, "price": price})
        elif signal > upper_threshold and shares > 0:
            proceeds = shares * price * (1 - transaction_cost)
            trades.append({"step": i, "action": "sell", "shares": shares, "price": price})
            balance += proceeds
            shares = 0.0
        portfolio_history.append(float(balance + shares * price))

    return {
        "portfolio_history": portfolio_history,
        "final_portfolio_value": float(portfolio_history[-1]),
        "total_trades": len(trades),
        "trade_history": trades,
    }


class ARIMATrader:
    def __init__(self, initial_balance: float = 100000.0, transaction_cost: float = 0.001):
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.model_params = (1, 0, 1)

    def fit(self, train_data: pd.DataFrame) -> "ARIMATrader":
        prices = train_data["close"].astype(float)
        log_returns = np.log(prices / prices.shift(1)).dropna()
        best_aic = float("inf")
        for p in range(4):
            for q in range(4):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model = ARIMA(log_returns, order=(p, 0, q)).fit()
                    if model.aic < best_aic:
                        best_aic = model.aic
                        self.model_params = (p, 0, q)
                except Exception:
                    continue
        return self

    def trade(self, test_data: pd.DataFrame, lookback_window: int = 50, threshold: float = 0.01) -> dict[str, Any]:
        prices = test_data["close"].astype(float).reset_index(drop=True)
        log_returns = np.log(prices / prices.shift(1)).fillna(0)
        balance = self.initial_balance
        shares = 0.0
        portfolio_history = [self.initial_balance]
        predictions = []
        trades = []

        for i in range(lookback_window, len(prices)):
            price = float(prices.iloc[i])
            recent_returns = log_returns.iloc[max(0, i - lookback_window):i]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted = ARIMA(recent_returns, order=self.model_params).fit()
                forecast = fitted.forecast(steps=1)
                predicted_return = float(forecast.iloc[0] if hasattr(forecast, "iloc") else forecast[0])
            except Exception:
                predicted_return = 0.0
            predictions.append(predicted_return)

            if predicted_return > threshold and balance > 0:
                investment = balance * 0.5
                shares_to_buy = investment / (price * (1 + self.transaction_cost))
                cost = shares_to_buy * price * (1 + self.transaction_cost)
                balance -= cost
                shares += shares_to_buy
                trades.append({"step": i, "action": "buy", "shares": shares_to_buy, "price": price, "prediction": predicted_return})
            elif predicted_return < -threshold and shares > 0:
                shares_to_sell = shares * 0.5
                proceeds = shares_to_sell * price * (1 - self.transaction_cost)
                balance += proceeds
                shares -= shares_to_sell
                trades.append({"step": i, "action": "sell", "shares": shares_to_sell, "price": price, "prediction": predicted_return})

            portfolio_history.append(float(balance + shares * price))

        if len(portfolio_history) < len(prices):
            portfolio_history = [self.initial_balance] * (len(prices) - len(portfolio_history)) + portfolio_history

        return {
            "portfolio_history": portfolio_history,
            "final_portfolio_value": float(portfolio_history[-1]),
            "total_trades": len(trades),
            "trade_history": trades,
            "predictions": predictions,
        }
