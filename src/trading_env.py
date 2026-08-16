from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd

from src.features import build_features


ACTION_LABELS = [
    "Hold",
    "Buy 20%",
    "Buy 40%",
    "Buy 60%",
    "Buy 80%",
    "Buy 100%",
    "Sell 20%",
    "Sell 40%",
    "Sell 60%",
    "Sell 80%",
    "Sell 100%",
]


class StockTradingEnv(gym.Env):
    """Gymnasium trading environment for single-asset long-only trading."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 100000.0,
        window_size: int = 20,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        max_drawdown_stop: float | None = 0.45,
        include_portfolio_state: bool = True,
        trade_penalty: float = 0.02,
        invalid_action_penalty: float = 0.05,
    ):
        super().__init__()
        required = ["open", "high", "low", "close", "volume"]
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        self.price_df = df[required].copy().astype(float)
        self.feature_df = build_features(df).reset_index(drop=True)

        min_len = min(len(self.price_df), len(self.feature_df))
        self.price_df = self.price_df.iloc[-min_len:].reset_index(drop=True)
        self.feature_df = self.feature_df.iloc[-min_len:].reset_index(drop=True)
        self.dates = pd.Index(df.index[-min_len:])

        self.initial_balance = float(initial_balance)
        self.window_size = int(window_size)
        self.transaction_cost = float(transaction_cost)
        self.slippage = float(slippage)
        self.max_drawdown_stop = max_drawdown_stop
        self.include_portfolio_state = bool(include_portfolio_state)
        self.trade_penalty = float(trade_penalty)
        self.invalid_action_penalty = float(invalid_action_penalty)
        self.portfolio_feature_count = 4 if self.include_portfolio_state else 0

        self.action_space = gym.spaces.Discrete(len(ACTION_LABELS))
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.window_size, self.feature_df.shape[1] + self.portfolio_feature_count),
            dtype=np.float32,
        )
        self.reset()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.balance = self.initial_balance
        self.shares_held = 0.0
        self.current_step = self.window_size
        self.max_portfolio_value = self.initial_balance
        self.portfolio_history: list[float] = [self.initial_balance]
        self.action_history: list[int] = []
        self.reward_history: list[float] = []
        self.trade_history: list[dict[str, Any]] = []
        return self._get_observation(), {}

    def step(self, action: int):
        if self.current_step >= len(self.price_df) - 1:
            return self._get_observation(), 0.0, True, False, self._info()

        action = int(action)
        current_price = self._get_current_price()
        previous_value = self._portfolio_value(current_price)

        trade_executed = self._execute_action(action, current_price)
        self.action_history.append(action)

        self.current_step += 1
        next_price = self._get_current_price()
        new_value = self._portfolio_value(next_price)
        self.portfolio_history.append(new_value)
        self.max_portfolio_value = max(self.max_portfolio_value, new_value)

        step_return = (new_value - previous_value) / previous_value if previous_value > 0 else 0.0
        drawdown = self._current_drawdown(new_value)
        reward = step_return * 100 - drawdown * 25
        if trade_executed:
            reward -= self.trade_penalty
        elif action != 0:
            reward -= self.invalid_action_penalty

        terminated = self.current_step >= len(self.price_df) - 1
        if self.max_drawdown_stop is not None and drawdown >= self.max_drawdown_stop:
            terminated = True
            reward -= 50

        if terminated:
            total_return = (new_value - self.initial_balance) / self.initial_balance
            reward += total_return * 200

        self.reward_history.append(float(reward))
        return self._get_observation(), float(reward), terminated, False, self._info()

    def _get_observation(self) -> np.ndarray:
        start = max(0, self.current_step - self.window_size)
        obs = self.feature_df.iloc[start:self.current_step].values
        if obs.shape[0] < self.window_size:
            pad = np.zeros((self.window_size - obs.shape[0], obs.shape[1]), dtype=np.float32)
            obs = np.vstack([pad, obs])
        if self.include_portfolio_state:
            obs = np.hstack([obs, self._portfolio_state_window(obs.shape[0])])
        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    def _portfolio_state_window(self, rows: int) -> np.ndarray:
        price = self._get_current_price()
        value = max(self._portfolio_value(price), 1e-8)
        position_value = self.shares_held * price
        position_ratio = position_value / value
        cash_ratio = self.balance / value
        drawdown = self._current_drawdown(value)
        asset_return_from_start = price / max(float(self.price_df.iloc[self.window_size]["close"]), 1e-8) - 1
        state = np.array([position_ratio, cash_ratio, drawdown, asset_return_from_start], dtype=np.float32)
        return np.tile(state, (rows, 1))

    def _get_current_price(self) -> float:
        return float(self.price_df.iloc[self.current_step]["close"])

    def _portfolio_value(self, price: float | None = None) -> float:
        current_price = self._get_current_price() if price is None else price
        return float(self.balance + self.shares_held * current_price)

    def _current_drawdown(self, value: float | None = None) -> float:
        portfolio_value = self._portfolio_value() if value is None else value
        if self.max_portfolio_value <= 0:
            return 0.0
        return float((self.max_portfolio_value - portfolio_value) / self.max_portfolio_value)

    def _execute_action(self, action: int, current_price: float) -> bool:
        action_fractions = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        if action == 0:
            return False

        if 1 <= action <= 5:
            fraction = action_fractions[action]
            trade_price = current_price * (1 + self.slippage)
            investment = self.balance * fraction
            shares_to_buy = investment / (trade_price * (1 + self.transaction_cost))
            if shares_to_buy < 0.01:
                return False
            cost = shares_to_buy * trade_price * (1 + self.transaction_cost)
            if cost > self.balance and not np.isclose(cost, self.balance):
                return False
            cost = min(cost, self.balance)
            self.balance -= cost
            self.shares_held += shares_to_buy
            self._record_trade("buy", shares_to_buy, trade_price, cost)
            return True

        elif 6 <= action <= 10:
            fraction = action_fractions[action - 5]
            shares_to_sell = self.shares_held * fraction
            if shares_to_sell < 0.01:
                return False
            trade_price = current_price * (1 - self.slippage)
            proceeds = shares_to_sell * trade_price * (1 - self.transaction_cost)
            self.balance += proceeds
            self.shares_held -= shares_to_sell
            self._record_trade("sell", shares_to_sell, trade_price, proceeds)
            return True

        return False

    def _record_trade(self, action: str, shares: float, price: float, cash_flow: float) -> None:
        portfolio_value = self._portfolio_value(price)
        self.trade_history.append(
            {
                "date": str(self.dates[self.current_step].date()) if hasattr(self.dates[self.current_step], "date") else str(self.dates[self.current_step]),
                "step": self.current_step,
                "action": action,
                "shares": float(shares),
                "price": float(price),
                "cash_flow": float(cash_flow),
                "balance": float(self.balance),
                "shares_held": float(self.shares_held),
                "portfolio_value": float(portfolio_value),
            }
        )

    def _info(self) -> dict[str, Any]:
        price = self._get_current_price()
        return {
            "portfolio_value": self._portfolio_value(price),
            "balance": float(self.balance),
            "shares": float(self.shares_held),
            "price": price,
            "total_trades": len(self.trade_history),
            "drawdown": self._current_drawdown(),
        }

    def render(self):
        info = self._info()
        print(
            f"Step={self.current_step} Price={info['price']:.2f} "
            f"Balance={info['balance']:.2f} Shares={info['shares']:.4f} "
            f"Value={info['portfolio_value']:.2f} Trades={info['total_trades']}"
        )
