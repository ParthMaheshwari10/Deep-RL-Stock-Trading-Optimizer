from __future__ import annotations

from pathlib import Path

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

from src.config import EnvironmentConfig, TrainingConfig
from src.trading_env import StockTradingEnv


def make_env(df, env_config: EnvironmentConfig, seed: int | None = None):
    def _init():
        env = StockTradingEnv(
            df,
            initial_balance=env_config.initial_balance,
            window_size=env_config.window_size,
            transaction_cost=env_config.transaction_cost,
            slippage=env_config.slippage,
            max_drawdown_stop=env_config.max_drawdown_stop,
            include_portfolio_state=env_config.include_portfolio_state,
            trade_penalty=env_config.trade_penalty,
            invalid_action_penalty=env_config.invalid_action_penalty,
        )
        if seed is not None:
            env.reset(seed=seed)
        return env

    return _init


def train_dqn(train_df, validation_df, env_config: EnvironmentConfig, train_config: TrainingConfig) -> DQN:
    Path(train_config.model_dir).mkdir(parents=True, exist_ok=True)
    set_random_seed(train_config.seed)

    train_env = DummyVecEnv([make_env(train_df, env_config, seed=train_config.seed)])
    validation_env = DummyVecEnv([make_env(validation_df, env_config, seed=train_config.seed + 100)])

    eval_callback = EvalCallback(
        validation_env,
        best_model_save_path=train_config.model_dir,
        log_path=train_config.model_dir,
        eval_freq=max(5000, train_config.total_timesteps // 10),
        deterministic=True,
        render=False,
        verbose=train_config.verbose,
    )

    model = DQN(
        "MlpPolicy",
        train_env,
        learning_rate=train_config.learning_rate,
        buffer_size=train_config.buffer_size,
        learning_starts=train_config.learning_starts,
        batch_size=train_config.batch_size,
        gamma=train_config.gamma,
        exploration_fraction=train_config.exploration_fraction,
        exploration_final_eps=train_config.exploration_final_eps,
        target_update_interval=train_config.target_update_interval,
        policy_kwargs={"net_arch": train_config.net_arch},
        tensorboard_log=train_config.model_dir,
        verbose=train_config.verbose,
        seed=train_config.seed,
    )
    model.learn(total_timesteps=train_config.total_timesteps, callback=eval_callback)
    model.save(Path(train_config.model_dir) / "final_model")
    return model


def load_dqn_model(model_path: str | Path, df, env_config: EnvironmentConfig) -> DQN:
    env = DummyVecEnv([make_env(df, env_config)])
    return DQN.load(str(model_path), env=env)
