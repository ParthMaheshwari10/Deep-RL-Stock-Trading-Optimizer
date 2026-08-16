from src.data_loader import generate_sample_data
from src.trading_env import StockTradingEnv


def test_env_reset_returns_expected_shape():
    df = generate_sample_data(rows=120)
    env = StockTradingEnv(df, window_size=20)
    obs, _ = env.reset()
    assert obs.shape[0] == 20


def test_buy_action_reduces_cash_and_records_trade():
    df = generate_sample_data(rows=120)
    env = StockTradingEnv(df, initial_balance=10000)
    env.reset()
    old_balance = env.balance
    env.step(5)
    assert env.balance < old_balance
    assert env.shares_held > 0
    assert len(env.trade_history) == 1


def test_sell_without_holdings_does_not_create_trade():
    df = generate_sample_data(rows=120)
    env = StockTradingEnv(df, initial_balance=10000)
    env.reset()
    env.step(10)
    assert len(env.trade_history) == 0

