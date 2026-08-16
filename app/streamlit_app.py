from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtest import run_all_strategies
from src.config import load_config
from src.data_loader import download_market_data, generate_sample_data, train_validation_test_split
from src.metrics import metrics_table
from src.train import load_dqn_model


st.set_page_config(page_title="RL Trading Strategy Optimizer", layout="wide")
st.title("RL Trading Strategy Optimizer")

config = load_config(ROOT / "config.yaml")

with st.sidebar:
    st.header("Controls")
    ticker = st.text_input("Ticker", value=config.data.ticker)
    start_date = st.text_input("Start date", value=config.data.start_date)
    use_sample = st.checkbox("Use offline demo data", value=True)
    model_path = st.text_input("DQN model path", value=str(ROOT / config.training.model_dir / "final_model.zip"))
    run_button = st.button("Run Backtest", type="primary")

config.data.ticker = ticker
config.data.start_date = start_date


def equity_chart(results: dict[str, dict]):
    fig = go.Figure()
    for strategy, result in results.items():
        values = result.get("portfolio_history")
        if values:
            fig.add_trace(go.Scatter(y=values, mode="lines", name=strategy))
    fig.update_layout(
        title="Portfolio Value",
        xaxis_title="Time Step",
        yaxis_title="Portfolio Value",
        hovermode="x unified",
    )
    return fig


def drawdown_chart(results: dict[str, dict]):
    fig = go.Figure()
    for strategy, result in results.items():
        values = result.get("portfolio_history")
        if not values:
            continue
        series = pd.Series(values, dtype=float)
        drawdown = (series / series.cummax() - 1) * 100
        fig.add_trace(go.Scatter(y=drawdown, mode="lines", name=strategy))
    fig.update_layout(
        title="Drawdown",
        xaxis_title="Time Step",
        yaxis_title="Drawdown (%)",
        hovermode="x unified",
    )
    return fig


if run_button:
    with st.spinner("Running benchmark..."):
        if use_sample:
            df = generate_sample_data(rows=360)
        else:
            df = download_market_data(config.data)

        train_df, _, test_df = train_validation_test_split(df, config.data.train_ratio, config.data.validation_ratio)
        model = None
        model_file = Path(model_path)
        if model_file.exists():
            model = load_dqn_model(model_file, test_df, config.environment)

        results = run_all_strategies(model, train_df, test_df, config.environment)
        table = metrics_table(results, config.environment.initial_balance)

    st.subheader("Performance Summary")
    if table.empty:
        st.warning("No metrics were generated.")
    else:
        st.dataframe(table, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(equity_chart(results), use_container_width=True)
    with col2:
        st.plotly_chart(drawdown_chart(results), use_container_width=True)

    if "DQN" in results and results["DQN"].get("trade_history"):
        st.subheader("DQN Trade Log")
        st.dataframe(pd.DataFrame(results["DQN"]["trade_history"]), use_container_width=True)
else:
    st.info("Choose inputs and run a backtest. Offline demo data works without internet or a trained DQN model.")

