import pytest

from src.metrics import calculate_metrics, max_drawdown


def test_max_drawdown_uses_peak_to_trough():
    assert max_drawdown([100, 120, 90, 130]) == pytest.approx(25.0)


def test_calculate_metrics_returns_core_fields():
    metrics = calculate_metrics([100, 105, 103, 110], initial_balance=100)
    assert metrics["final_value"] == 110
    assert metrics["total_return_pct"] == pytest.approx(10.0)
    assert "sharpe_ratio" in metrics

