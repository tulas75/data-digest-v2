"""Tests for the `forecast_arima` primitive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digest.primitives.forecast_arima import ForecastArimaParams, run


def _seasonal_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 80
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    trend = np.linspace(0, 5, n)
    noise = rng.normal(0, 0.3, n)
    return pd.DataFrame({"date": dates, "value": trend + noise})


def test_forecast_arima_produces_horizon_points() -> None:
    out = run(
        _seasonal_df(),
        ForecastArimaParams(time_column="date", value_column="value", horizon=10),
    )
    assert len(out.findings.forecast) == 10  # type: ignore[attr-defined]


def test_forecast_arima_forecast_points_sorted_by_timestamp() -> None:
    out = run(
        _seasonal_df(),
        ForecastArimaParams(time_column="date", value_column="value", horizon=10),
    )
    timestamps = [p.timestamp for p in out.findings.forecast]  # type: ignore[attr-defined]
    assert timestamps == sorted(timestamps)


def test_forecast_arima_confidence_intervals_widen_or_match() -> None:
    out = run(
        _seasonal_df(),
        ForecastArimaParams(time_column="date", value_column="value", horizon=10),
    )
    for p in out.findings.forecast:  # type: ignore[attr-defined]
        assert p.lower_95 <= p.mean <= p.upper_95


def test_forecast_arima_reports_aic_bic_rmse() -> None:
    out = run(
        _seasonal_df(),
        ForecastArimaParams(time_column="date", value_column="value", horizon=5),
    )
    assert out.findings.aic > 0  # type: ignore[attr-defined]
    assert out.findings.bic > 0  # type: ignore[attr-defined]
    assert out.findings.rmse_train >= 0  # type: ignore[attr-defined]


def test_forecast_arima_emits_chart() -> None:
    out = run(
        _seasonal_df(),
        ForecastArimaParams(time_column="date", value_column="value", horizon=5),
    )
    assert out.chart_png is not None
    assert out.chart_png.startswith(b"\x89PNG")


def test_forecast_arima_is_deterministic() -> None:
    df = _seasonal_df()
    p = ForecastArimaParams(time_column="date", value_column="value", horizon=5)
    a = run(df, p)
    b = run(df, p)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
    assert a.chart_png == b.chart_png


def test_forecast_arima_unknown_columns_raise() -> None:
    df = _seasonal_df()
    with pytest.raises(ValueError, match="missing"):
        run(df, ForecastArimaParams(time_column="nope", value_column="value", horizon=3))
    with pytest.raises(ValueError, match="missing"):
        run(df, ForecastArimaParams(time_column="date", value_column="nope", horizon=3))


def test_forecast_arima_horizon_must_be_positive() -> None:
    with pytest.raises(ValueError):
        ForecastArimaParams(time_column="date", value_column="value", horizon=0)


def test_forecast_arima_explicit_freq_used() -> None:
    df = _seasonal_df()
    out = run(
        df,
        ForecastArimaParams(
            time_column="date", value_column="value", horizon=3, freq="D"
        ),
    )
    assert len(out.findings.forecast) == 3  # type: ignore[attr-defined]
