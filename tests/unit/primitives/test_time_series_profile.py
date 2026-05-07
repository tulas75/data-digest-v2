"""Tests for the `time_series_profile` primitive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digest.primitives.time_series_profile import TimeSeriesProfileParams, run


def _stationary_df(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame({"date": dates, "value": rng.normal(0.0, 1.0, n)})


def _trended_df(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {"date": dates, "value": np.linspace(0.0, 50.0, n) + rng.normal(0.0, 0.5, n)}
    )


def test_time_series_profile_stationary_classified_as_stationary() -> None:
    out = run(
        _stationary_df(),
        TimeSeriesProfileParams(value_column="value", time_column="date"),
    )
    assert out.findings.is_stationary is True  # type: ignore[attr-defined]
    assert out.findings.adf_pvalue is not None  # type: ignore[attr-defined]
    assert out.findings.adf_pvalue < 0.05  # type: ignore[attr-defined]


def test_time_series_profile_trended_classified_as_non_stationary() -> None:
    out = run(
        _trended_df(),
        TimeSeriesProfileParams(value_column="value", time_column="date"),
    )
    assert out.findings.is_stationary is False  # type: ignore[attr-defined]


def test_time_series_profile_counts_missing_timestamps_under_freq() -> None:
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    # Drop two interior days; the daily-freq full range should flag 2 missing.
    df = pd.DataFrame({"date": dates, "value": np.arange(10.0)})
    df = df.drop(index=[3, 6]).reset_index(drop=True)
    out = run(
        df,
        TimeSeriesProfileParams(value_column="value", time_column="date", freq="D"),
    )
    assert out.findings.n_missing_under_freq == 2  # type: ignore[attr-defined]
    assert out.findings.n_observations == 8  # type: ignore[attr-defined]


def test_time_series_profile_infers_daily_freq() -> None:
    out = run(
        _stationary_df(),
        TimeSeriesProfileParams(value_column="value", time_column="date"),
    )
    assert out.findings.freq == "D"  # type: ignore[attr-defined]
    assert out.findings.seasonality_lag == 7  # type: ignore[attr-defined]


def test_time_series_profile_reports_descriptive_stats() -> None:
    out = run(
        _trended_df(),
        TimeSeriesProfileParams(value_column="value", time_column="date"),
    )
    f = out.findings  # type: ignore[attr-defined]
    assert f.mean is not None and f.std is not None
    assert f.min is not None and f.max is not None
    assert f.min <= f.mean <= f.max


def test_time_series_profile_unknown_columns_raise() -> None:
    df = _stationary_df()
    with pytest.raises(ValueError, match="missing"):
        run(df, TimeSeriesProfileParams(value_column="nope", time_column="date"))
    with pytest.raises(ValueError, match="missing"):
        run(df, TimeSeriesProfileParams(value_column="value", time_column="nope"))


def test_time_series_profile_is_deterministic() -> None:
    df = _trended_df()
    p = TimeSeriesProfileParams(value_column="value", time_column="date")
    a = run(df, p)
    b = run(df, p)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
