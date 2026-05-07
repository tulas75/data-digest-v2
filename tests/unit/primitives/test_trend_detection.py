"""Tests for the `trend_detection` primitive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digest.primitives.trend_detection import TrendDetectionParams, run


def _series(slope: float, n: int = 60, noise: float = 0.05, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    y = slope * np.arange(n, dtype=float) + rng.normal(0.0, noise, n)
    return pd.DataFrame({"date": dates, "value": y})


def test_trend_detection_classifies_monotone_up_as_improving() -> None:
    out = run(_series(slope=0.1), TrendDetectionParams(value_column="value", time_column="date"))
    assert len(out.findings.groups) == 1  # type: ignore[attr-defined]
    g = out.findings.groups[0]  # type: ignore[attr-defined]
    assert g.slope > 0
    assert g.trend == "improving"


def test_trend_detection_classifies_monotone_down_as_declining() -> None:
    out = run(_series(slope=-0.1), TrendDetectionParams(value_column="value", time_column="date"))
    g = out.findings.groups[0]  # type: ignore[attr-defined]
    assert g.slope < 0
    assert g.trend == "declining"


def test_trend_detection_flat_noise_classified_as_stable() -> None:
    # Pure noise around a constant — slope insignificant.
    out = run(
        _series(slope=0.0, noise=1.0),
        TrendDetectionParams(value_column="value", time_column="date"),
    )
    g = out.findings.groups[0]  # type: ignore[attr-defined]
    assert g.trend == "stable"
    assert g.p_value >= 0.05


def test_trend_detection_group_by_produces_one_row_per_group() -> None:
    a = _series(slope=0.1, seed=1).assign(region="north")
    b = _series(slope=-0.1, seed=2).assign(region="south")
    df = pd.concat([a, b], ignore_index=True)
    out = run(
        df,
        TrendDetectionParams(value_column="value", time_column="date", group_by="region"),
    )
    names = [g.name for g in out.findings.groups]  # type: ignore[attr-defined]
    assert names == sorted(names)
    assert names == ["north", "south"]
    by_name = {g.name: g for g in out.findings.groups}  # type: ignore[attr-defined]
    assert by_name["north"].trend == "improving"
    assert by_name["south"].trend == "declining"


def test_trend_detection_group_n_matches_input_rows() -> None:
    a = _series(slope=0.1, n=40, seed=1).assign(region="north")
    b = _series(slope=-0.1, n=20, seed=2).assign(region="south")
    df = pd.concat([a, b], ignore_index=True)
    out = run(
        df,
        TrendDetectionParams(value_column="value", time_column="date", group_by="region"),
    )
    by_name = {g.name: g for g in out.findings.groups}  # type: ignore[attr-defined]
    assert by_name["north"].n == 40
    assert by_name["south"].n == 20


def test_trend_detection_unknown_columns_raise() -> None:
    df = _series(slope=0.1)
    with pytest.raises(ValueError, match="missing"):
        run(df, TrendDetectionParams(value_column="nope", time_column="date"))
    with pytest.raises(ValueError, match="missing"):
        run(df, TrendDetectionParams(value_column="value", time_column="nope"))
    with pytest.raises(ValueError, match="missing"):
        run(
            df,
            TrendDetectionParams(value_column="value", time_column="date", group_by="absent"),
        )


def test_trend_detection_alpha_must_be_in_open_unit_interval() -> None:
    with pytest.raises(ValueError):
        TrendDetectionParams(value_column="v", time_column="t", alpha=0.0)
    with pytest.raises(ValueError):
        TrendDetectionParams(value_column="v", time_column="t", alpha=1.0)


def test_trend_detection_is_deterministic() -> None:
    df = _series(slope=0.1)
    p = TrendDetectionParams(value_column="value", time_column="date")
    a = run(df, p)
    b = run(df, p)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
