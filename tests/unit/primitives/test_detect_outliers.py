"""Tests for the `detect_outliers` primitive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digest.primitives.detect_outliers import DetectOutliersParams, run


def _df_with_known_outliers() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    body = rng.normal(0.0, 1.0, 100).tolist()
    return pd.DataFrame({"x": [*body, 50.0, -50.0, 60.0]})


def test_detect_outliers_iqr_finds_extremes() -> None:
    out = run(_df_with_known_outliers(), DetectOutliersParams(column="x", method="iqr"))
    assert out.findings.n_outliers >= 3  # type: ignore[attr-defined]
    assert out.dataframe is not None
    assert out.dataframe["is_outlier"].sum() == out.findings.n_outliers  # type: ignore[attr-defined]


def test_detect_outliers_iqr_reports_bounds() -> None:
    out = run(_df_with_known_outliers(), DetectOutliersParams(column="x", method="iqr"))
    assert out.findings.lower_bound is not None  # type: ignore[attr-defined]
    assert out.findings.upper_bound is not None  # type: ignore[attr-defined]
    assert out.findings.lower_bound < out.findings.upper_bound  # type: ignore[attr-defined,operator]


def test_detect_outliers_zscore_method() -> None:
    out = run(
        _df_with_known_outliers(),
        DetectOutliersParams(column="x", method="zscore", zscore_threshold=3.0),
    )
    assert out.findings.method == "zscore"  # type: ignore[attr-defined]
    assert out.findings.n_outliers >= 1  # type: ignore[attr-defined]


def test_detect_outliers_isolation_forest_method() -> None:
    out = run(
        _df_with_known_outliers(),
        DetectOutliersParams(column="x", method="isolation_forest", contamination=0.05),
    )
    assert out.findings.method == "isolation_forest"  # type: ignore[attr-defined]
    assert out.findings.n_outliers >= 1  # type: ignore[attr-defined]
    # IsolationForest does not produce closed-form bounds
    assert out.findings.lower_bound is None  # type: ignore[attr-defined]
    assert out.findings.upper_bound is None  # type: ignore[attr-defined]


def test_detect_outliers_emits_chart() -> None:
    out = run(_df_with_known_outliers(), DetectOutliersParams(column="x", method="iqr"))
    assert out.chart_png is not None
    assert out.chart_png.startswith(b"\x89PNG")


def test_detect_outliers_is_deterministic_iqr() -> None:
    df = _df_with_known_outliers()
    p = DetectOutliersParams(column="x", method="iqr")
    a = run(df, p)
    b = run(df, p)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
    assert a.chart_png == b.chart_png


def test_detect_outliers_is_deterministic_isolation_forest() -> None:
    df = _df_with_known_outliers()
    p = DetectOutliersParams(column="x", method="isolation_forest", random_state=42)
    a = run(df, p)
    b = run(df, p)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())


def test_detect_outliers_unknown_column_raises() -> None:
    with pytest.raises(ValueError, match="missing"):
        run(_df_with_known_outliers(), DetectOutliersParams(column="nope"))


def test_detect_outliers_non_numeric_column_raises() -> None:
    df = pd.DataFrame({"x": ["a", "b", "c"]})
    with pytest.raises(ValueError, match="numeric"):
        run(df, DetectOutliersParams(column="x"))


def test_detect_outliers_dataframe_has_is_outlier_bool() -> None:
    out = run(_df_with_known_outliers(), DetectOutliersParams(column="x"))
    assert out.dataframe is not None
    assert out.dataframe["is_outlier"].dtype == bool
