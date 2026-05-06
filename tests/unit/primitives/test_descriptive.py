"""Tests for the `descriptive_stats` primitive."""

from __future__ import annotations

import pandas as pd
import pytest

from digest.primitives.descriptive import DescriptiveParams, run


def _mixed_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [25, 30, 35, 40, 45, None],
            "income": [50000.0, 60000.0, 70000.0, 80000.0, 90000.0, 100000.0],
            "region": ["EU", "EU", "US", "US", "APAC", "EU"],
        }
    )


def test_descriptive_runs_on_mixed_dataframe() -> None:
    out = run(_mixed_df(), DescriptiveParams())
    f = out.findings
    assert "age" in f.numeric  # type: ignore[attr-defined]
    assert "income" in f.numeric  # type: ignore[attr-defined]
    assert "region" in f.categorical  # type: ignore[attr-defined]


def test_descriptive_numeric_summary_fields() -> None:
    out = run(_mixed_df(), DescriptiveParams())
    age = out.findings.numeric["age"]  # type: ignore[attr-defined]
    assert age.count == 5
    assert age.n_missing == 1
    assert age.min == 25.0
    assert age.max == 45.0
    assert age.mean == 35.0


def test_descriptive_categorical_top_values_sorted() -> None:
    out = run(_mixed_df(), DescriptiveParams(top_k_categorical=3))
    region = out.findings.categorical["region"]  # type: ignore[attr-defined]
    assert region.n_unique == 3
    counts = [tv.count for tv in region.top_values]
    assert counts == sorted(counts, reverse=True)


def test_descriptive_columns_filter() -> None:
    out = run(_mixed_df(), DescriptiveParams(columns=["age"]))
    assert list(out.findings.numeric) == ["age"]  # type: ignore[attr-defined]
    assert out.findings.categorical == {}  # type: ignore[attr-defined]


def test_descriptive_unknown_column_raises() -> None:
    with pytest.raises(ValueError, match="missing"):
        run(_mixed_df(), DescriptiveParams(columns=["nope"]))


def test_descriptive_quantile_keys_are_stable_strings() -> None:
    out = run(_mixed_df(), DescriptiveParams(quantiles=[0.1, 0.5, 0.9]))
    age = out.findings.numeric["age"]  # type: ignore[attr-defined]
    assert list(age.quantiles) == ["0.1", "0.5", "0.9"]


def test_descriptive_emits_chart() -> None:
    out = run(_mixed_df(), DescriptiveParams())
    assert out.chart_png is not None
    assert out.chart_png.startswith(b"\x89PNG")


def test_descriptive_is_deterministic() -> None:
    df = _mixed_df()
    a = run(df, DescriptiveParams())
    b = run(df, DescriptiveParams())
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
    assert a.chart_png == b.chart_png


def test_descriptive_handles_all_null_numeric() -> None:
    df = pd.DataFrame({"x": [None, None, None]}, dtype="float64")
    out = run(df, DescriptiveParams())
    x = out.findings.numeric["x"]  # type: ignore[attr-defined]
    assert x.count == 0
    assert x.n_missing == 3
    assert x.mean is None
