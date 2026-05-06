"""Tests for the `correlate` primitive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digest.primitives.correlate import CorrelateParams, run


def _correlated_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 100
    a = rng.normal(0, 1, n)
    b = a + rng.normal(0, 0.1, n)  # near-perfectly correlated with a
    c = rng.normal(0, 1, n)  # uncorrelated
    return pd.DataFrame({"a": a, "b": b, "c": c})


def test_correlate_returns_pair_for_each_unordered_pair() -> None:
    df = _correlated_df()
    out = run(df, CorrelateParams())
    assert len(out.findings.pairs) == 3  # type: ignore[attr-defined]


def test_correlate_pairs_are_sorted_by_descending_abs_r() -> None:
    df = _correlated_df()
    out = run(df, CorrelateParams())
    abs_rs = [abs(p.r) for p in out.findings.pairs]  # type: ignore[attr-defined]
    assert abs_rs == sorted(abs_rs, reverse=True)


def test_correlate_strong_pair_has_high_r() -> None:
    df = _correlated_df()
    out = run(df, CorrelateParams())
    top = out.findings.pairs[0]  # type: ignore[attr-defined]
    assert {top.col_a, top.col_b} == {"a", "b"}
    assert abs(top.r) > 0.9


def test_correlate_min_abs_filters_weak_pairs() -> None:
    df = _correlated_df()
    out = run(df, CorrelateParams(min_abs=0.5))
    for p in out.findings.pairs:  # type: ignore[attr-defined]
        assert abs(p.r) >= 0.5


def test_correlate_columns_filter() -> None:
    df = _correlated_df()
    out = run(df, CorrelateParams(columns=["a", "c"]))
    pairs = out.findings.pairs  # type: ignore[attr-defined]
    assert len(pairs) == 1
    assert {pairs[0].col_a, pairs[0].col_b} == {"a", "c"}


def test_correlate_emits_heatmap_chart() -> None:
    out = run(_correlated_df(), CorrelateParams())
    assert out.chart_png is not None
    assert out.chart_png.startswith(b"\x89PNG")


def test_correlate_is_deterministic() -> None:
    df = _correlated_df()
    a = run(df, CorrelateParams())
    b = run(df, CorrelateParams())
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
    assert a.chart_png == b.chart_png


def test_correlate_unknown_column_raises() -> None:
    with pytest.raises(ValueError, match="missing"):
        run(_correlated_df(), CorrelateParams(columns=["a", "nope"]))


def test_correlate_requires_at_least_two_numeric_columns() -> None:
    df = pd.DataFrame({"a": [1, 2, 3]})
    with pytest.raises(ValueError, match="at least two"):
        run(df, CorrelateParams())


def test_correlate_method_spearman() -> None:
    df = _correlated_df()
    out = run(df, CorrelateParams(method="spearman"))
    assert out.findings.method == "spearman"  # type: ignore[attr-defined]
