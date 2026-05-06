"""Tests for the `compare_groups` primitive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digest.primitives.compare_groups import CompareGroupsParams, run


def _two_group_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 50
    return pd.DataFrame(
        {
            "value": np.concatenate([rng.normal(0, 1, n), rng.normal(2, 1, n)]),
            "group": ["A"] * n + ["B"] * n,
        }
    )


def _three_group_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 30
    return pd.DataFrame(
        {
            "value": np.concatenate(
                [rng.normal(0, 1, n), rng.normal(1, 1, n), rng.normal(3, 1, n)]
            ),
            "group": ["A"] * n + ["B"] * n + ["C"] * n,
        }
    )


def test_compare_groups_auto_uses_t_for_two_groups() -> None:
    out = run(_two_group_df(), CompareGroupsParams(value_column="value", group_column="group"))
    assert out.findings.test_used == "t"  # type: ignore[attr-defined]
    assert out.findings.significant is True  # type: ignore[attr-defined]


def test_compare_groups_auto_uses_anova_for_three_groups() -> None:
    out = run(_three_group_df(), CompareGroupsParams(value_column="value", group_column="group"))
    assert out.findings.test_used == "anova"  # type: ignore[attr-defined]


def test_compare_groups_groups_sorted_by_name() -> None:
    out = run(_three_group_df(), CompareGroupsParams(value_column="value", group_column="group"))
    names = [g.name for g in out.findings.groups]  # type: ignore[attr-defined]
    assert names == sorted(names)


def test_compare_groups_per_group_summary_correct() -> None:
    df = _two_group_df()
    out = run(df, CompareGroupsParams(value_column="value", group_column="group"))
    a = next(g for g in out.findings.groups if g.name == "A")  # type: ignore[attr-defined]
    expected_n = int((df["group"] == "A").sum())
    assert a.n == expected_n
    assert a.mean == pytest.approx(df.loc[df["group"] == "A", "value"].mean())


def test_compare_groups_explicit_kruskal() -> None:
    out = run(
        _three_group_df(),
        CompareGroupsParams(value_column="value", group_column="group", test="kruskal"),
    )
    assert out.findings.test_used == "kruskal"  # type: ignore[attr-defined]


def test_compare_groups_explicit_mannwhitney_two_groups() -> None:
    out = run(
        _two_group_df(),
        CompareGroupsParams(value_column="value", group_column="group", test="mannwhitney"),
    )
    assert out.findings.test_used == "mannwhitney"  # type: ignore[attr-defined]


def test_compare_groups_emits_chart() -> None:
    out = run(_two_group_df(), CompareGroupsParams(value_column="value", group_column="group"))
    assert out.chart_png is not None
    assert out.chart_png.startswith(b"\x89PNG")


def test_compare_groups_is_deterministic() -> None:
    df = _two_group_df()
    params = CompareGroupsParams(value_column="value", group_column="group")
    a = run(df, params)
    b = run(df, params)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
    assert a.chart_png == b.chart_png


def test_compare_groups_t_test_requires_two_groups() -> None:
    with pytest.raises(ValueError, match="t-test"):
        run(
            _three_group_df(),
            CompareGroupsParams(value_column="value", group_column="group", test="t"),
        )


def test_compare_groups_unknown_columns_raise() -> None:
    df = _two_group_df()
    with pytest.raises(ValueError, match="missing"):
        run(df, CompareGroupsParams(value_column="nope", group_column="group"))
    with pytest.raises(ValueError, match="missing"):
        run(df, CompareGroupsParams(value_column="value", group_column="nope"))


def test_compare_groups_requires_at_least_two_groups() -> None:
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0], "group": ["A", "A", "A"]})
    with pytest.raises(ValueError, match="at least 2"):
        run(df, CompareGroupsParams(value_column="value", group_column="group"))
