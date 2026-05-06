"""Tests for the `profile_groups` primitive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digest.primitives.profile_groups import ProfileGroupsParams, run


def _grouped_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 30
    return pd.DataFrame(
        {
            "group": ["A"] * n + ["B"] * n + ["C"] * n,
            "x": np.concatenate(
                [rng.normal(0, 1, n), rng.normal(2, 1, n), rng.normal(5, 1, n)]
            ),
            "y": np.concatenate(
                [rng.normal(10, 1, n), rng.normal(10, 1, n), rng.normal(10, 1, n)]
            ),
        }
    )


def test_profile_groups_emits_one_profile_per_group() -> None:
    out = run(_grouped_df(), ProfileGroupsParams(group_column="group"))
    assert len(out.findings.groups) == 3  # type: ignore[attr-defined]


def test_profile_groups_groups_sorted_by_name() -> None:
    out = run(_grouped_df(), ProfileGroupsParams(group_column="group"))
    names = [g.name for g in out.findings.groups]  # type: ignore[attr-defined]
    assert names == sorted(names)


def test_profile_groups_per_feature_stats_present() -> None:
    out = run(_grouped_df(), ProfileGroupsParams(group_column="group"))
    g = out.findings.groups[0]  # type: ignore[attr-defined]
    assert "x" in g.features
    assert g.features["x"].mean is not None


def test_profile_groups_effect_size_strong_for_separating_feature() -> None:
    out = run(_grouped_df(), ProfileGroupsParams(group_column="group"))
    g_c = next(g for g in out.findings.groups if g.name == "C")  # type: ignore[attr-defined]
    # x clearly separates group C; y does not
    assert abs(g_c.features["x"].effect_size_vs_overall) > abs(
        g_c.features["y"].effect_size_vs_overall
    )


def test_profile_groups_explicit_features_filter() -> None:
    out = run(
        _grouped_df(),
        ProfileGroupsParams(group_column="group", feature_columns=["x"]),
    )
    g = out.findings.groups[0]  # type: ignore[attr-defined]
    assert list(g.features) == ["x"]


def test_profile_groups_emits_chart() -> None:
    out = run(_grouped_df(), ProfileGroupsParams(group_column="group"))
    assert out.chart_png is not None
    assert out.chart_png.startswith(b"\x89PNG")


def test_profile_groups_is_deterministic() -> None:
    df = _grouped_df()
    p = ProfileGroupsParams(group_column="group")
    a = run(df, p)
    b = run(df, p)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
    assert a.chart_png == b.chart_png


def test_profile_groups_unknown_group_column_raises() -> None:
    with pytest.raises(ValueError, match="missing"):
        run(_grouped_df(), ProfileGroupsParams(group_column="nope"))


def test_profile_groups_unknown_feature_raises() -> None:
    df = _grouped_df()
    with pytest.raises(ValueError, match="missing"):
        run(df, ProfileGroupsParams(group_column="group", feature_columns=["nope"]))


def test_profile_groups_n_per_group_sums_to_total() -> None:
    df = _grouped_df()
    out = run(df, ProfileGroupsParams(group_column="group"))
    total = sum(g.n for g in out.findings.groups)  # type: ignore[attr-defined]
    assert total == len(df)
