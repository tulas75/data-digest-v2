"""Tests for the `group_ranking` primitive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digest.primitives.group_ranking import GroupRankingParams, run


def _df(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "score": np.concatenate(
                [
                    rng.normal(4.5, 0.2, 30),  # A — top
                    rng.normal(3.0, 0.2, 30),  # B — middle
                    rng.normal(2.0, 0.2, 30),  # C — bottom
                    rng.normal(3.5, 0.2, 30),  # D — middle-high
                ]
            ),
            "group": ["A"] * 30 + ["B"] * 30 + ["C"] * 30 + ["D"] * 30,
            "feature_x": np.concatenate(
                [
                    rng.normal(5.0, 0.1, 30),  # A: very high on feature_x
                    rng.normal(3.0, 0.1, 30),
                    rng.normal(3.0, 0.1, 30),
                    rng.normal(3.0, 0.1, 30),
                ]
            ),
            "feature_y": np.concatenate(
                [
                    rng.normal(3.0, 0.1, 30),
                    rng.normal(3.0, 0.1, 30),
                    rng.normal(1.0, 0.1, 30),  # C: very low on feature_y
                    rng.normal(3.0, 0.1, 30),
                ]
            ),
        }
    )


def test_group_ranking_orders_by_mean_desc() -> None:
    out = run(
        _df(),
        GroupRankingParams(value_column="score", group_column="group"),
    )
    f = out.findings  # type: ignore[attr-defined]
    means = [r.mean for r in f.ranking]
    assert means == sorted(means, reverse=True)
    assert f.ranking[0].name == "A"
    assert f.ranking[-1].name == "C"


def test_group_ranking_top_and_bottom_n() -> None:
    out = run(
        _df(),
        GroupRankingParams(
            value_column="score", group_column="group", top_n=2, bottom_n=2
        ),
    )
    f = out.findings  # type: ignore[attr-defined]
    assert f.top_groups == ["A", "D"]
    # Bottom-2 in worst-first order.
    assert f.bottom_groups == ["C", "B"]


def test_group_ranking_delta_vs_overall() -> None:
    out = run(
        _df(),
        GroupRankingParams(value_column="score", group_column="group"),
    )
    f = out.findings  # type: ignore[attr-defined]
    by_name = {r.name: r for r in f.ranking}
    # A is well above overall mean; C is well below.
    assert by_name["A"].delta_vs_overall > 0
    assert by_name["C"].delta_vs_overall < 0


def test_group_ranking_strengths_and_weaknesses() -> None:
    out = run(
        _df(),
        GroupRankingParams(
            value_column="score",
            group_column="group",
            feature_columns=["feature_x", "feature_y"],
        ),
    )
    f = out.findings  # type: ignore[attr-defined]
    by_name = {n.name: n for n in f.notes}
    # The two clear-cut signals: A is far above on feature_x; C is far below on feature_y.
    assert "feature_x" in by_name["A"].strengths
    assert "feature_y" in by_name["C"].weaknesses
    # The opposite-class assertion: A should NOT be flagged with a weakness on feature_x,
    # and C should NOT be flagged with a strength on feature_y.
    assert "feature_x" not in by_name["A"].weaknesses
    assert "feature_y" not in by_name["C"].strengths


def test_group_ranking_handles_empty_features() -> None:
    out = run(
        _df(),
        GroupRankingParams(value_column="score", group_column="group"),
    )
    assert out.findings.notes == []  # type: ignore[attr-defined]
    assert out.findings.feature_columns == []  # type: ignore[attr-defined]


def test_group_ranking_unknown_columns_raise() -> None:
    df = _df()
    with pytest.raises(ValueError, match="missing"):
        run(df, GroupRankingParams(value_column="nope", group_column="group"))
    with pytest.raises(ValueError, match="missing"):
        run(df, GroupRankingParams(value_column="score", group_column="absent"))
    with pytest.raises(ValueError, match="missing"):
        run(
            df,
            GroupRankingParams(
                value_column="score",
                group_column="group",
                feature_columns=["nope"],
            ),
        )


def test_group_ranking_value_must_be_numeric() -> None:
    df = pd.DataFrame({"score": ["a", "b"], "group": ["A", "B"]})
    with pytest.raises(ValueError, match="numeric"):
        run(df, GroupRankingParams(value_column="score", group_column="group"))
    # Per design, the styled table is the rendering — no chart.


def test_group_ranking_is_deterministic() -> None:
    df = _df()
    p = GroupRankingParams(
        value_column="score",
        group_column="group",
        feature_columns=["feature_x", "feature_y"],
    )
    a = run(df, p)
    b = run(df, p)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
