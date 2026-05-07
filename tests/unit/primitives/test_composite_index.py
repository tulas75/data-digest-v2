"""Tests for the `composite_index` primitive."""

from __future__ import annotations

import pandas as pd
import pytest

from digest.primitives.composite_index import CompositeIndexParams, run


def _df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "q4": [1, 2, 3, 4, 4, 4],
            "q5": [2, 2, 3, 3, 4, 4],
            "q6": [4, 4, 4, 4, 4, 4],
            "q16": [
                "molto_probabile",
                "probabile",
                "poco_probabile",
                "improbabile",
                "molto_probabile",
                "molto_probabile",
            ],
        }
    )


def _nps_mapping() -> dict[str, str]:
    return {
        "molto_probabile": "promoter",
        "probabile": "passive",
        "poco_probabile": "detractor",
        "improbabile": "detractor",
    }


def test_composite_index_equal_weights_when_unspecified() -> None:
    out = run(_df(), CompositeIndexParams(value_columns=["q4", "q5", "q6"]))
    weights = out.findings.weights  # type: ignore[attr-defined]
    assert pytest.approx(weights["q4"], rel=1e-6) == 1 / 3
    assert pytest.approx(weights["q5"], rel=1e-6) == 1 / 3
    assert pytest.approx(weights["q6"], rel=1 / 3) == 1 / 3


def test_composite_index_weighted_mean_matches_manual() -> None:
    df = _df()
    out = run(df, CompositeIndexParams(value_columns=["q4", "q5", "q6"]))
    expected = (df["q4"].mean() + df["q5"].mean() + df["q6"].mean()) / 3
    assert pytest.approx(out.findings.weighted_mean, rel=1e-6) == expected  # type: ignore[attr-defined]


def test_composite_index_explicit_weights_normalised() -> None:
    out = run(
        _df(),
        CompositeIndexParams(
            value_columns=["q4", "q5", "q6"],
            weights={"q4": 2.0, "q5": 1.0, "q6": 1.0},
        ),
    )
    weights = out.findings.weights  # type: ignore[attr-defined]
    assert pytest.approx(sum(weights.values()), rel=1e-9) == 1.0
    assert weights["q4"] > weights["q5"]


def test_composite_index_nps_calculated_correctly() -> None:
    out = run(
        _df(),
        CompositeIndexParams(
            value_columns=["q4"],
            nps_column="q16",
            nps_mapping=_nps_mapping(),
        ),
    )
    nps = out.findings.nps  # type: ignore[attr-defined]
    # 6 responses: 3 promoters, 1 passive, 2 detractors
    assert nps.n == 6
    assert nps.promoter == 3
    assert nps.passive == 1
    assert nps.detractor == 2
    # NPS = 50% promoters - 33.3% detractors = 16.7
    assert pytest.approx(nps.score, abs=0.5) == 50.0 - (2 * 100 / 6)


def test_composite_index_nps_requires_both_column_and_mapping() -> None:
    with pytest.raises(ValueError, match="set together"):
        run(
            _df(),
            CompositeIndexParams(value_columns=["q4"], nps_column="q16"),
        )
    with pytest.raises(ValueError, match="set together"):
        run(
            _df(),
            CompositeIndexParams(
                value_columns=["q4"], nps_mapping=_nps_mapping()
            ),
        )


def test_composite_index_weights_must_reference_value_columns() -> None:
    with pytest.raises(ValueError, match="unknown columns"):
        run(
            _df(),
            CompositeIndexParams(
                value_columns=["q4"], weights={"q4": 1.0, "absent": 0.5}
            ),
        )


def test_composite_index_unknown_columns_raise() -> None:
    df = _df()
    with pytest.raises(ValueError, match="missing"):
        run(df, CompositeIndexParams(value_columns=["nope"]))
    with pytest.raises(ValueError, match="missing"):
        run(
            df,
            CompositeIndexParams(
                value_columns=["q4"],
                nps_column="absent",
                nps_mapping=_nps_mapping(),
            ),
        )


def test_composite_index_value_columns_must_be_numeric() -> None:
    df = _df()
    with pytest.raises(ValueError, match="numeric"):
        run(df, CompositeIndexParams(value_columns=["q16"]))


def test_composite_index_nps_mapping_targets_must_be_valid() -> None:
    df = _df()
    with pytest.raises(ValueError, match="nps_mapping"):
        run(
            df,
            CompositeIndexParams(
                value_columns=["q4"],
                nps_column="q16",
                nps_mapping={"molto_probabile": "fan"},  # bad target class
            ),
        )


def test_composite_index_is_deterministic() -> None:
    df = _df()
    p = CompositeIndexParams(
        value_columns=["q4", "q5", "q6"],
        nps_column="q16",
        nps_mapping=_nps_mapping(),
    )
    a = run(df, p)
    b = run(df, p)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
