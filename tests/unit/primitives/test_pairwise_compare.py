"""Tests for the `pairwise_compare` primitive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digest.primitives.pairwise_compare import (
    PairwiseCompareParams,
    _adjust,
    run,
)


def _df(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "score": np.concatenate(
                [
                    rng.normal(3.0, 0.5, 30),  # group A — low
                    rng.normal(5.0, 0.5, 30),  # group B — high
                    rng.normal(3.1, 0.5, 30),  # group C — close to A
                ]
            ),
            "group": ["A"] * 30 + ["B"] * 30 + ["C"] * 30,
        }
    )


def test_pairwise_compare_emits_all_pairs() -> None:
    out = run(_df(), PairwiseCompareParams(value_column="score", group_column="group"))
    f = out.findings  # type: ignore[attr-defined]
    assert f.n_groups == 3
    assert f.n_pairs == 3  # 3*2/2
    pair_set = {(p.a, p.b) for p in f.pairs}
    assert pair_set == {("A", "B"), ("A", "C"), ("B", "C")}


def test_pairwise_compare_finds_significant_pair() -> None:
    out = run(_df(), PairwiseCompareParams(value_column="score", group_column="group"))
    f = out.findings  # type: ignore[attr-defined]
    by_pair = {(p.a, p.b): p for p in f.pairs}
    # B is clearly different from A and C; A and C overlap.
    assert by_pair[("A", "B")].significant is True
    assert by_pair[("B", "C")].significant is True
    assert by_pair[("A", "C")].significant is False
    assert f.n_significant == 2


def test_pairwise_compare_t_test_option_runs() -> None:
    out = run(
        _df(),
        PairwiseCompareParams(
            value_column="score", group_column="group", test="t"
        ),
    )
    assert out.findings.test == "t"  # type: ignore[attr-defined]


def test_pairwise_compare_correction_changes_p_corrected() -> None:
    bonf = run(
        _df(),
        PairwiseCompareParams(
            value_column="score",
            group_column="group",
            correction="bonferroni",
        ),
    )
    none = run(
        _df(),
        PairwiseCompareParams(
            value_column="score",
            group_column="group",
            correction="none",
        ),
    )
    bonf_pair = next(p for p in bonf.findings.pairs if (p.a, p.b) == ("A", "B"))  # type: ignore[attr-defined]
    none_pair = next(p for p in none.findings.pairs if (p.a, p.b) == ("A", "B"))  # type: ignore[attr-defined]
    # Bonferroni multiplies by n_tests=3, so corrected >= raw.
    assert bonf_pair.p_corrected >= none_pair.p_corrected
    assert pytest.approx(none_pair.p_corrected, rel=1e-9) == none_pair.p_value


def test_pairwise_compare_holm_monotone_and_dominated_by_bonferroni() -> None:
    """Holm should never be more conservative than Bonferroni after sorting."""
    p_values = [0.01, 0.04, 0.06, 0.20]
    bonf = _adjust(p_values, "bonferroni")
    holm = _adjust(p_values, "holm")
    # Each holm-corrected p is <= bonferroni-corrected p (Holm is uniformly less conservative).
    assert all(h <= b + 1e-12 for h, b in zip(holm, bonf, strict=True))
    # Holm is monotone after sorting by raw p.
    from itertools import pairwise

    sorted_holm = [holm[i] for i in sorted(range(len(p_values)), key=lambda i: p_values[i])]
    for prev, curr in pairwise(sorted_holm):
        assert prev <= curr + 1e-12


def test_pairwise_compare_handles_single_group() -> None:
    df = pd.DataFrame({"score": [1.0, 2.0, 3.0], "group": ["A", "A", "A"]})
    out = run(df, PairwiseCompareParams(value_column="score", group_column="group"))
    assert out.findings.n_pairs == 0  # type: ignore[attr-defined]


def test_pairwise_compare_handles_tiny_group() -> None:
    df = pd.DataFrame(
        {
            "score": [1.0, 1.0, 5.0, 5.0, 5.0, 9.0],
            "group": ["A", "A", "B", "B", "B", "C"],
        }
    )
    out = run(df, PairwiseCompareParams(value_column="score", group_column="group"))
    pairs = {(p.a, p.b): p for p in out.findings.pairs}  # type: ignore[attr-defined]
    # C has only 1 sample; pairs involving C return p=1.0 (not significant).
    assert pairs[("A", "C")].p_value == 1.0
    assert pairs[("B", "C")].p_value == 1.0
    assert pairs[("A", "C")].significant is False


def test_pairwise_compare_unknown_columns_raise() -> None:
    df = _df()
    with pytest.raises(ValueError, match="missing"):
        run(df, PairwiseCompareParams(value_column="nope", group_column="group"))
    with pytest.raises(ValueError, match="missing"):
        run(df, PairwiseCompareParams(value_column="score", group_column="absent"))


def test_pairwise_compare_value_must_be_numeric() -> None:
    df = pd.DataFrame({"score": ["a", "b", "c"], "group": ["A", "B", "C"]})
    with pytest.raises(ValueError, match="numeric"):
        run(df, PairwiseCompareParams(value_column="score", group_column="group"))


def test_pairwise_compare_is_deterministic() -> None:
    df = _df()
    p = PairwiseCompareParams(value_column="score", group_column="group")
    a = run(df, p)
    b = run(df, p)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
