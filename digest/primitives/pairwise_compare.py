"""`pairwise_compare` primitive - all-pairs post-hoc comparison.

The omnibus ``compare_groups`` primitive answers "do groups differ?" but
not "which pairs differ?". This primitive runs every pair through either
Mann-Whitney U or Welch's t-test, then applies a multiple-comparisons
correction. Mirrors the legacy data-digest-pipeline post-hoc step that
followed Kruskal-Wallis on per-question satisfaction.

Deterministic: scipy returns identical statistics for the same inputs;
group order is sorted alphabetically; pairs are emitted in upper-triangle
order so output is byte-identical across runs (AC-1).
"""

from __future__ import annotations

from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register

Test = Literal["mann_whitney", "t"]
Correction = Literal["bonferroni", "holm", "none"]


class PairwiseCompareParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value_column: str
    group_column: str
    test: Test = "mann_whitney"
    correction: Correction = "bonferroni"
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class PairResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    a: str
    b: str
    n_a: int
    n_b: int
    mean_a: float | None
    mean_b: float | None
    statistic: float
    p_value: float
    p_corrected: float
    significant: bool


class PairwiseCompareFindings(Findings):
    value_column: str
    group_column: str
    test: Test
    correction: Correction
    alpha: float
    n_groups: int
    n_pairs: int
    n_significant: int
    pairs: list[PairResult]


def _validate(df: pd.DataFrame, value_col: str, group_col: str) -> None:
    missing = [c for c in (value_col, group_col) if c not in df.columns]
    if missing:
        raise ValueError(f"pairwise_compare: columns missing from dataframe: {missing}")
    if not pd.api.types.is_numeric_dtype(df[value_col]):
        raise ValueError(
            f"pairwise_compare: value_column {value_col!r} must be numeric"
        )


def _run_pair(a: np.ndarray, b: np.ndarray, test: Test) -> tuple[float, float]:
    if a.size < 2 or b.size < 2:
        return 0.0, 1.0
    try:
        if test == "mann_whitney":
            res = stats.mannwhitneyu(a, b, alternative="two-sided")
        else:
            res = stats.ttest_ind(a, b, equal_var=False)
    except ValueError:
        return 0.0, 1.0
    statistic = float(res.statistic) if np.isfinite(res.statistic) else 0.0
    p_value = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
    return statistic, p_value


def _adjust(p_values: list[float], correction: Correction) -> list[float]:
    n = len(p_values)
    if n == 0 or correction == "none":
        return [min(1.0, max(0.0, p)) for p in p_values]
    if correction == "bonferroni":
        return [min(1.0, p * n) for p in p_values]
    # holm: sort ascending, multiply rank-from-end factor, enforce monotonicity.
    order = sorted(range(n), key=lambda i: p_values[i])
    adjusted = [0.0] * n
    running_max = 0.0
    for rank, idx in enumerate(order, start=1):
        scaled = p_values[idx] * (n - rank + 1)
        running_max = max(running_max, scaled)
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def run(
    df: pd.DataFrame,
    params: PairwiseCompareParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed
    _validate(df, params.value_column, params.group_column)

    group_col = df[params.group_column].astype(str)
    value_col = df[params.value_column].astype(float)
    groups = sorted(group_col.dropna().unique())

    raw_pairs: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for a, b in combinations(groups, 2):
        a_arr = value_col[group_col == a].dropna().to_numpy()
        b_arr = value_col[group_col == b].dropna().to_numpy()
        raw_pairs.append((a, b, a_arr, b_arr))

    statistics: list[float] = []
    p_values: list[float] = []
    for _, _, a_arr, b_arr in raw_pairs:
        stat, p = _run_pair(a_arr, b_arr, params.test)
        statistics.append(stat)
        p_values.append(p)

    p_corrected = _adjust(p_values, params.correction)

    pair_results: list[PairResult] = []
    for (a, b, a_arr, b_arr), stat, p, pc in zip(
        raw_pairs, statistics, p_values, p_corrected, strict=True
    ):
        pair_results.append(
            PairResult(
                a=a,
                b=b,
                n_a=int(a_arr.size),
                n_b=int(b_arr.size),
                mean_a=round(float(a_arr.mean()), 6) if a_arr.size else None,
                mean_b=round(float(b_arr.mean()), 6) if b_arr.size else None,
                statistic=round(stat, 6),
                p_value=round(p, 6),
                p_corrected=round(pc, 6),
                significant=pc < params.alpha,
            )
        )

    n_significant = sum(1 for p in pair_results if p.significant)
    findings = PairwiseCompareFindings(
        primitive="pairwise_compare",
        value_column=params.value_column,
        group_column=params.group_column,
        test=params.test,
        correction=params.correction,
        alpha=params.alpha,
        n_groups=len(groups),
        n_pairs=len(pair_results),
        n_significant=n_significant,
        pairs=pair_results,
    )
    return PrimitiveOutput(findings=findings)


primitive = Primitive(
    name="pairwise_compare",
    params_model=PairwiseCompareParams,
    findings_model=PairwiseCompareFindings,
    run=run,
)
register(primitive)
