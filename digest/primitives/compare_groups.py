"""`compare_groups` primitive — group-level statistical comparison.

`auto` resolves to a Welch t-test for 2 groups and one-way ANOVA for 3+
groups. Override with `test=kruskal` or `test=mannwhitney` for non-parametric
alternatives.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register
from digest.render.charts import render_chart

TestKind = Literal["auto", "t", "anova", "kruskal", "mannwhitney"]
ResolvedTest = Literal["t", "anova", "kruskal", "mannwhitney"]


class CompareGroupsParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value_column: str
    group_column: str
    test: TestKind = "auto"
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class GroupSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    n: int
    mean: float
    std: float
    median: float


class CompareGroupsFindings(Findings):
    value_column: str
    group_column: str
    test_used: ResolvedTest
    statistic: float
    p_value: float
    significant: bool
    alpha: float
    groups: list[GroupSummary]


def _validate_columns(df: pd.DataFrame, *cols: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"compare_groups: columns missing from dataframe: {missing}")


def _resolve_test(requested: TestKind, n_groups: int) -> ResolvedTest:
    if requested == "auto":
        return "t" if n_groups == 2 else "anova"
    if requested == "t" and n_groups != 2:
        raise ValueError(f"compare_groups: t-test requires exactly 2 groups, got {n_groups}")
    if requested == "mannwhitney" and n_groups != 2:
        raise ValueError(
            f"compare_groups: mannwhitney requires exactly 2 groups, got {n_groups}"
        )
    return requested


def _run_test(
    test: ResolvedTest, samples: list[pd.Series]
) -> tuple[float, float]:
    if test == "t":
        result = stats.ttest_ind(samples[0], samples[1], equal_var=False)
        return float(result.statistic), float(result.pvalue)
    if test == "anova":
        result = stats.f_oneway(*samples)
        return float(result.statistic), float(result.pvalue)
    if test == "kruskal":
        result = stats.kruskal(*samples)
        return float(result.statistic), float(result.pvalue)
    if test == "mannwhitney":
        result = stats.mannwhitneyu(samples[0], samples[1], alternative="two-sided")
        return float(result.statistic), float(result.pvalue)
    raise AssertionError(f"unreachable test branch: {test}")


def _summarize(name: str, values: pd.Series) -> GroupSummary:
    return GroupSummary(
        name=name,
        n=int(values.count()),
        mean=float(values.mean()),
        std=float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        median=float(values.median()),
    )


def _render_boxplot(
    samples_by_name: dict[str, pd.Series],
    value_column: str,
) -> bytes:
    names = list(samples_by_name)

    def draw(fig: Figure) -> None:
        ax = fig.add_subplot()
        ax.boxplot([samples_by_name[n].to_numpy() for n in names], tick_labels=names)
        ax.set_ylabel(value_column)
        fig.tight_layout()

    return render_chart(draw)


def run(
    df: pd.DataFrame,
    params: CompareGroupsParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed

    _validate_columns(df, params.value_column, params.group_column)

    sub = df[[params.value_column, params.group_column]].dropna()
    group_names = sorted(sub[params.group_column].astype(str).unique())
    if len(group_names) < 2:
        raise ValueError(
            f"compare_groups: need at least 2 groups, got {len(group_names)} ({group_names})"
        )

    samples_by_name: dict[str, pd.Series] = {
        name: sub.loc[sub[params.group_column].astype(str) == name, params.value_column]
        for name in group_names
    }

    test_used = _resolve_test(params.test, len(group_names))
    statistic, p_value = _run_test(test_used, list(samples_by_name.values()))

    groups = [_summarize(name, samples_by_name[name]) for name in group_names]

    findings = CompareGroupsFindings(
        primitive="compare_groups",
        value_column=params.value_column,
        group_column=params.group_column,
        test_used=test_used,
        statistic=statistic,
        p_value=p_value,
        significant=p_value < params.alpha,
        alpha=params.alpha,
        groups=groups,
    )
    chart = _render_boxplot(samples_by_name, params.value_column)
    return PrimitiveOutput(findings=findings, chart_png=chart)


primitive = Primitive(
    name="compare_groups",
    params_model=CompareGroupsParams,
    findings_model=CompareGroupsFindings,
    run=run,
)
register(primitive)
