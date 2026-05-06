"""`profile_groups` primitive — describe each group on its numeric features.

Reports per-feature mean / std / median for each group along with Cohen's d
relative to the overall mean (using the overall pooled std), so callers can
quickly identify which groups stand out on which features.
"""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register
from digest.render.charts import render_chart


class ProfileGroupsParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group_column: str
    feature_columns: list[str] | None = None


class FeatureProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mean: float | None
    std: float | None
    median: float | None
    effect_size_vs_overall: float


class GroupProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    n: int
    features: dict[str, FeatureProfile]


class ProfileGroupsFindings(Findings):
    group_column: str
    feature_columns: list[str]
    groups: list[GroupProfile]


def _validate(
    df: pd.DataFrame, group_col: str, features: list[str] | None
) -> list[str]:
    if group_col not in df.columns:
        raise ValueError(f"profile_groups: group_column missing from dataframe: {group_col!r}")
    if features is None:
        candidates = [
            c for c in df.columns if c != group_col and pd.api.types.is_numeric_dtype(df[c])
        ]
        return sorted(candidates)
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"profile_groups: feature_columns missing from dataframe: {missing}")
    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"profile_groups: feature_columns must be numeric: {non_numeric}")
    return sorted(features)


def _safe_mean(s: pd.Series) -> float | None:
    return float(s.mean()) if s.count() > 0 else None


def _safe_std(s: pd.Series) -> float | None:
    return float(s.std(ddof=1)) if s.count() > 1 else None


def _safe_median(s: pd.Series) -> float | None:
    return float(s.median()) if s.count() > 0 else None


def _cohens_d(group: pd.Series, overall_mean: float, overall_std: float) -> float:
    if overall_std == 0.0 or pd.isna(overall_std):
        return 0.0
    g_mean = group.mean()
    if pd.isna(g_mean):
        return 0.0
    return float((g_mean - overall_mean) / overall_std)


def _render_group_size_bar(groups: list[GroupProfile]) -> bytes:
    names = [g.name for g in groups]
    sizes = [g.n for g in groups]

    def draw(fig: Figure) -> None:
        ax = fig.add_subplot()
        ax.bar(names, sizes)
        ax.set_ylabel("count")
        fig.tight_layout()

    return render_chart(draw)


def run(
    df: pd.DataFrame,
    params: ProfileGroupsParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed

    features = _validate(df, params.group_column, params.feature_columns)

    overall: dict[str, tuple[float, float]] = {}
    for f in features:
        s = df[f]
        overall[f] = (
            float(s.mean()) if s.count() > 0 else 0.0,
            float(s.std(ddof=1)) if s.count() > 1 else 0.0,
        )

    group_names = sorted(df[params.group_column].astype(str).unique())
    groups: list[GroupProfile] = []
    for name in group_names:
        sub = df[df[params.group_column].astype(str) == name]
        feats: dict[str, FeatureProfile] = {}
        for f in features:
            col = sub[f]
            ovr_mean, ovr_std = overall[f]
            feats[f] = FeatureProfile(
                mean=_safe_mean(col),
                std=_safe_std(col),
                median=_safe_median(col),
                effect_size_vs_overall=_cohens_d(col, ovr_mean, ovr_std),
            )
        groups.append(GroupProfile(name=name, n=len(sub), features=feats))

    findings = ProfileGroupsFindings(
        primitive="profile_groups",
        group_column=params.group_column,
        feature_columns=features,
        groups=groups,
    )
    chart = _render_group_size_bar(groups)
    return PrimitiveOutput(findings=findings, chart_png=chart)


primitive = Primitive(
    name="profile_groups",
    params_model=ProfileGroupsParams,
    findings_model=ProfileGroupsFindings,
    run=run,
)
register(primitive)
