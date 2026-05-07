"""`group_ranking` primitive - top/bottom-N rollup with strengths/weaknesses.

The legacy data-digest-pipeline's "Aggregate Final Summary" chapter ranked
training programs by overall satisfaction and called out per-group strengths
and weaknesses (a feature where the group's mean exceeds or undercuts the
overall mean by ~0.5 standard deviations). v2 reproduces that as a
deterministic primitive that consumes the same shape of data without an
LLM.

Deterministic: ranking is a stable sort on (mean desc, name asc); strength
and weakness flags use the global pooled standard deviation, which is a
fixed reduction on the input frame.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register

_STRENGTH_THRESHOLD_SIGMA = 0.5


class GroupRankingParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value_column: str
    group_column: str
    top_n: int = Field(default=3, ge=1)
    bottom_n: int = Field(default=3, ge=1)
    feature_columns: list[str] | None = None
    strength_threshold_sigma: float = Field(default=_STRENGTH_THRESHOLD_SIGMA, gt=0.0)


class RankedGroup(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: int
    name: str
    n: int
    mean: float | None
    std: float | None
    delta_vs_overall: float | None


class GroupNotes(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    n: int
    strengths: list[str]
    weaknesses: list[str]


class GroupRankingFindings(Findings):
    value_column: str
    group_column: str
    overall_mean: float | None
    overall_std: float | None
    n_groups: int
    ranking: list[RankedGroup]
    top_groups: list[str]
    bottom_groups: list[str]
    feature_columns: list[str]
    notes: list[GroupNotes]


def _validate(
    df: pd.DataFrame, value_col: str, group_col: str, features: list[str] | None
) -> list[str]:
    needed = [value_col, group_col] + (list(features) if features else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"group_ranking: columns missing from dataframe: {missing}")
    if not pd.api.types.is_numeric_dtype(df[value_col]):
        raise ValueError(
            f"group_ranking: value_column {value_col!r} must be numeric"
        )
    if features is None:
        return []
    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(
            f"group_ranking: feature_columns must be numeric: {non_numeric}"
        )
    return sorted(features)


def _safe_mean(s: pd.Series) -> float | None:
    return float(s.mean()) if s.count() > 0 else None


def _safe_std(s: pd.Series) -> float | None:
    return float(s.std(ddof=1)) if s.count() > 1 else None


def run(
    df: pd.DataFrame,
    params: GroupRankingParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed
    features = _validate(
        df, params.value_column, params.group_column, params.feature_columns
    )

    overall_mean = _safe_mean(df[params.value_column])
    overall_std = _safe_std(df[params.value_column])

    group_col = df[params.group_column].astype(str)
    group_names = sorted(group_col.dropna().unique())

    raw: list[tuple[str, int, float | None, float | None]] = []
    for name in group_names:
        sub = df[group_col == name]
        s = sub[params.value_column]
        raw.append((name, len(sub), _safe_mean(s), _safe_std(s)))

    # Sort by mean desc, treating None as -inf so missing-mean groups go last.
    def _sort_key(row: tuple[str, int, float | None, float | None]) -> tuple[float, str]:
        _, _, m, _ = row
        return (-(m if m is not None else float("-inf")), row[0])

    raw.sort(key=_sort_key)
    ranking = [
        RankedGroup(
            rank=idx + 1,
            name=name,
            n=n,
            mean=round(m, 6) if m is not None else None,
            std=round(sd, 6) if sd is not None else None,
            delta_vs_overall=(
                round(m - overall_mean, 6)
                if (m is not None and overall_mean is not None)
                else None
            ),
        )
        for idx, (name, n, m, sd) in enumerate(raw)
    ]

    top_groups = [r.name for r in ranking[: params.top_n]]
    bottom_groups = [r.name for r in ranking[-params.bottom_n :][::-1]]

    notes: list[GroupNotes] = []
    if features:
        feature_overall: dict[str, tuple[float | None, float | None]] = {}
        for col in features:
            feature_overall[col] = (_safe_mean(df[col]), _safe_std(df[col]))

        for name in group_names:
            sub = df[group_col == name]
            strengths: list[str] = []
            weaknesses: list[str] = []
            for col in features:
                col_mean = _safe_mean(sub[col])
                global_mean, global_std = feature_overall[col]
                if (
                    col_mean is None
                    or global_mean is None
                    or global_std is None
                    or global_std == 0
                ):
                    continue
                feat_threshold = params.strength_threshold_sigma * global_std
                if col_mean - global_mean >= feat_threshold:
                    strengths.append(col)
                elif global_mean - col_mean >= feat_threshold:
                    weaknesses.append(col)
            notes.append(
                GroupNotes(
                    name=name,
                    n=int((group_col == name).sum()),
                    strengths=sorted(strengths),
                    weaknesses=sorted(weaknesses),
                )
            )

    findings = GroupRankingFindings(
        primitive="group_ranking",
        value_column=params.value_column,
        group_column=params.group_column,
        overall_mean=round(overall_mean, 6) if overall_mean is not None else None,
        overall_std=round(overall_std, 6) if overall_std is not None else None,
        n_groups=len(ranking),
        ranking=ranking,
        top_groups=top_groups,
        bottom_groups=bottom_groups,
        feature_columns=features,
        notes=notes,
    )
    return PrimitiveOutput(findings=findings)


primitive = Primitive(
    name="group_ranking",
    params_model=GroupRankingParams,
    findings_model=GroupRankingFindings,
    run=run,
)
register(primitive)
