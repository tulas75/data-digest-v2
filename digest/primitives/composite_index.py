"""`composite_index` primitive - weighted composite + NPS-style metric.

Closes the legacy data-digest-pipeline gap where survey reports computed an
``overall_satisfaction_index`` (weighted mean of q4..q14) and an NPS proxy
from the q16 promoter/passive/detractor mapping. v2 generalises both:
the user supplies any ``value_columns`` (with optional weights) and an
optional NPS column with a free-text-to-class mapping.

Deterministic: all reductions are pandas mean / value-counts on a fixed
input order. No randomness.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register

NPS_CLASSES = ("promoter", "passive", "detractor")


class CompositeIndexParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value_columns: list[str] = Field(min_length=1)
    weights: dict[str, float] | None = None
    nps_column: str | None = None
    nps_mapping: dict[str, str] | None = None


class ColumnContribution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    column: str
    mean: float | None
    weight: float
    contribution: float


class NPSBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    column: str
    n: int
    promoter: int
    passive: int
    detractor: int
    promoter_pct: float
    passive_pct: float
    detractor_pct: float
    score: float


class CompositeIndexFindings(Findings):
    value_columns: list[str]
    weights: dict[str, float]
    weighted_mean: float | None
    contributions: list[ColumnContribution]
    nps: NPSBreakdown | None


def _validate(
    df: pd.DataFrame,
    value_cols: list[str],
    weights: dict[str, float] | None,
    nps_column: str | None,
    nps_mapping: dict[str, str] | None,
) -> dict[str, float]:
    needed = list(value_cols) + ([nps_column] if nps_column else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"composite_index: columns missing from dataframe: {missing}")
    non_numeric = [c for c in value_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"composite_index: value_columns must be numeric: {non_numeric}")

    if weights is None:
        per = 1.0 / len(value_cols)
        resolved = {c: per for c in value_cols}
    else:
        unknown = [c for c in weights if c not in value_cols]
        if unknown:
            raise ValueError(
                f"composite_index: weights reference unknown columns: {unknown}"
            )
        resolved = {c: float(weights.get(c, 0.0)) for c in value_cols}
        total = sum(resolved.values())
        if total <= 0:
            raise ValueError("composite_index: weights must sum to a positive value")
        resolved = {c: v / total for c, v in resolved.items()}

    if (nps_column is None) != (nps_mapping is None):
        raise ValueError(
            "composite_index: nps_column and nps_mapping must be set together"
        )
    if nps_mapping is not None:
        bad = sorted({v for v in nps_mapping.values() if v not in NPS_CLASSES})
        if bad:
            raise ValueError(
                f"composite_index: nps_mapping values must be in {NPS_CLASSES}: {bad}"
            )
    return resolved


def _nps_breakdown(
    series: pd.Series, mapping: dict[str, str], column: str
) -> NPSBreakdown | None:
    classified = series.dropna().astype(str).str.strip().map(mapping)
    classified = classified.dropna()
    n = int(classified.size)
    if n == 0:
        return NPSBreakdown(
            column=column,
            n=0,
            promoter=0,
            passive=0,
            detractor=0,
            promoter_pct=0.0,
            passive_pct=0.0,
            detractor_pct=0.0,
            score=0.0,
        )
    counts = {cls: int((classified == cls).sum()) for cls in NPS_CLASSES}
    promoter_pct = 100.0 * counts["promoter"] / n
    detractor_pct = 100.0 * counts["detractor"] / n
    passive_pct = 100.0 * counts["passive"] / n
    return NPSBreakdown(
        column=column,
        n=n,
        promoter=counts["promoter"],
        passive=counts["passive"],
        detractor=counts["detractor"],
        promoter_pct=round(promoter_pct, 3),
        passive_pct=round(passive_pct, 3),
        detractor_pct=round(detractor_pct, 3),
        score=round(promoter_pct - detractor_pct, 3),
    )


def run(
    df: pd.DataFrame,
    params: CompositeIndexParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed
    weights = _validate(
        df,
        params.value_columns,
        params.weights,
        params.nps_column,
        params.nps_mapping,
    )

    contributions: list[ColumnContribution] = []
    weighted_sum = 0.0
    weight_total = 0.0
    for col in params.value_columns:
        s = df[col]
        col_mean: float | None = float(s.mean()) if s.count() > 0 else None
        w = weights[col]
        contribution = (col_mean or 0.0) * w
        contributions.append(
            ColumnContribution(
                column=col,
                mean=round(col_mean, 6) if col_mean is not None else None,
                weight=round(w, 6),
                contribution=round(contribution, 6),
            )
        )
        if col_mean is not None:
            weighted_sum += contribution
            weight_total += w

    weighted_mean: float | None = None
    if weight_total > 0:
        weighted_mean = round(weighted_sum / weight_total, 6)

    nps: NPSBreakdown | None = None
    if params.nps_column is not None and params.nps_mapping is not None:
        nps = _nps_breakdown(df[params.nps_column], params.nps_mapping, params.nps_column)

    findings = CompositeIndexFindings(
        primitive="composite_index",
        value_columns=list(params.value_columns),
        weights=weights,
        weighted_mean=weighted_mean,
        contributions=contributions,
        nps=nps,
    )
    return PrimitiveOutput(findings=findings)


primitive = Primitive(
    name="composite_index",
    params_model=CompositeIndexParams,
    findings_model=CompositeIndexFindings,
    run=run,
)
register(primitive)
