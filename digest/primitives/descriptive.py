"""`descriptive_stats` primitive — per-column summary statistics + histograms."""

from __future__ import annotations

import math

import pandas as pd
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register
from digest.render.charts import render_chart


class DescriptiveParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    columns: list[str] | None = None
    quantiles: list[float] = Field(default_factory=lambda: [0.25, 0.5, 0.75])
    top_k_categorical: int = 5


class NumericSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dtype: str
    count: int
    n_missing: int
    n_unique: int
    mean: float | None
    std: float | None
    min: float | None
    max: float | None
    quantiles: dict[str, float]


class TopValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: str
    count: int


class CategoricalSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dtype: str
    count: int
    n_missing: int
    n_unique: int
    top_values: list[TopValue]


class DescriptiveFindings(Findings):
    numeric: dict[str, NumericSummary]
    categorical: dict[str, CategoricalSummary]


def _safe_float(x: float) -> float | None:
    if pd.isna(x):
        return None
    return float(x)


def _summarize_numeric(s: pd.Series, quantiles: list[float]) -> NumericSummary:
    s_nonnull = s.dropna()
    qmap: dict[str, float] = {}
    if len(s_nonnull) > 0:
        for q in quantiles:
            qmap[str(q)] = float(s_nonnull.quantile(q))
    else:
        for q in quantiles:
            qmap[str(q)] = math.nan
    qmap_clean = {k: v for k, v in qmap.items() if not math.isnan(v)}

    return NumericSummary(
        dtype=str(s.dtype),
        count=int(s.count()),
        n_missing=int(s.isna().sum()),
        n_unique=int(s.nunique(dropna=True)),
        mean=_safe_float(s.mean()) if len(s_nonnull) else None,
        std=_safe_float(s.std()) if len(s_nonnull) > 1 else None,
        min=_safe_float(s.min()) if len(s_nonnull) else None,
        max=_safe_float(s.max()) if len(s_nonnull) else None,
        quantiles=qmap_clean,
    )


def _summarize_categorical(s: pd.Series, top_k: int) -> CategoricalSummary:
    counts = s.dropna().astype(str).value_counts()
    pairs = sorted(counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))[:top_k]
    return CategoricalSummary(
        dtype=str(s.dtype),
        count=int(s.count()),
        n_missing=int(s.isna().sum()),
        n_unique=int(s.nunique(dropna=True)),
        top_values=[TopValue(value=str(v), count=int(c)) for v, c in pairs],
    )


def _render_histograms(df: pd.DataFrame, columns: list[str]) -> bytes | None:
    if not columns:
        return None

    n = len(columns)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    def draw(fig: Figure) -> None:
        fig.set_size_inches(cols * 3.5, rows * 2.8)
        for i, col in enumerate(columns, start=1):
            ax = fig.add_subplot(rows, cols, i)
            ax.hist(df[col].dropna().to_numpy(), bins=20)
            ax.set_title(col)
        fig.tight_layout()

    return render_chart(draw, figsize=(cols * 3.5, rows * 2.8))


def run(
    df: pd.DataFrame,
    params: DescriptiveParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed  # descriptive stats are deterministic without randomness

    requested = params.columns if params.columns is not None else list(df.columns)
    missing = [c for c in requested if c not in df.columns]
    if missing:
        raise ValueError(f"descriptive_stats: columns missing from dataframe: {missing}")

    numeric_cols = sorted(
        c for c in requested if pd.api.types.is_numeric_dtype(df[c])
    )
    categorical_cols = sorted(c for c in requested if c not in numeric_cols)

    numeric = {c: _summarize_numeric(df[c], params.quantiles) for c in numeric_cols}
    categorical = {
        c: _summarize_categorical(df[c], params.top_k_categorical) for c in categorical_cols
    }

    findings = DescriptiveFindings(
        primitive="descriptive_stats",
        numeric=numeric,
        categorical=categorical,
    )

    chart = _render_histograms(df, numeric_cols)
    return PrimitiveOutput(findings=findings, chart_png=chart)


primitive = Primitive(
    name="descriptive_stats",
    params_model=DescriptiveParams,
    findings_model=DescriptiveFindings,
    run=run,
)
register(primitive)
