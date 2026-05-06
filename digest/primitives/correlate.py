"""`correlate` primitive — pairwise correlations + heatmap."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register
from digest.render.charts import render_chart

CorrelationMethod = Literal["pearson", "spearman", "kendall"]


class CorrelateParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: CorrelationMethod = "pearson"
    columns: list[str] | None = None
    min_abs: float = Field(default=0.0, ge=0.0, le=1.0)


class CorrelationPair(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    col_a: str
    col_b: str
    r: float
    n: int


class CorrelateFindings(Findings):
    method: CorrelationMethod
    pairs: list[CorrelationPair]


def _select_numeric_columns(df: pd.DataFrame, requested: list[str] | None) -> list[str]:
    if requested is None:
        cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    else:
        missing = [c for c in requested if c not in df.columns]
        if missing:
            raise ValueError(f"correlate: columns missing from dataframe: {missing}")
        cols = [c for c in requested if pd.api.types.is_numeric_dtype(df[c])]
    return sorted(cols)


def _render_heatmap(corr: pd.DataFrame) -> bytes:
    def draw(fig: Figure) -> None:
        ax = fig.add_subplot()
        im = ax.imshow(corr.to_numpy(), vmin=-1.0, vmax=1.0, cmap="coolwarm")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticklabels(corr.columns)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()

    return render_chart(draw)


def run(
    df: pd.DataFrame,
    params: CorrelateParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed

    cols = _select_numeric_columns(df, params.columns)
    if len(cols) < 2:
        raise ValueError(
            f"correlate: need at least two numeric columns; got {len(cols)} ({cols})"
        )

    sub = df[cols]
    corr = sub.corr(method=params.method)
    n_total = int(sub.dropna().shape[0])

    pairs: list[CorrelationPair] = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            r_raw = corr.at[a, b]
            if pd.isna(r_raw):
                continue
            r = float(r_raw)  # type: ignore[arg-type]
            if abs(r) < params.min_abs:
                continue
            pairs.append(CorrelationPair(col_a=a, col_b=b, r=r, n=n_total))

    pairs.sort(key=lambda p: (-abs(p.r), p.col_a, p.col_b))

    findings = CorrelateFindings(
        primitive="correlate",
        method=params.method,
        pairs=pairs,
    )
    chart = _render_heatmap(corr)
    return PrimitiveOutput(findings=findings, chart_png=chart)


primitive = Primitive(
    name="correlate",
    params_model=CorrelateParams,
    findings_model=CorrelateFindings,
    run=run,
)
register(primitive)
