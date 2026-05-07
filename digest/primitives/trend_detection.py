"""`trend_detection` primitive — fit a linear trend over time.

Per group (or globally if `group_by` is None) fits an OLS line of
`value_column` vs. `time_column` (numeric ordinal of timestamp) using
`scipy.stats.linregress`, then classifies the trend as
``improving`` / ``declining`` / ``stable`` based on slope sign and the
p-value against ``alpha``.

The classification is intentionally direction-only — `improving` means
slope > 0, `declining` means slope < 0. Callers that consider a positive
slope undesirable (e.g. error rate) should reinterpret accordingly.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register

Trend = Literal["improving", "stable", "declining"]


class TrendDetectionParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value_column: str
    time_column: str
    group_by: str | None = None
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class TrendPoint(BaseModel):
    """One subsampled (timestamp, value) pair from the per-group scatter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: str
    value: float


class GroupTrend(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    n: int
    slope: float
    intercept: float
    r_value: float
    p_value: float
    stderr: float
    trend: Trend
    points: list[TrendPoint]


class TrendDetectionFindings(Findings):
    value_column: str
    time_column: str
    group_by: str | None
    alpha: float
    groups: list[GroupTrend]


_GLOBAL_GROUP_NAME = "__all__"
_POINTS_PER_GROUP_CAP = 100


def _validate(
    df: pd.DataFrame, value_col: str, time_col: str, group_by: str | None
) -> None:
    needed = [value_col, time_col] + ([group_by] if group_by else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"trend_detection: columns missing from dataframe: {missing}")


def _classify(slope: float, p_value: float, alpha: float) -> Trend:
    if not np.isfinite(p_value) or p_value >= alpha:
        return "stable"
    if slope > 0:
        return "improving"
    if slope < 0:
        return "declining"
    return "stable"


def _fit(sub: pd.DataFrame, value_col: str, time_col: str, alpha: float) -> tuple[
    float, float, float, float, float, Trend, np.ndarray, np.ndarray
]:
    x = pd.to_datetime(sub[time_col]).astype("int64").to_numpy().astype(float)
    y = sub[value_col].astype(float).to_numpy()
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 2 or np.unique(x).size < 2:
        # Degenerate: not enough points or no variation in time. Return zeros.
        return 0.0, float(y.mean()) if y.size else 0.0, 0.0, 1.0, 0.0, "stable", x, y
    res = stats.linregress(x, y)
    slope = float(res.slope)
    intercept = float(res.intercept)
    r_raw = float(res.rvalue)
    p_raw = float(res.pvalue)
    s_raw = float(res.stderr)
    r_value = r_raw if np.isfinite(r_raw) else 0.0
    p_value = p_raw if np.isfinite(p_raw) else 1.0
    stderr = s_raw if np.isfinite(s_raw) else 0.0
    return slope, intercept, r_value, p_value, stderr, _classify(slope, p_value, alpha), x, y


def _subsample_points(
    x: np.ndarray, y: np.ndarray, cap: int = _POINTS_PER_GROUP_CAP
) -> list[TrendPoint]:
    if x.size == 0:
        return []
    # Stable sort by x so subsampling is deterministic.
    order = np.argsort(x, kind="stable")
    x_sorted = x[order]
    y_sorted = y[order]
    step = max(1, x_sorted.size // cap)
    out: list[TrendPoint] = []
    for i in range(0, x_sorted.size, step):
        ts = pd.Timestamp(int(x_sorted[i])).isoformat()
        out.append(TrendPoint(timestamp=ts, value=float(y_sorted[i])))
    return out


def run(
    df: pd.DataFrame,
    params: TrendDetectionParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed  # linregress is deterministic on input arrays
    _validate(df, params.value_column, params.time_column, params.group_by)

    if params.group_by is None:
        group_iter: list[tuple[str, pd.DataFrame]] = [(_GLOBAL_GROUP_NAME, df)]
    else:
        names = sorted(df[params.group_by].astype(str).dropna().unique())
        group_iter = [(n, df[df[params.group_by].astype(str) == n]) for n in names]

    groups: list[GroupTrend] = []
    for name, sub in group_iter:
        slope, intercept, r, p, se, trend, x, y = _fit(
            sub, params.value_column, params.time_column, params.alpha
        )
        groups.append(
            GroupTrend(
                name=name,
                n=int(x.size),
                slope=slope,
                intercept=intercept,
                r_value=r,
                p_value=p,
                stderr=se,
                trend=trend,
                points=_subsample_points(x, y),
            )
        )

    findings = TrendDetectionFindings(
        primitive="trend_detection",
        value_column=params.value_column,
        time_column=params.time_column,
        group_by=params.group_by,
        alpha=params.alpha,
        groups=groups,
    )
    return PrimitiveOutput(findings=findings)


primitive = Primitive(
    name="trend_detection",
    params_model=TrendDetectionParams,
    findings_model=TrendDetectionFindings,
    run=run,
)
register(primitive)
