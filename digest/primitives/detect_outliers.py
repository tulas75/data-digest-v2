"""`detect_outliers` primitive — IQR / Z-score / IsolationForest.

The output dataframe gains a boolean `is_outlier` column aligned to the
input rows where the target column was non-null. Rows with NaN in the
target are excluded from outlier scoring (and from the output dataframe).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import IsolationForest

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register

OutlierMethod = Literal["iqr", "zscore", "isolation_forest"]


class DetectOutliersParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    column: str
    method: OutlierMethod = "iqr"
    iqr_multiplier: float = Field(default=1.5, gt=0.0)
    zscore_threshold: float = Field(default=3.0, gt=0.0)
    contamination: float = Field(default=0.1, gt=0.0, lt=0.5)
    random_state: int = 42


class OutlierPoint(BaseModel):
    """A single subsampled value with its outlier classification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float
    is_outlier: bool


class DetectOutliersFindings(Findings):
    column: str
    method: OutlierMethod
    n_total: int
    n_outliers: int
    outlier_pct: float
    lower_bound: float | None
    upper_bound: float | None
    inlier_mean: float | None
    outlier_mean: float | None
    points: list[OutlierPoint]


_POINTS_CAP = 200


def _validate(df: pd.DataFrame, column: str) -> None:
    if column not in df.columns:
        raise ValueError(f"detect_outliers: column missing from dataframe: {column!r}")
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"detect_outliers: column must be numeric: {column!r}")


def _iqr_mask(values: np.ndarray, k: float) -> tuple[np.ndarray, float, float]:
    q1, q3 = np.quantile(values, [0.25, 0.75])
    iqr = q3 - q1
    lo = q1 - k * iqr
    hi = q3 + k * iqr
    return ((values < lo) | (values > hi)), float(lo), float(hi)


def _zscore_mask(values: np.ndarray, z: float) -> tuple[np.ndarray, float, float]:
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    if std == 0.0:
        return np.zeros_like(values, dtype=bool), mean, mean
    lo = mean - z * std
    hi = mean + z * std
    return ((values < lo) | (values > hi)), lo, hi


def _isolation_forest_mask(
    values: np.ndarray, contamination: float, random_state: int
) -> np.ndarray:
    model = IsolationForest(contamination=contamination, random_state=random_state)
    pred = model.fit_predict(values.reshape(-1, 1))
    mask: np.ndarray = pred == -1
    return mask


def _subsample_points(
    values: np.ndarray, mask: np.ndarray, cap: int = _POINTS_CAP
) -> list[OutlierPoint]:
    """Subsample so the cap is shared between inliers and outliers proportionally."""
    if values.size == 0:
        return []
    inlier_idx = np.where(~mask)[0]
    outlier_idx = np.where(mask)[0]
    n_total = values.size
    in_cap = max(0, int(cap * inlier_idx.size / n_total))
    out_cap = max(0, cap - in_cap)
    in_step = max(1, inlier_idx.size // in_cap) if in_cap else max(1, inlier_idx.size)
    out_step = max(1, outlier_idx.size // out_cap) if out_cap else max(1, outlier_idx.size or 1)
    chosen: list[int] = []
    if in_cap and inlier_idx.size:
        chosen.extend(int(i) for i in inlier_idx[::in_step][:in_cap])
    if out_cap and outlier_idx.size:
        chosen.extend(int(i) for i in outlier_idx[::out_step][:out_cap])
    chosen.sort()
    return [
        OutlierPoint(value=float(values[i]), is_outlier=bool(mask[i]))
        for i in chosen
    ]


def run(
    df: pd.DataFrame,
    params: DetectOutliersParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    _validate(df, params.column)

    keep_idx = df[params.column].dropna().index
    sub = df.loc[keep_idx].copy()
    values = sub[params.column].to_numpy(dtype=float)

    rs = seed if seed is not None else params.random_state
    lower: float | None
    upper: float | None

    if params.method == "iqr":
        mask, lower, upper = _iqr_mask(values, params.iqr_multiplier)
    elif params.method == "zscore":
        mask, lower, upper = _zscore_mask(values, params.zscore_threshold)
    elif params.method == "isolation_forest":
        mask = _isolation_forest_mask(values, params.contamination, rs)
        lower = upper = None
    else:  # pragma: no cover - exhausted by Literal
        raise AssertionError(f"unreachable method: {params.method}")

    sub["is_outlier"] = mask

    inlier_mean = float(values[~mask].mean()) if (~mask).any() else None
    outlier_mean = float(values[mask].mean()) if mask.any() else None
    n_total = len(values)
    n_outliers = int(mask.sum())

    findings = DetectOutliersFindings(
        primitive="detect_outliers",
        column=params.column,
        method=params.method,
        n_total=n_total,
        n_outliers=n_outliers,
        outlier_pct=(n_outliers / n_total) if n_total else 0.0,
        lower_bound=lower,
        upper_bound=upper,
        inlier_mean=inlier_mean,
        outlier_mean=outlier_mean,
        points=_subsample_points(values, mask),
    )
    return PrimitiveOutput(findings=findings, dataframe=sub)


primitive = Primitive(
    name="detect_outliers",
    params_model=DetectOutliersParams,
    findings_model=DetectOutliersFindings,
    run=run,
)
register(primitive)
