"""`time_series_profile` primitive — characterize a single time series.

Reports the inferred frequency, the count of timestamps that are missing
under that frequency (i.e. expected slots with no observation), basic
descriptive statistics, an Augmented Dickey-Fuller stationarity test, and
the autocorrelation at a freq-derived lag as a coarse seasonality hint.

This primitive is read-only — it does not modify the dataframe and does
not extrapolate. It is intended as a quick triage step before deciding
whether `forecast_arima` (or another model) is appropriate.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from statsmodels.tsa.stattools import adfuller

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register


class TimeSeriesProfileParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value_column: str
    time_column: str
    freq: str | None = None


class SeriesPoint(BaseModel):
    """One point in the subsampled series carried in the findings.

    Subsampling is deterministic stride sampling so reruns produce identical
    output (AC-1). The ``rolling`` value is the same window used by the
    Chart.js line chart in the report.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: str
    value: float | None
    rolling: float | None


class TimeSeriesProfileFindings(Findings):
    value_column: str
    time_column: str
    freq: str | None
    n_observations: int
    n_missing_under_freq: int
    start: str | None
    end: str | None
    mean: float | None
    std: float | None
    min: float | None
    max: float | None
    adf_stat: float | None
    adf_pvalue: float | None
    is_stationary: bool
    seasonality_lag: int | None
    seasonality_autocorr: float | None
    series: list[SeriesPoint]


_SERIES_CAP = 200


# Coarse seasonality lag per pandas offset alias. None means we report no lag.
_SEASONAL_LAG_BY_FREQ: dict[str, int] = {
    "H": 24,
    "h": 24,
    "D": 7,
    "B": 5,
    "W": 4,
    "W-SUN": 4,
    "W-MON": 4,
    "M": 12,
    "MS": 12,
    "ME": 12,
    "Q": 4,
    "QS": 4,
    "QE": 4,
}


def _validate(df: pd.DataFrame, value_col: str, time_col: str) -> None:
    missing = [c for c in (value_col, time_col) if c not in df.columns]
    if missing:
        raise ValueError(
            f"time_series_profile: columns missing from dataframe: {missing}"
        )


def _build_series(
    df: pd.DataFrame, value_col: str, time_col: str, freq: str | None
) -> tuple[pd.Series, str | None]:
    sub = df[[time_col, value_col]].dropna(subset=[time_col]).copy()
    sub[time_col] = pd.to_datetime(sub[time_col])
    sub = sub.sort_values(time_col).set_index(time_col)
    s = sub[value_col].astype(float)
    s = s[~s.index.duplicated(keep="first")]
    inferred = freq
    if inferred is None and len(s) >= 3:
        try:
            inferred = pd.infer_freq(pd.DatetimeIndex(s.index))
        except ValueError:
            inferred = None
    return s, inferred


def _missing_under_freq(s: pd.Series, freq: str | None) -> int:
    if freq is None or s.empty:
        return 0
    full = pd.date_range(start=s.index.min(), end=s.index.max(), freq=freq)
    if len(full) == 0:
        return 0
    aligned = s.reindex(full)
    return int(aligned.isna().sum())


def _adf(values: np.ndarray) -> tuple[float | None, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size < 8 or np.unique(finite).size < 2:
        return None, None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, pvalue, *_ = adfuller(finite, autolag="AIC")
        return float(stat), float(pvalue)
    except (ValueError, np.linalg.LinAlgError):
        return None, None


def _seasonality_lag(freq: str | None) -> int | None:
    if freq is None:
        return None
    base = freq.split("-", 1)[0]
    return _SEASONAL_LAG_BY_FREQ.get(freq) or _SEASONAL_LAG_BY_FREQ.get(base)


def _autocorr(values: np.ndarray, lag: int) -> float | None:
    finite = values[np.isfinite(values)]
    if finite.size <= lag + 1:
        return None
    a = finite[:-lag]
    b = finite[lag:]
    if np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    matrix = np.corrcoef(a, b)
    val = float(matrix[0, 1])
    return val if np.isfinite(val) else None


def _build_series_points(s: pd.Series, cap: int = _SERIES_CAP) -> list[SeriesPoint]:
    """Subsample (value, rolling-mean) pairs deterministically to <= cap entries."""
    if s.size == 0:
        return []
    window = max(3, min(7, s.size // 4 or 1))
    rolling = s.rolling(window=window, min_periods=1).mean()
    step = max(1, s.size // cap)
    indices = range(0, s.size, step)
    out: list[SeriesPoint] = []
    for i in indices:
        ts = pd.Timestamp(s.index[i])
        v = s.iloc[i]
        r = rolling.iloc[i]
        out.append(
            SeriesPoint(
                timestamp=ts.isoformat(),
                value=None if pd.isna(v) else float(v),
                rolling=None if pd.isna(r) else float(r),
            )
        )
    return out


def run(
    df: pd.DataFrame,
    params: TimeSeriesProfileParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed  # all computations are deterministic on input
    _validate(df, params.value_column, params.time_column)

    series, freq = _build_series(df, params.value_column, params.time_column, params.freq)
    values = series.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]

    n_obs = int(series.size)
    n_missing = _missing_under_freq(series, freq)
    start = pd.Timestamp(series.index.min()).isoformat() if n_obs else None
    end = pd.Timestamp(series.index.max()).isoformat() if n_obs else None
    mean = float(finite.mean()) if finite.size else None
    std = float(finite.std(ddof=1)) if finite.size > 1 else None
    s_min = float(finite.min()) if finite.size else None
    s_max = float(finite.max()) if finite.size else None

    adf_stat, adf_p = _adf(values)
    is_stationary = bool(adf_p is not None and adf_p < 0.05)

    lag = _seasonality_lag(freq)
    autocorr = _autocorr(values, lag) if lag is not None else None

    findings = TimeSeriesProfileFindings(
        primitive="time_series_profile",
        value_column=params.value_column,
        time_column=params.time_column,
        freq=freq,
        n_observations=n_obs,
        n_missing_under_freq=n_missing,
        start=start,
        end=end,
        mean=mean,
        std=std,
        min=s_min,
        max=s_max,
        adf_stat=adf_stat,
        adf_pvalue=adf_p,
        is_stationary=is_stationary,
        seasonality_lag=lag,
        seasonality_autocorr=autocorr,
        series=_build_series_points(series),
    )
    return PrimitiveOutput(findings=findings)


primitive = Primitive(
    name="time_series_profile",
    params_model=TimeSeriesProfileParams,
    findings_model=TimeSeriesProfileFindings,
    run=run,
)
register(primitive)
