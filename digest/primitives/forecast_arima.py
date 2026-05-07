"""`forecast_arima` primitive — explicit-order ARIMA forecast.

Order is fixed via params; no auto-arima at runtime so behavior remains
deterministic. Frequency is inferred from the time index when `freq` is None;
explicit `freq` resamples first.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from statsmodels.tsa.arima.model import ARIMA

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register


class ForecastArimaParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    time_column: str
    value_column: str
    horizon: int = Field(gt=0)
    freq: str | None = None
    order: tuple[int, int, int] = (1, 1, 1)


class ForecastPoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: str
    mean: float
    lower_95: float
    upper_95: float


class HistoryPoint(BaseModel):
    """Subsampled actual observation prior to the forecast horizon."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: str
    value: float


class ForecastArimaFindings(Findings):
    time_column: str
    value_column: str
    horizon: int
    order: list[int]
    aic: float
    bic: float
    rmse_train: float
    forecast: list[ForecastPoint]
    history: list[HistoryPoint]


_HISTORY_CAP = 120


def _validate(df: pd.DataFrame, time_col: str, value_col: str) -> None:
    missing = [c for c in (time_col, value_col) if c not in df.columns]
    if missing:
        raise ValueError(f"forecast_arima: columns missing from dataframe: {missing}")


def _prepare_series(
    df: pd.DataFrame, time_col: str, value_col: str, freq: str | None
) -> pd.Series:
    sub = df[[time_col, value_col]].dropna().copy()
    sub[time_col] = pd.to_datetime(sub[time_col])
    sub = sub.sort_values(time_col).set_index(time_col)
    ts = sub[value_col].astype(float)
    dt_index = pd.DatetimeIndex(ts.index)
    inferred = freq or pd.infer_freq(dt_index)
    if inferred is not None:
        ts = ts.asfreq(inferred)
    return ts


def _subsample_history(s: pd.Series, cap: int = _HISTORY_CAP) -> list[HistoryPoint]:
    s = s.dropna()
    if s.size == 0:
        return []
    step = max(1, s.size // cap)
    out: list[HistoryPoint] = []
    for i in range(0, s.size, step):
        ts = pd.Timestamp(s.index[i]).isoformat()
        out.append(HistoryPoint(timestamp=ts, value=float(s.iloc[i])))
    return out


def run(
    df: pd.DataFrame,
    params: ForecastArimaParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed  # ARIMA fitting is deterministic without seed input
    _validate(df, params.time_column, params.value_column)

    ts = _prepare_series(df, params.time_column, params.value_column, params.freq)
    if len(ts.dropna()) < sum(params.order) + 2:
        raise ValueError(
            f"forecast_arima: not enough non-null observations ({len(ts.dropna())}) for order {params.order}"
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(ts, order=tuple(params.order))
        res = model.fit()

    fitted = res.fittedvalues
    rmse = float(np.sqrt(((ts - fitted).dropna() ** 2).mean()))

    forecast_res = res.get_forecast(steps=params.horizon)
    mean = forecast_res.predicted_mean
    ci = forecast_res.conf_int(alpha=0.05)

    points: list[ForecastPoint] = []
    lower_col, upper_col = ci.columns[0], ci.columns[1]
    for ts_idx in mean.index:
        points.append(
            ForecastPoint(
                timestamp=pd.Timestamp(ts_idx).isoformat(),
                mean=float(mean.loc[ts_idx]),
                lower_95=float(ci.loc[ts_idx, lower_col]),
                upper_95=float(ci.loc[ts_idx, upper_col]),
            )
        )
    points.sort(key=lambda p: p.timestamp)

    findings = ForecastArimaFindings(
        primitive="forecast_arima",
        time_column=params.time_column,
        value_column=params.value_column,
        horizon=params.horizon,
        order=list(params.order),
        aic=float(res.aic),
        bic=float(res.bic),
        rmse_train=rmse,
        forecast=points,
        history=_subsample_history(ts),
    )
    return PrimitiveOutput(findings=findings)


primitive = Primitive(
    name="forecast_arima",
    params_model=ForecastArimaParams,
    findings_model=ForecastArimaFindings,
    run=run,
)
register(primitive)
