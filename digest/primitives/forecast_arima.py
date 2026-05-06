"""`forecast_arima` primitive — explicit-order ARIMA forecast.

Order is fixed via params; no auto-arima at runtime so behavior remains
deterministic. Frequency is inferred from the time index when `freq` is None;
explicit `freq` resamples first.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field
from statsmodels.tsa.arima.model import ARIMA

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register
from digest.render.charts import render_chart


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


class ForecastArimaFindings(Findings):
    time_column: str
    value_column: str
    horizon: int
    order: list[int]
    aic: float
    bic: float
    rmse_train: float
    forecast: list[ForecastPoint]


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


def _render_forecast_chart(
    history: pd.Series,
    forecast_points: list[ForecastPoint],
    value_column: str,
) -> bytes:
    fc_dates = pd.to_datetime([p.timestamp for p in forecast_points])
    fc_mean = np.array([p.mean for p in forecast_points])
    fc_low = np.array([p.lower_95 for p in forecast_points])
    fc_high = np.array([p.upper_95 for p in forecast_points])

    def draw(fig: Figure) -> None:
        ax = fig.add_subplot()
        ax.plot(history.index, history.to_numpy(), label="actual")
        ax.plot(fc_dates, fc_mean, label="forecast", color="orange")
        ax.fill_between(fc_dates, fc_low, fc_high, alpha=0.2, color="orange", label="95% CI")
        ax.set_ylabel(value_column)
        ax.legend(loc="best", fontsize="small")
        fig.autofmt_xdate()
        fig.tight_layout()

    return render_chart(draw)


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
    )
    chart = _render_forecast_chart(ts.dropna(), points, params.value_column)
    return PrimitiveOutput(findings=findings, chart_png=chart)


primitive = Primitive(
    name="forecast_arima",
    params_model=ForecastArimaParams,
    findings_model=ForecastArimaFindings,
    run=run,
)
register(primitive)
