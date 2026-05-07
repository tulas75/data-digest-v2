"""`prepare` primitive — column drops, dtype coercion, optional dropna.

Operations apply in a fixed order so results are deterministic regardless
of param dict ordering: drop columns → coerce dtypes → dropna.

Set `errors: coerce` to convert unparseable values to NaN/NaT instead of
raising — useful for survey CSVs that ship a question-text row alongside
real data. Pair with `dropna: true` to drop those rows.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register

CoerceErrors = Literal["raise", "coerce"]


class PrepareParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dropna: bool = False
    dropna_subset: list[str] | None = None
    drop_columns: list[str] = Field(default_factory=list)
    coerce_dtypes: dict[str, str] = Field(default_factory=dict)
    errors: CoerceErrors = "raise"


class PrepareFindings(Findings):
    rows_before: int
    rows_after: int
    columns_before: list[str]
    columns_after: list[str]
    rows_dropped_na: int
    columns_dropped: list[str]
    dtype_coercions: dict[str, str]


def _validate_columns_exist(df: pd.DataFrame, cols: list[str], context: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"prepare: {context} columns missing from dataframe: {missing}")


def _coerce_column(s: pd.Series, dtype: str, errors: CoerceErrors) -> pd.Series:
    """Coerce a column to `dtype`. With `errors=coerce`, unparseable values
    become NaN/NaT instead of raising. Integer targets become nullable Int64
    so NaN can survive until `dropna` cleans them up.
    """
    if errors == "raise":
        return s.astype(dtype)  # type: ignore[call-overload,no-any-return]
    if dtype.startswith(("datetime", "M8")):
        # ISO8601 covers the common case (YYYY-MM-DD, YYYY-MM-DDTHH:MM:SS, etc.)
        # without the per-row dateutil fallback warning. Falls back to mixed
        # parsing if the column doesn't conform.
        try:
            return pd.to_datetime(s, errors="coerce", format="ISO8601")
        except ValueError:
            return pd.to_datetime(s, errors="coerce", format="mixed")
    if dtype.startswith(("int", "Int")):
        return pd.to_numeric(s, errors="coerce").astype("Int64")
    if dtype.startswith(("float", "Float")):
        return pd.to_numeric(s, errors="coerce").astype(dtype)  # type: ignore[call-overload,no-any-return]
    return s.astype(dtype)  # type: ignore[call-overload,no-any-return]


def run(
    df: pd.DataFrame,
    params: PrepareParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed  # prepare has no random component
    rows_before = len(df)
    columns_before = list(df.columns)

    _validate_columns_exist(df, params.drop_columns, "drop_columns")
    if params.dropna_subset is not None:
        _validate_columns_exist(df, params.dropna_subset, "dropna_subset")
    _validate_columns_exist(df, list(params.coerce_dtypes), "coerce_dtypes")

    out = df.drop(columns=list(params.drop_columns))

    for col, dtype in params.coerce_dtypes.items():
        out[col] = _coerce_column(out[col], dtype, params.errors)

    rows_dropped_na = 0
    if params.dropna:
        before = len(out)
        subset = params.dropna_subset if params.dropna_subset is not None else None
        out = out.dropna(subset=subset).reset_index(drop=True)
        rows_dropped_na = before - len(out)

    findings = PrepareFindings(
        primitive="prepare",
        rows_before=rows_before,
        rows_after=len(out),
        columns_before=columns_before,
        columns_after=list(out.columns),
        rows_dropped_na=rows_dropped_na,
        columns_dropped=sorted(params.drop_columns),
        dtype_coercions=dict(sorted(params.coerce_dtypes.items())),
    )
    return PrimitiveOutput(findings=findings, dataframe=out)


primitive = Primitive(
    name="prepare",
    params_model=PrepareParams,
    findings_model=PrepareFindings,
    run=run,
)
register(primitive)
