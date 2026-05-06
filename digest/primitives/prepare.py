"""`prepare` primitive — column drops, dtype coercion, optional dropna.

Operations apply in a fixed order so results are deterministic regardless
of param dict ordering: drop columns → coerce dtypes → dropna.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register


class PrepareParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dropna: bool = False
    dropna_subset: list[str] | None = None
    drop_columns: list[str] = Field(default_factory=list)
    coerce_dtypes: dict[str, str] = Field(default_factory=dict)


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
        out[col] = out[col].astype(dtype)  # type: ignore[call-overload]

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
