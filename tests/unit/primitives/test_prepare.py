"""Tests for the `prepare` primitive."""

from __future__ import annotations

import pandas as pd
import pytest

from digest.primitives.prepare import PrepareParams, run


def _df_with_nulls() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "a": [1, 2, None, 4],
            "b": ["x", "y", "z", None],
            "c": [10.0, 20.0, 30.0, 40.0],
        }
    )


def test_prepare_passthrough_when_no_ops() -> None:
    df = _df_with_nulls()
    out = run(df, PrepareParams())
    assert out.dataframe is not None
    assert len(out.dataframe) == 4
    assert list(out.dataframe.columns) == ["a", "b", "c"]
    assert out.findings.rows_before == 4
    assert out.findings.rows_after == 4
    assert out.findings.rows_dropped_na == 0
    assert out.findings.columns_dropped == []


def test_prepare_drops_na_rows() -> None:
    df = _df_with_nulls()
    out = run(df, PrepareParams(dropna=True))
    assert out.dataframe is not None
    assert len(out.dataframe) == 2  # rows 2 and 3 had NaN somewhere
    assert out.findings.rows_dropped_na == 2


def test_prepare_drops_na_only_in_subset() -> None:
    df = _df_with_nulls()
    out = run(df, PrepareParams(dropna=True, dropna_subset=["c"]))
    assert out.dataframe is not None
    assert len(out.dataframe) == 4  # column c has no NaN
    assert out.findings.rows_dropped_na == 0


def test_prepare_drops_columns() -> None:
    df = _df_with_nulls()
    out = run(df, PrepareParams(drop_columns=["b"]))
    assert out.dataframe is not None
    assert list(out.dataframe.columns) == ["a", "c"]
    assert out.findings.columns_dropped == ["b"]


def test_prepare_coerces_dtypes() -> None:
    df = pd.DataFrame({"a": ["1", "2", "3"], "b": ["1.5", "2.5", "3.5"]})
    out = run(df, PrepareParams(coerce_dtypes={"a": "int64", "b": "float64"}))
    assert out.dataframe is not None
    assert str(out.dataframe["a"].dtype) == "int64"
    assert str(out.dataframe["b"].dtype) == "float64"
    assert out.findings.dtype_coercions == {"a": "int64", "b": "float64"}


def test_prepare_unknown_drop_column_raises() -> None:
    df = _df_with_nulls()
    with pytest.raises(ValueError, match="missing"):
        run(df, PrepareParams(drop_columns=["nope"]))


def test_prepare_unknown_dropna_subset_raises() -> None:
    df = _df_with_nulls()
    with pytest.raises(ValueError, match="missing"):
        run(df, PrepareParams(dropna=True, dropna_subset=["nope"]))


def test_prepare_unknown_coerce_column_raises() -> None:
    df = _df_with_nulls()
    with pytest.raises(ValueError, match="missing"):
        run(df, PrepareParams(coerce_dtypes={"nope": "int64"}))


def test_prepare_is_deterministic() -> None:
    df = _df_with_nulls()
    params = PrepareParams(dropna=True, drop_columns=["b"])
    a = run(df, params)
    b = run(df, params)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())


def test_prepare_does_not_mutate_input() -> None:
    df = _df_with_nulls()
    snapshot = df.copy()
    run(df, PrepareParams(dropna=True, drop_columns=["b"]))
    pd.testing.assert_frame_equal(df, snapshot)


# ---------- errors=coerce ----------


def test_prepare_errors_raise_propagates_bad_values() -> None:
    df = pd.DataFrame({"a": ["1", "2", "header text"]})
    with pytest.raises(ValueError):
        run(df, PrepareParams(coerce_dtypes={"a": "int64"}))


def test_prepare_errors_coerce_replaces_bad_values_with_na() -> None:
    df = pd.DataFrame({"a": ["1", "2", "not a number", "4"]})
    out = run(
        df,
        PrepareParams(
            coerce_dtypes={"a": "int64"},
            errors="coerce",
        ),
    )
    assert out.dataframe is not None
    # nullable Int64 keeps NaN-equivalent for unparseable rows
    assert str(out.dataframe["a"].dtype) == "Int64"
    assert out.dataframe["a"].isna().sum() == 1


def test_prepare_errors_coerce_with_dropna_drops_unparseable_rows() -> None:
    df = pd.DataFrame({"a": ["1", "2", "header", "4"], "b": [10, 20, 30, 40]})
    out = run(
        df,
        PrepareParams(
            coerce_dtypes={"a": "int64"},
            errors="coerce",
            dropna=True,
            dropna_subset=["a"],
        ),
    )
    assert out.dataframe is not None
    assert len(out.dataframe) == 3
    assert out.findings.rows_dropped_na == 1


def test_prepare_errors_coerce_handles_datetime() -> None:
    df = pd.DataFrame({"d": ["2024-01-01", "not a date", "2024-01-03"]})
    out = run(
        df,
        PrepareParams(
            coerce_dtypes={"d": "datetime64[ns]"},
            errors="coerce",
        ),
    )
    assert out.dataframe is not None
    assert out.dataframe["d"].isna().sum() == 1


def test_prepare_errors_coerce_handles_float() -> None:
    df = pd.DataFrame({"x": ["1.5", "bad", "3.5"]})
    out = run(
        df,
        PrepareParams(coerce_dtypes={"x": "float64"}, errors="coerce"),
    )
    assert out.dataframe is not None
    assert str(out.dataframe["x"].dtype) == "float64"
    assert out.dataframe["x"].isna().sum() == 1
