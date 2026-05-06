"""Tests for DataSource ABC, CsvSource, ParquetSource, PostgresSource."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from digest.data_sources.base import DataSource, hash_dataframe
from digest.data_sources.csv_source import CsvSource
from digest.data_sources.parquet_source import ParquetSource
from digest.data_sources.postgres_source import PostgresSource

# ---------- ABC ----------


def test_datasource_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        DataSource()  # type: ignore[abstract]


# ---------- hash_dataframe ----------


def test_hash_dataframe_is_stable_for_same_content() -> None:
    df1 = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    df2 = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    assert hash_dataframe(df1) == hash_dataframe(df2)


def test_hash_dataframe_differs_for_different_content() -> None:
    df1 = pd.DataFrame({"a": [1, 2, 3]})
    df2 = pd.DataFrame({"a": [1, 2, 4]})
    assert hash_dataframe(df1) != hash_dataframe(df2)


def test_hash_dataframe_differs_for_different_column_order() -> None:
    df1 = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    df2 = pd.DataFrame({"b": [3, 4], "a": [1, 2]})
    assert hash_dataframe(df1) != hash_dataframe(df2)


# ---------- CsvSource ----------


def test_csv_source_loads_dataframe(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a,b\n1,x\n2,y\n3,z\n")

    src = CsvSource(path=csv_path)
    df = src.load()

    assert list(df.columns) == ["a", "b"]
    assert len(df) == 3
    assert df["a"].tolist() == [1, 2, 3]


def test_csv_source_fingerprint_is_deterministic(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a,b\n1,x\n2,y\n")

    src1 = CsvSource(path=csv_path)
    src2 = CsvSource(path=csv_path)
    assert src1.fingerprint() == src2.fingerprint()


def test_csv_source_fingerprint_changes_when_file_changes(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a\n1\n")
    fp1 = CsvSource(path=csv_path).fingerprint()

    csv_path.write_text("a\n2\n")
    fp2 = CsvSource(path=csv_path).fingerprint()

    assert fp1 != fp2


def test_csv_source_missing_file_raises(tmp_path: Path) -> None:
    src = CsvSource(path=tmp_path / "nope.csv")
    with pytest.raises(FileNotFoundError):
        src.load()


# ---------- ParquetSource ----------


def test_parquet_source_round_trip(tmp_path: Path) -> None:
    pq_path = tmp_path / "data.parquet"
    pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).to_parquet(pq_path)

    src = ParquetSource(path=pq_path)
    df = src.load()

    assert list(df.columns) == ["a", "b"]
    assert df["a"].tolist() == [1, 2, 3]


def test_parquet_source_fingerprint_is_deterministic(tmp_path: Path) -> None:
    pq_path = tmp_path / "data.parquet"
    pd.DataFrame({"a": [1, 2]}).to_parquet(pq_path)

    fp1 = ParquetSource(path=pq_path).fingerprint()
    fp2 = ParquetSource(path=pq_path).fingerprint()
    assert fp1 == fp2


# ---------- PostgresSource ----------


def test_postgres_source_uses_parameterized_query() -> None:
    src = PostgresSource(
        dsn="postgresql://localhost/test",
        query="SELECT id, name FROM users WHERE region = %(region)s",
        params={"region": "EU"},
    )

    fake_cursor = MagicMock()
    fake_cursor.description = [("id",), ("name",)]
    fake_cursor.fetchall.return_value = [(1, "alice"), (2, "bob")]

    fake_conn = MagicMock()
    fake_conn.cursor.return_value.__enter__.return_value = fake_cursor

    with patch("digest.data_sources.postgres_source.psycopg.connect") as connect:
        connect.return_value.__enter__.return_value = fake_conn
        df = src.load()

    fake_cursor.execute.assert_called_once_with(
        "SELECT id, name FROM users WHERE region = %(region)s",
        {"region": "EU"},
    )
    assert list(df.columns) == ["id", "name"]
    assert df["name"].tolist() == ["alice", "bob"]


def test_postgres_source_fingerprint_includes_query_and_params() -> None:
    a = PostgresSource(
        dsn="postgresql://localhost/test", query="SELECT 1", params={"x": 1}
    )
    b = PostgresSource(
        dsn="postgresql://localhost/test", query="SELECT 1", params={"x": 1}
    )
    c = PostgresSource(
        dsn="postgresql://localhost/test", query="SELECT 1", params={"x": 2}
    )
    d = PostgresSource(
        dsn="postgresql://localhost/test", query="SELECT 2", params={"x": 1}
    )

    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()
    assert a.fingerprint() != d.fingerprint()


def test_postgres_source_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="query"):
        PostgresSource(dsn="postgresql://localhost/test", query="", params={})
