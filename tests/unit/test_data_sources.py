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


def test_csv_source_header_label_row_drops_label_row_from_load(
    tmp_path: Path,
) -> None:
    """Mirrors the legacy survey CSV shape: row 0 contains question text,
    rows 1+ are real numeric data. With ``header_label_row=0`` the labels
    row never reaches downstream primitives."""
    csv_path = tmp_path / "feedback.csv"
    csv_path.write_text(
        "id,q4,q5\n"
        "id,Quanto sei soddisfatto/a?,Adeguatezza materiali?\n"
        "001,4,3\n"
        "002,2,4\n"
    )
    src = CsvSource(path=csv_path, header_label_row=0)
    df = src.load()
    assert len(df) == 2
    assert "Quanto sei soddisfatto" not in df["q4"].astype(str).tolist()


def test_csv_source_column_labels_extracted_from_label_row(tmp_path: Path) -> None:
    csv_path = tmp_path / "feedback.csv"
    csv_path.write_text(
        "id,q4,q5\n"
        "id,Quanto sei soddisfatto/a?,Adeguatezza materiali?\n"
        "001,4,3\n"
    )
    labels = CsvSource(path=csv_path, header_label_row=0).column_labels()
    # Cells whose value equals the column header are skipped (they carry no
    # extra information). Only q4 and q5 yield labels here.
    assert "id" not in labels
    assert labels["q4"] == "Quanto sei soddisfatto/a?"
    assert labels["q5"] == "Adeguatezza materiali?"


def test_csv_source_header_label_row_preserves_numeric_dtypes(
    tmp_path: Path,
) -> None:
    """Regression: the label row used to be dropped after `read_csv`, so
    pandas' type inference saw its strings and demoted numeric columns to
    object dtype. Numeric primitives downstream then crashed on dtype
    mismatch. Skipping the row at read time keeps inference clean."""
    csv_path = tmp_path / "feedback.csv"
    csv_path.write_text(
        "id,score\n"
        "id,Quanto sei soddisfatto/a?\n"
        + "\n".join(f"00{i},{i + 1}" for i in range(20))
        + "\n"
    )
    df = CsvSource(path=csv_path, header_label_row=0).load()
    assert pd.api.types.is_numeric_dtype(df["score"])
    assert df["score"].iloc[0] == 1


def test_csv_source_column_labels_empty_without_label_row(tmp_path: Path) -> None:
    csv_path = tmp_path / "feedback.csv"
    csv_path.write_text("id,q4\n001,4\n002,3\n")
    assert CsvSource(path=csv_path).column_labels() == {}


def test_csv_source_fingerprint_changes_with_label_row_setting(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "x.csv"
    csv_path.write_text("a,b\n1,2\n3,4\n")
    a = CsvSource(path=csv_path).fingerprint()
    b = CsvSource(path=csv_path, header_label_row=0).fingerprint()
    # Different effective input -> different fingerprint, so reruns are not
    # accidentally treated as identical.
    assert a != b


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
