"""Tests for ProfileSpec, DataSourceSpec discriminated union, and YAML loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from digest.data_sources.csv_source import CsvSource
from digest.data_sources.parquet_source import ParquetSource
from digest.data_sources.postgres_source import PostgresSource
from digest.spec import (
    CsvSourceSpec,
    ParquetSourceSpec,
    PostgresSourceSpec,
    ProfileSpec,
    build_data_source,
    load_profile_spec,
)


def _csv_yaml(path: Path) -> str:
    return f"""
name: simple
description: smoke
data_source:
  type: csv
  path: {path}
seed: 7
sub_tasks:
  - id: stats
    primitive: descriptive_stats
"""


# ---------- discriminated union ----------


def test_data_source_discriminator_csv(tmp_path: Path) -> None:
    csv = tmp_path / "x.csv"
    csv.write_text("a\n1\n")
    spec = ProfileSpec.model_validate(
        {
            "name": "p",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [{"id": "s", "primitive": "descriptive_stats"}],
        }
    )
    assert isinstance(spec.data_source, CsvSourceSpec)


def test_data_source_discriminator_parquet(tmp_path: Path) -> None:
    pq = tmp_path / "x.parquet"
    pq.write_bytes(b"")  # path validation is lazy; spec only checks shape
    spec = ProfileSpec.model_validate(
        {
            "name": "p",
            "data_source": {"type": "parquet", "path": str(pq)},
            "sub_tasks": [{"id": "s", "primitive": "descriptive_stats"}],
        }
    )
    assert isinstance(spec.data_source, ParquetSourceSpec)


def test_data_source_discriminator_postgres() -> None:
    spec = ProfileSpec.model_validate(
        {
            "name": "p",
            "data_source": {
                "type": "postgres",
                "dsn": "postgresql://localhost/test",
                "query": "SELECT 1",
            },
            "sub_tasks": [{"id": "s", "primitive": "descriptive_stats"}],
        }
    )
    assert isinstance(spec.data_source, PostgresSourceSpec)


# ---------- defaults ----------


def test_narrative_defaults_to_disabled(tmp_path: Path) -> None:
    csv = tmp_path / "x.csv"
    csv.write_text("a\n1\n")
    spec = ProfileSpec.model_validate(
        {
            "name": "p",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [{"id": "s", "primitive": "descriptive_stats"}],
        }
    )
    assert spec.narrative.enabled is False
    assert spec.seed == 42  # default


# ---------- YAML loader ----------


def test_load_profile_spec_round_trip(tmp_path: Path) -> None:
    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2\n")
    yaml_path = tmp_path / "profile.yaml"
    yaml_path.write_text(_csv_yaml(csv))

    spec = load_profile_spec(yaml_path)
    assert spec.name == "simple"
    assert spec.seed == 7
    assert isinstance(spec.data_source, CsvSourceSpec)
    assert spec.sub_tasks[0].primitive == "descriptive_stats"


# ---------- cross-validation ----------


def test_duplicate_task_ids_raise(tmp_path: Path) -> None:
    csv = tmp_path / "x.csv"
    csv.write_text("a\n1\n")
    with pytest.raises(ValueError, match="duplicate"):
        ProfileSpec.model_validate(
            {
                "name": "p",
                "data_source": {"type": "csv", "path": str(csv)},
                "sub_tasks": [
                    {"id": "a", "primitive": "descriptive_stats"},
                    {"id": "a", "primitive": "descriptive_stats"},
                ],
            }
        )


def test_unknown_depends_on_raises(tmp_path: Path) -> None:
    csv = tmp_path / "x.csv"
    csv.write_text("a\n1\n")
    with pytest.raises(ValueError, match="unknown"):
        ProfileSpec.model_validate(
            {
                "name": "p",
                "data_source": {"type": "csv", "path": str(csv)},
                "sub_tasks": [
                    {"id": "a", "primitive": "descriptive_stats", "depends_on": ["nope"]},
                ],
            }
        )


def test_unknown_primitive_raises(tmp_path: Path) -> None:
    csv = tmp_path / "x.csv"
    csv.write_text("a\n1\n")
    with pytest.raises(ValueError, match="Unknown primitive"):
        ProfileSpec.model_validate(
            {
                "name": "p",
                "data_source": {"type": "csv", "path": str(csv)},
                "sub_tasks": [{"id": "a", "primitive": "not_a_real_one"}],
            }
        )


def test_invalid_params_raise_at_load(tmp_path: Path) -> None:
    csv = tmp_path / "x.csv"
    csv.write_text("a\n1\n")
    with pytest.raises(ValueError, match="params"):
        ProfileSpec.model_validate(
            {
                "name": "p",
                "data_source": {"type": "csv", "path": str(csv)},
                "sub_tasks": [
                    {
                        "id": "a",
                        "primitive": "segment_kmeans",
                        "params": {"k": 0, "features": ["x"]},  # k must be >= 2
                    }
                ],
            }
        )


# ---------- factory ----------


def test_build_data_source_csv(tmp_path: Path) -> None:
    csv = tmp_path / "x.csv"
    csv.write_text("a\n1\n")
    src = build_data_source(CsvSourceSpec(type="csv", path=csv))
    assert isinstance(src, CsvSource)


def test_build_data_source_parquet(tmp_path: Path) -> None:
    pq = tmp_path / "x.parquet"
    pq.write_bytes(b"")
    src = build_data_source(ParquetSourceSpec(type="parquet", path=pq))
    assert isinstance(src, ParquetSource)


def test_build_data_source_postgres() -> None:
    src = build_data_source(
        PostgresSourceSpec(
            type="postgres", dsn="postgresql://localhost/test", query="SELECT 1"
        )
    )
    assert isinstance(src, PostgresSource)
