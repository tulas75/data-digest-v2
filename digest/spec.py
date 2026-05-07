"""ProfileSpec — declarative analysis profile + YAML loader.

A profile spec is the user-facing source of truth: it names a data source,
lists the sub-tasks (primitives + their params + dependencies), an optional
narrative configuration, and a seed. The orchestrator runs the spec without
making any LLM calls when `narrative.enabled=false` (AC-6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from digest.data_sources.base import DataSource
from digest.data_sources.csv_source import CsvSource
from digest.data_sources.parquet_source import ParquetSource
from digest.data_sources.postgres_source import PostgresSource


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CsvSourceSpec(_Frozen):
    type: Literal["csv"]
    path: Path
    header_label_row: int | None = None


class ParquetSourceSpec(_Frozen):
    type: Literal["parquet"]
    path: Path


class PostgresSourceSpec(_Frozen):
    type: Literal["postgres"]
    dsn: str
    query: str
    params: dict[str, Any] = Field(default_factory=dict)


DataSourceSpec = Annotated[
    CsvSourceSpec | ParquetSourceSpec | PostgresSourceSpec,
    Field(discriminator="type"),
]


class SubTaskSpec(_Frozen):
    id: str
    primitive: str
    depends_on: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)


class NarrativeSpec(_Frozen):
    enabled: bool = False
    model: str | None = None
    template: str = "executive_summary"


class ProfileSpec(BaseModel):
    """Top-level declarative profile.

    Validation runs the registered primitives' params models against each
    sub-task at load time, so misconfigured profiles fail fast (before any
    data is loaded or LLM is called).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str = ""
    data_source: DataSourceSpec
    seed: int = 42
    sub_tasks: list[SubTaskSpec]
    narrative: NarrativeSpec = NarrativeSpec()

    @model_validator(mode="after")
    def _validate_dag(self) -> Self:
        from digest.primitives.base import _import_all
        from digest.primitives.base import get as get_primitive

        _import_all()

        ids = [t.id for t in self.sub_tasks]
        if len(ids) != len(set(ids)):
            seen: set[str] = set()
            dups: list[str] = []
            for i in ids:
                if i in seen and i not in dups:
                    dups.append(i)
                seen.add(i)
            raise ValueError(f"duplicate sub_task ids: {sorted(dups)}")

        id_set = set(ids)
        for t in self.sub_tasks:
            for dep in t.depends_on:
                if dep not in id_set:
                    raise ValueError(
                        f"sub_task {t.id!r} depends on unknown id {dep!r}"
                    )

        for t in self.sub_tasks:
            try:
                primitive = get_primitive(t.primitive)
            except KeyError as e:
                raise ValueError(str(e).strip("'")) from e
            try:
                primitive.params_model.model_validate(t.params)
            except Exception as e:
                raise ValueError(
                    f"sub_task {t.id!r}: invalid params for primitive {t.primitive!r}: {e}"
                ) from e

        return self


def load_profile_spec(path: Path | str) -> ProfileSpec:
    """Read a YAML file from disk and validate it as a ProfileSpec."""
    with open(Path(path)) as f:
        data = yaml.safe_load(f)
    return ProfileSpec.model_validate(data)


def build_data_source(spec: DataSourceSpec) -> DataSource:
    """Translate a parsed DataSourceSpec into a runnable DataSource."""
    if isinstance(spec, CsvSourceSpec):
        return CsvSource(path=spec.path, header_label_row=spec.header_label_row)
    if isinstance(spec, ParquetSourceSpec):
        return ParquetSource(path=spec.path)
    if isinstance(spec, PostgresSourceSpec):
        return PostgresSource(dsn=spec.dsn, query=spec.query, params=dict(spec.params))
    raise ValueError(f"unsupported data source spec: {type(spec).__name__}")
