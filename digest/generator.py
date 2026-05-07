"""Profile generator — propose a runnable ProfileSpec from a dataset.

`propose_profile(data_source, intent)` builds a compact dataset profile, asks
the glue model to pick a small set of primitives + params, and returns a
fully-validated `ProfileSpec`. AC-8 budget: ≤ 2 LLM calls (handled by
`complete_structured`'s built-in retry) and ≤ 30 s wall time.

The generated YAML is editable on disk; users review it before running
`digest run`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from digest.data_sources.base import DataSource
from digest.data_sources.csv_source import CsvSource
from digest.data_sources.parquet_source import ParquetSource
from digest.data_sources.postgres_source import PostgresSource
from digest.llm.client import GENERATOR_DEFAULT_MODEL, complete_structured
from digest.spec import (
    CsvSourceSpec,
    DataSourceSpec,
    NarrativeSpec,
    ParquetSourceSpec,
    PostgresSourceSpec,
    ProfileSpec,
    SubTaskSpec,
)


class GeneratorError(Exception):
    """Raised when the LLM-generated profile fails ProfileSpec validation."""

    def __init__(self, generated_payload: str, validation_error: str) -> None:
        super().__init__(f"generated profile failed validation: {validation_error}")
        self.generated_payload = generated_payload
        self.validation_error = validation_error


# ---------- intermediate LLM output schema ----------


class _GeneratedSubTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    primitive: str
    depends_on: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)


class _GeneratedProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    sub_tasks: list[_GeneratedSubTask]


# ---------- label row detection ----------


def _detect_label_row_index(df: pd.DataFrame) -> int | None:
    """Heuristic: legacy survey CSVs sometimes carry a question-text label
    row right after the column header (e.g. row 0 of feedback.csv has
    `q4 = "Quanto sei soddisfatto/a..."`). Returns 0 when at least 30% of
    the first row's non-null cells either repeat the column name verbatim
    or contain it as a substring; otherwise None.
    """
    if len(df) == 0:
        return None
    first = df.iloc[0]
    matches = 0
    seen = 0
    for col in df.columns:
        v = first[col]
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        seen += 1
        col_lc = str(col).strip().lower()
        v_lc = str(v).strip().lower()
        if not col_lc or not v_lc:
            continue
        if col_lc == v_lc or col_lc in v_lc:
            matches += 1
    if seen == 0:
        return None
    if matches / seen >= 0.30:
        return 0
    return None


# ---------- dataset profile ----------


def _profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return a compact, LLM-friendly summary of the dataset."""
    columns: list[dict[str, Any]] = []
    for name in df.columns:
        s = df[name]
        col: dict[str, Any] = {
            "name": str(name),
            "dtype": str(s.dtype),
            "n_missing": int(s.isna().sum()),
            "n_unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_datetime64_any_dtype(s):
            non_null = s.dropna()
            if len(non_null):
                col["min_ts"] = str(non_null.min())
                col["max_ts"] = str(non_null.max())
        elif pd.api.types.is_numeric_dtype(s):
            non_null = s.dropna()
            if len(non_null):
                col["min"] = float(non_null.min())
                col["max"] = float(non_null.max())
                col["mean"] = float(non_null.mean())
        else:
            counts = s.dropna().astype(str).value_counts().head(3)
            col["top_values"] = [
                {"value": str(v), "count": int(c)} for v, c in counts.items()
            ]
        columns.append(col)
    return {
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "columns": columns,
    }


# ---------- primitives description ----------


_PRIMITIVES_TABLE = """\
- prepare: clean rows. params: dropna (bool), dropna_subset (optional list[str]), drop_columns (list[str]), coerce_dtypes (dict[str, str]), errors ("raise"|"coerce"). When coerce_dtypes is non-empty, ALWAYS set errors: "coerce" and dropna: true with dropna_subset listing the coerced columns; raw int columns frequently contain NaN values that astype cannot handle.
- descriptive_stats: per-column summaries. params: columns (optional list[str]), quantiles (list[float]), top_k_categorical (int).
- correlate: pairwise correlations + heatmap. params: method (pearson|spearman|kendall), columns (optional list[str]), min_abs (float in [0,1]).
- compare_groups: statistical group comparison. params: value_column (str), group_column (str), test (auto|t|anova|kruskal|mannwhitney), alpha (float).
- segment_kmeans: KMeans clustering, adds cluster_id column. params: features (non-empty list[str]), k (int >= 2), scale (bool), random_state (int).
- detect_outliers: IQR/zscore/IsolationForest, adds is_outlier column. params: column (str), method (iqr|zscore|isolation_forest), iqr_multiplier|zscore_threshold|contamination.
- forecast_arima: explicit-order ARIMA + 95% CI plot. params: time_column (str), value_column (str), horizon (int > 0), freq (optional str), order (3-tuple of ints).
- profile_groups: per-group means/std/median + Cohen's d. params: group_column (str), feature_columns (optional list[str]).
- trend_detection: linear trend per group via OLS. params: value_column (str), time_column (str), group_by (optional str), alpha (float).
- time_series_profile: triage a single series (ADF stationarity, seasonality hint). params: value_column (str), time_column (str), freq (optional str).
- composite_index: weighted composite + optional NPS. params: value_columns (list[str]), weights (optional dict[str, float]), nps_column (optional str), nps_mapping (optional dict[str, "promoter"|"passive"|"detractor"]).
- pairwise_compare: all-pairs post-hoc after an omnibus test. params: value_column (str), group_column (str), test ("mann_whitney"|"t"), correction ("bonferroni"|"holm"|"none"), alpha (float).
- group_ranking: top-N/bottom-N rollup with per-group strengths/weaknesses. params: value_column (str), group_column (str), top_n (int), bottom_n (int), feature_columns (optional list[str]).
- keyword_themes: deterministic theme extraction from free text. params: text_columns (list[str]), theme_dictionary (dict[str, list[str]]), group_by (optional str).
- sentiment_classify: LLM-classified sentiment per response. params: text_columns (list[str]), categories (list[str]), group_by (optional str), batch_size (int)."""


def _describe_primitives() -> str:
    return _PRIMITIVES_TABLE


# ---------- prompt building ----------


_SYSTEM_PROMPT = (
    "You design a data analysis profile by selecting primitives and their "
    "parameters from a fixed library. Output ONLY the JSON object matching "
    "the schema. No explanation, no markdown. Use lowercase snake_case task "
    "ids. Each task's depends_on must reference an earlier task in the list. "
    "Prefer 3-5 sub-tasks. Always start with a `prepare` task when the "
    "dataset has missing values."
)


def _build_prompt(
    dataset_profile: dict[str, Any], intent: str | None
) -> tuple[str, str]:
    intent_line = (
        f"Intent: {intent}"
        if intent
        else "Intent: (none - pick a useful default analysis)"
    )
    user = (
        f"{intent_line}\n\n"
        f"Dataset:\n{json.dumps(dataset_profile, indent=2)}\n\n"
        f"Available primitives:\n{_describe_primitives()}\n\n"
        f"Build the profile now."
    )
    return _SYSTEM_PROMPT, user


# ---------- DataSource → DataSourceSpec reverse map ----------


def _source_to_spec(
    source: DataSource, *, header_label_row: int | None = None
) -> DataSourceSpec:
    if isinstance(source, CsvSource):
        return CsvSourceSpec(
            type="csv",
            path=source.path,
            header_label_row=header_label_row
            if header_label_row is not None
            else source.header_label_row,
        )
    if isinstance(source, ParquetSource):
        return ParquetSourceSpec(type="parquet", path=source.path)
    if isinstance(source, PostgresSource):
        return PostgresSourceSpec(
            type="postgres", dsn=source.dsn, query=source.query, params=source.params
        )
    raise ValueError(f"unsupported DataSource type: {type(source).__name__}")


# ---------- prepare safety net ----------


def _harden_prepare_params(sub_tasks: list[SubTaskSpec]) -> list[SubTaskSpec]:
    """Force `prepare` tasks with non-empty `coerce_dtypes` to also set
    `errors: coerce` and `dropna: true` (with subset = coerced columns).
    Without this, casting a NaN-containing column to `int64` raises at
    runtime and the whole pipeline fails. The LLM gets this wrong often
    enough that we override its choice rather than just defaulting it
    -- users wanting strict behaviour can edit the YAML.
    """
    out: list[SubTaskSpec] = []
    for task in sub_tasks:
        if task.primitive != "prepare":
            out.append(task)
            continue
        params = dict(task.params)
        coerce = params.get("coerce_dtypes") or {}
        if coerce:
            params["errors"] = "coerce"
            params["dropna"] = True
            if not params.get("dropna_subset"):
                params["dropna_subset"] = sorted(coerce.keys())
        out.append(
            SubTaskSpec(
                id=task.id,
                primitive=task.primitive,
                depends_on=list(task.depends_on),
                params=params,
            )
        )
    return out


# Per-primitive: parameter names that hold a list of feature columns the
# primitive requires to be numeric. The generator filters the LLM's choices
# against the dataset profile so it cannot pass a categorical column where
# the primitive needs a number.
_NUMERIC_FEATURE_PARAMS: dict[str, tuple[str, ...]] = {
    "segment_kmeans": ("features",),
    "profile_groups": ("feature_columns",),
    "group_ranking": ("feature_columns",),
    "correlate": ("columns",),
    "composite_index": ("value_columns",),
}


def _numeric_columns(dataset_profile: dict[str, Any]) -> set[str]:
    return {
        c["name"]
        for c in dataset_profile.get("columns", [])
        if str(c.get("dtype", "")).startswith(("int", "float", "Int", "Float"))
    }


def _harden_numeric_features(
    sub_tasks: list[SubTaskSpec], numeric: set[str]
) -> list[SubTaskSpec]:
    """Drop non-numeric columns from the LLM's feature lists. The primitives
    enforce this themselves, but failing inside `run()` aborts the whole
    profile; filtering at generation time produces a runnable spec users
    can review and add to."""
    out: list[SubTaskSpec] = []
    for task in sub_tasks:
        keys = _NUMERIC_FEATURE_PARAMS.get(task.primitive)
        if not keys:
            out.append(task)
            continue
        params = dict(task.params)
        for key in keys:
            requested = params.get(key)
            if not isinstance(requested, list):
                continue
            kept = [c for c in requested if c in numeric]
            if kept != requested:
                params[key] = kept
        out.append(
            SubTaskSpec(
                id=task.id,
                primitive=task.primitive,
                depends_on=list(task.depends_on),
                params=params,
            )
        )
    return out


# ---------- main API ----------


def _build_profile_spec(
    generated: _GeneratedProfile,
    data_source: DataSource,
    name: str | None,
    *,
    header_label_row: int | None = None,
    numeric_columns: set[str] | None = None,
) -> ProfileSpec:
    raw = [
        SubTaskSpec(
            id=t.id,
            primitive=t.primitive,
            depends_on=list(t.depends_on),
            params=dict(t.params),
        )
        for t in generated.sub_tasks
    ]
    sub_tasks = _harden_prepare_params(raw)
    if numeric_columns is not None:
        sub_tasks = _harden_numeric_features(sub_tasks, numeric_columns)
    return ProfileSpec(
        name=name or generated.name,
        description=generated.description,
        data_source=_source_to_spec(data_source, header_label_row=header_label_row),
        seed=42,
        sub_tasks=sub_tasks,
        narrative=NarrativeSpec(),
    )


def propose_profile(
    data_source: DataSource,
    *,
    intent: str | None = None,
    name: str | None = None,
    glue_model: str | None = None,
) -> ProfileSpec:
    """Generate a runnable ProfileSpec for `data_source`.

    Uses the glue model with `complete_structured`'s native single-retry
    behavior, capping LLM calls at 2 per AC-8. If the dataset's first row
    looks like a question-text labels row, the source spec is rebuilt
    with `header_label_row: 0` so the row is dropped from data and its
    labels surface as `<abbr>` tooltips in the report.
    """
    df = data_source.load()

    label_row = _detect_label_row_index(df)
    if label_row is not None and isinstance(data_source, CsvSource) and data_source.header_label_row is None:
        # Rebuild the source so the dataset profile we send to the LLM
        # reflects the labels-row-dropped DataFrame.
        data_source = CsvSource(path=data_source.path, header_label_row=label_row)
        df = data_source.load()

    dataset_profile = _profile_dataset(df)
    system, user = _build_prompt(dataset_profile, intent)

    generated = complete_structured(
        system,
        user,
        _GeneratedProfile,
        model=glue_model or GENERATOR_DEFAULT_MODEL,
        max_tokens=1500,
    )

    try:
        return _build_profile_spec(
            generated,
            data_source,
            name,
            header_label_row=label_row,
            numeric_columns=_numeric_columns(dataset_profile),
        )
    except ValidationError as e:
        raise GeneratorError(
            generated_payload=generated.model_dump_json(),
            validation_error=str(e),
        ) from e


def generate_profile_yaml(
    data_source: DataSource,
    output_path: Path,
    *,
    intent: str | None = None,
    name: str | None = None,
) -> Path:
    """Propose a profile and write it to `output_path` as YAML."""
    spec = propose_profile(data_source, intent=intent, name=name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False))
    return output_path
