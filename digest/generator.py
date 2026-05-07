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
from typing import Any, Literal, get_args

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


# Literal of the 15 currently-registered primitives. Constraining the
# JSON schema to this set means a typo like "compare-groups" is rejected
# at parse time and triggers `complete_structured`'s built-in retry,
# rather than slipping through to ProfileSpec validation.
PrimitiveName = Literal[
    "compare_groups",
    "composite_index",
    "correlate",
    "descriptive_stats",
    "detect_outliers",
    "forecast_arima",
    "group_ranking",
    "keyword_themes",
    "pairwise_compare",
    "prepare",
    "profile_groups",
    "segment_kmeans",
    "sentiment_classify",
    "time_series_profile",
    "trend_detection",
]
_KNOWN_PRIMITIVES: tuple[str, ...] = tuple(get_args(PrimitiveName))


class _GeneratedSubTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    primitive: PrimitiveName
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
- prepare: use when the dataset has missing values, mixed dtypes, or a label/junk row to drop before analysis. ALWAYS first task. When coerce_dtypes is non-empty, ALWAYS pair it with errors: "coerce" and dropna: true (subset = the coerced columns) - raw int columns often hold NaN that astype cannot cast.
  params example: { errors: "coerce", dropna: true, dropna_subset: ["q4","q5"], coerce_dtypes: {"q4":"int64","q5":"int64"} }

- descriptive_stats: use when you want per-column summary tables (count, missing, mean/min/max, top categorical values). Cheap; safe to include early.
  params example: { columns: ["q4","q5","q6"], quantiles: [0.25,0.5,0.75], top_k_categorical: 5 }

- correlate: use when you want pairwise correlations between numeric columns. Reports a heatmap of |r|.
  params example: { method: "pearson", columns: ["q4","q5","q6"], min_abs: 0.1 }

- compare_groups: use when you want to test whether ONE numeric metric differs across the levels of ONE categorical column (e.g. q11 satisfaction by region).
  params example: { value_column: "q11", group_column: "region", test: "kruskal", alpha: 0.05 }

- pairwise_compare: use AFTER compare_groups when the omnibus test is significant and you want to know which specific group pairs differ.
  params example: { value_column: "q11", group_column: "region", test: "mann_whitney", correction: "bonferroni", alpha: 0.05 }

- profile_groups: use when you want per-group descriptive stats (mean/std/median + Cohen's d vs overall) across many numeric features. Good companion to compare_groups.
  params example: { group_column: "region", feature_columns: ["q4","q5","q6"] }

- group_ranking: use when you want a top-N / bottom-N ranking of groups on one metric, plus per-group strengths/weaknesses across other features.
  params example: { value_column: "q11", group_column: "region", top_n: 3, bottom_n: 3, feature_columns: ["q4","q5","q6"] }

- segment_kmeans: use when you want unsupervised clustering of rows by numeric features. Adds cluster_id column for downstream profile_groups.
  params example: { features: ["q4","q5","q6"], k: 4, scale: true, random_state: 42 }

- detect_outliers: use when you want to flag outliers in a single numeric column.
  params example: { column: "revenue", method: "iqr", iqr_multiplier: 1.5 }

- composite_index: use when you want a single weighted score combining several numeric columns, optionally with an NPS-style breakdown from a categorical recommendation column.
  params example: { value_columns: ["q4","q5","q6"], nps_column: "q16", nps_mapping: {"likely":"promoter","neutral":"passive","unlikely":"detractor"} }

- forecast_arima: use when you have a single numeric time series and want a forward forecast with 95% CI. Pick order conservatively (e.g. (1,1,1)).
  params example: { time_column: "date", value_column: "revenue", horizon: 12, order: [1,1,1] }

- time_series_profile: use when you want a triage of a single time series (ADF stationarity, seasonality hint, gaps). Run BEFORE forecast_arima.
  params example: { time_column: "date", value_column: "revenue" }

- trend_detection: use when you want a per-group linear trend (OLS slope + p-value) on a metric over time.
  params example: { time_column: "date", value_column: "revenue", group_by: "region", alpha: 0.05 }

- keyword_themes: use when you have free-text response columns and want deterministic theme counts using a keyword dictionary you supply.
  params example: { text_columns: ["q15","q17"], theme_dictionary: { duration: ["durata","tempo"], praise: ["ottimo","utile"] }, group_by: "region" }

- sentiment_classify: use when you want LLM-classified sentiment (positive/neutral/constructive) per free-text response. Marks the run as nondeterministic.
  params example: { text_columns: ["q17"], categories: ["positive","neutral","constructive"], group_by: "region", batch_size: 8 }"""


def _describe_primitives() -> str:
    return _PRIMITIVES_TABLE


# ---------- column-role synthesis ----------
#
# The dataset profile from `_profile_dataset()` has per-column dtype + cardinality
# stats. We turn those into role buckets the LLM can read directly so it does
# not pick e.g. an ID column as a value_column or a numeric column as
# text_column. Pure deterministic Python, no LLM call.

_LOW_CARDINALITY_MAX = 50
_FREE_TEXT_MIN_UNIQUE = 50
_FREE_TEXT_MIN_AVG_LEN = 20
_ID_LIKE_UNIQUENESS = 0.95


def _is_numeric_dtype(dtype: str) -> bool:
    return dtype.startswith(("int", "float", "Int", "Float"))


def _is_datetime_dtype(dtype: str) -> bool:
    return "datetime" in dtype.lower() or dtype.startswith("M8")


def _avg_top_value_len(col: dict[str, Any]) -> float:
    top = col.get("top_values") or []
    if not top:
        return 0.0
    lengths = [len(str(item.get("value") or "")) for item in top]
    return sum(lengths) / len(lengths)


def _classify_column(col: dict[str, Any], n_rows: int) -> str:
    """Return a role bucket: numeric / datetime / categorical / text / id_like / unknown."""
    dtype = str(col.get("dtype") or "")
    n_unique = int(col.get("n_unique") or 0)
    if _is_datetime_dtype(dtype):
        return "datetime"
    if _is_numeric_dtype(dtype):
        return "numeric"
    if n_rows > 0 and n_unique / n_rows >= _ID_LIKE_UNIQUENESS:
        return "id_like"
    if n_unique <= _LOW_CARDINALITY_MAX:
        return "categorical"
    if n_unique > _FREE_TEXT_MIN_UNIQUE and _avg_top_value_len(col) >= _FREE_TEXT_MIN_AVG_LEN:
        return "text"
    return "unknown"


def _synthesize_column_roles(profile: dict[str, Any]) -> str:
    """Render a 'column roles' guide for the LLM, derived from the dataset profile."""
    n_rows = int(profile.get("n_rows") or 0)
    buckets: dict[str, list[str]] = {
        "numeric": [],
        "categorical": [],
        "datetime": [],
        "text": [],
        "id_like": [],
    }
    for col in profile.get("columns") or []:
        name = str(col.get("name"))
        bucket = _classify_column(col, n_rows)
        if bucket == "datetime":
            ts_range = ""
            if col.get("min_ts") and col.get("max_ts"):
                ts_range = f" (range {col['min_ts']}..{col['max_ts']})"
            buckets["datetime"].append(f"{name}{ts_range}")
        elif bucket == "categorical":
            buckets["categorical"].append(f"{name} ({col.get('n_unique')} levels)")
        elif bucket in buckets:
            buckets[bucket].append(name)

    def _line(label: str, items: list[str]) -> str:
        if not items:
            return f"  {label}: (none in this dataset)"
        return f"  {label}: {', '.join(items)}"

    return (
        "Column roles (pick from these when filling primitive params):\n"
        f"{_line('Numeric (value_column / value_columns / features)', buckets['numeric'])}\n"
        f"{_line('Low-cardinality categorical (group_column / group_by)', buckets['categorical'])}\n"
        f"{_line('Datetime (time_column)', buckets['datetime'])}\n"
        f"{_line('Free-text (text_columns)', buckets['text'])}\n"
        f"{_line('ID-like / skip in primitives', buckets['id_like'])}"
    )


# ---------- prompt building ----------


_FEW_SHOT_EXAMPLES = """\
Two worked examples of profiles you might produce.

Example A - small survey (Likert ratings + region + free-text + NPS column):
{
  "name": "training_satisfaction",
  "description": "Survey overview with group comparison + theme extraction.",
  "sub_tasks": [
    {"id": "clean", "primitive": "prepare", "depends_on": [],
     "params": {"errors": "coerce", "dropna": true,
                "dropna_subset": ["q1","q2","q3"],
                "coerce_dtypes": {"q1":"int64","q2":"int64","q3":"int64"}}},
    {"id": "stats", "primitive": "descriptive_stats", "depends_on": ["clean"],
     "params": {"columns": ["q1","q2","q3"]}},
    {"id": "compare_q3", "primitive": "compare_groups", "depends_on": ["clean"],
     "params": {"value_column": "q3", "group_column": "region", "test": "kruskal"}},
    {"id": "themes", "primitive": "keyword_themes", "depends_on": ["clean"],
     "params": {"text_columns": ["q15"],
                "theme_dictionary": {"duration": ["long","short"], "praise": ["great","useful"]}}},
    {"id": "composite", "primitive": "composite_index", "depends_on": ["clean"],
     "params": {"value_columns": ["q1","q2","q3"],
                "nps_column": "q16",
                "nps_mapping": {"likely":"promoter","neutral":"passive","unlikely":"detractor"}}}
  ]
}

Example B - time-series KPI (date + revenue + region):
{
  "name": "revenue_trends",
  "description": "Profile + forecast revenue with per-region trend.",
  "sub_tasks": [
    {"id": "clean", "primitive": "prepare", "depends_on": [],
     "params": {"dropna": true, "dropna_subset": ["date","revenue"]}},
    {"id": "ts", "primitive": "time_series_profile", "depends_on": ["clean"],
     "params": {"time_column": "date", "value_column": "revenue"}},
    {"id": "forecast", "primitive": "forecast_arima", "depends_on": ["clean"],
     "params": {"time_column": "date", "value_column": "revenue", "horizon": 12, "order": [1,1,1]}},
    {"id": "trend_by_region", "primitive": "trend_detection", "depends_on": ["clean"],
     "params": {"time_column": "date", "value_column": "revenue", "group_by": "region"}}
  ]
}"""


_SYSTEM_PROMPT = (
    "You design a data analysis profile by selecting primitives and their "
    "parameters from a fixed library. Output ONLY the JSON object matching "
    "the schema. No explanation, no markdown, no commentary. Use lowercase "
    "snake_case task ids. Each task's depends_on must reference an earlier "
    "task in the list. Prefer 3-5 sub-tasks. Always start with a `prepare` "
    "task when the dataset has missing values. Pick column names ONLY from "
    "the 'Column roles' block in the user prompt - never invent columns.\n\n"
    + _FEW_SHOT_EXAMPLES
)


def _build_prompt(
    dataset_profile: dict[str, Any], intent: str | None
) -> tuple[str, str]:
    intent_line = (
        f"Intent: {intent}"
        if intent
        else "Intent: (none - pick a useful default analysis)"
    )
    column_roles = _synthesize_column_roles(dataset_profile)
    user = (
        f"{intent_line}\n\n"
        f"{column_roles}\n\n"
        f"Dataset (full per-column profile):\n{json.dumps(dataset_profile, indent=2)}\n\n"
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
