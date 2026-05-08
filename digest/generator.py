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


def _is_numeric_string(value: str) -> bool:
    s = value.strip()
    if not s:
        return False
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _detect_label_row_index(df: pd.DataFrame) -> int | None:
    """Heuristic: legacy survey CSVs often ship a label/junk row right after
    the column header (e.g. feedback.csv row 0 has ``q4`` = "Quanto sei
    soddisfatto/a..."). Two combined signals; either >= 30% means yes:

    1. **Header echo** - first-row cell repeats the column name verbatim or
       contains it as a substring.
    2. **Type mismatch** - first-row cell is a non-numeric string while the
       rest of that column looks numeric. This catches q4..q14 columns
       holding question text in row 0 but ratings in row 1+.
    """
    if len(df) < 2:
        return None
    first = df.iloc[0]
    rest = df.iloc[1:]
    matches = 0
    seen = 0
    for col in df.columns:
        v = first[col]
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        seen += 1
        col_lc = str(col).strip().lower()
        v_str = str(v).strip()
        v_lc = v_str.lower()
        if col_lc and (col_lc == v_lc or col_lc in v_lc):
            matches += 1
            continue
        if _is_numeric_string(v_str):
            continue
        # Row 0 here is a non-numeric string; check whether row 1+ in
        # the same column looks numeric. If so, row 0 is the odd one out
        # and is almost certainly a label row.
        rest_col = rest[col].dropna().astype(str).head(30)
        if rest_col.empty:
            continue
        numeric_count = sum(_is_numeric_string(s) for s in rest_col)
        if numeric_count >= 0.7 * len(rest_col):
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


def _looks_uuid_like(col: dict[str, Any]) -> bool:
    """Heuristic: top values look like UUIDs / opaque hashes (>=30 chars,
    alphanumeric+dashes). Catches columns like ``user_data_ref_id`` whose
    values are 36-char UUIDs even when only a handful of distinct values
    appear (e.g. placeholder anonymous IDs)."""
    top = col.get("top_values") or []
    if not top:
        return False
    for item in top:
        v = str(item.get("value") or "")
        if len(v) < 30:
            return False
        compact = v.replace("-", "").replace("_", "")
        if not compact.isalnum():
            return False
    return True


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
    if _looks_uuid_like(col):
        # Opaque ID values - not analytically meaningful as a group, even
        # when only a few distinct values appear (placeholder users etc.).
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


def _role_sets(profile: dict[str, Any]) -> dict[str, set[str]]:
    """Same classification as `_synthesize_column_roles` but returned as
    plain sets per bucket so post-processors can ask "is X numeric?"
    cheaply without re-running the heuristic."""
    n_rows = int(profile.get("n_rows") or 0)
    out: dict[str, set[str]] = {
        "numeric": set(),
        "categorical": set(),
        "datetime": set(),
        "text": set(),
        "id_like": set(),
        "unknown": set(),
    }
    for col in profile.get("columns") or []:
        name = str(col.get("name"))
        out[_classify_column(col, n_rows)].add(name)
    return out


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


def _column_has_numeric_values(col: dict[str, Any]) -> bool:
    """True iff the column's actual values can plausibly be cast to a
    numeric dtype: either the dtype is already numeric, or the top
    sampled values from the profile are all numeric-coercible strings."""
    dtype = str(col.get("dtype") or "")
    if dtype.startswith(("int", "float", "Int", "Float")):
        return True
    top = col.get("top_values") or []
    if not top:
        return False
    return all(_is_numeric_string(str(item.get("value") or "")) for item in top)


def _harden_coerce_dtypes(
    sub_tasks: list[SubTaskSpec], dataset_profile: dict[str, Any]
) -> list[SubTaskSpec]:
    """Drop entries from a `prepare` task's `coerce_dtypes` whose target
    column cannot actually be cast to the requested type. The LLM
    frequently asks to cast a categorical text column (e.g.
    ``recommend = "likely"|"unlikely"``) to int64; with `errors: coerce`
    every value becomes NaN and the row is then dropped by
    `dropna_subset`, leaving the cleaned frame empty.

    The check uses the actual sampled values from the dataset profile
    so a "categorical" column whose values are numeric strings still
    keeps its coercion entry.
    """
    by_name: dict[str, dict[str, Any]] = {
        str(c.get("name")): c for c in dataset_profile.get("columns") or []
    }
    out: list[SubTaskSpec] = []
    for task in sub_tasks:
        if task.primitive != "prepare":
            out.append(task)
            continue
        params = dict(task.params)
        coerce = params.get("coerce_dtypes") or {}
        if not isinstance(coerce, dict) or not coerce:
            out.append(task)
            continue
        kept: dict[str, str] = {}
        for col, dtype in coerce.items():
            dtype_s = str(dtype)
            wants_numeric = dtype_s.startswith(("int", "float", "Int", "Float"))
            wants_datetime = dtype_s.startswith(("datetime", "M8"))
            col_profile = by_name.get(col)
            if col_profile is None:
                # Column does not exist in the dataset - drop the entry.
                continue
            if not (wants_numeric or wants_datetime):
                # Exotic dtype - leave the LLM's choice alone.
                kept[col] = dtype
                continue
            if wants_numeric and not _column_has_numeric_values(col_profile):
                continue
            # datetime targets: keep when the column already has a datetime
            # dtype or its top values look like ISO timestamps. The current
            # heuristic is permissive (we trust pd.to_datetime's parser);
            # a clearly-non-datetime column would be caught by prepare's
            # own validation.
            kept[col] = dtype
        params["coerce_dtypes"] = kept
        # Trim dropna_subset to the columns we actually coerce, otherwise
        # a now-untouched text column whose every cell is non-null still
        # triggers a row drop on a hypothetical NaN we never created.
        subset = params.get("dropna_subset")
        if isinstance(subset, list) and subset:
            params["dropna_subset"] = [c for c in subset if c in kept]
        out.append(
            SubTaskSpec(
                id=task.id,
                primitive=task.primitive,
                depends_on=list(task.depends_on),
                params=params,
            )
        )
    return out


# Per-primitive: which params must be a single numeric column / a single
# categorical (i.e. low-cardinality, not id-like, not free-text) column.
# When the LLM picks a column outside the right bucket, the task is
# dropped with a `_HARDENING_DROPS` marker the caller can surface to the
# user. Dropping is the right move for compare_groups & friends - leaving
# a wrong-shape task in a YAML the user is supposed to review only
# guarantees a runtime crash they then have to debug.
_NUMERIC_VALUE_PARAMS: dict[str, tuple[str, ...]] = {
    "compare_groups": ("value_column",),
    "pairwise_compare": ("value_column",),
    "group_ranking": ("value_column",),
    "trend_detection": ("value_column",),
    "forecast_arima": ("value_column",),
    "time_series_profile": ("value_column",),
    "detect_outliers": ("column",),
}

_CATEGORICAL_GROUP_PARAMS: dict[str, tuple[str, ...]] = {
    "compare_groups": ("group_column",),
    "pairwise_compare": ("group_column",),
    "group_ranking": ("group_column",),
    "profile_groups": ("group_column",),
    "trend_detection": ("group_by",),
    "keyword_themes": ("group_by",),
    "sentiment_classify": ("group_by",),
}


def _harden_role_columns(
    sub_tasks: list[SubTaskSpec], roles: dict[str, set[str]]
) -> tuple[list[SubTaskSpec], list[str]]:
    """Drop tasks whose value_column / group_column reference a column in
    the wrong role bucket (numeric column used as group, text used as
    value, ID column used as group, ...). Returns the trimmed task list
    and a list of human-readable drop reasons.

    The LLM sometimes ignores the column-roles guide and picks
    semantically wrong columns. Dropping the offending task at generation
    time is loud-yet-safe: the user can see what was cut from the YAML
    and add a corrected task by hand. The alternative (leave the bad
    task in) just defers the crash to ``digest run`` time.
    """
    numeric = roles["numeric"]
    categorical = roles["categorical"]
    drops: list[str] = []
    out: list[SubTaskSpec] = []
    for task in sub_tasks:
        bad_reason: str | None = None
        for key in _NUMERIC_VALUE_PARAMS.get(task.primitive, ()):
            col = task.params.get(key)
            if isinstance(col, str) and col not in numeric:
                bad_reason = (
                    f"{task.primitive}.{key} = {col!r} but {col!r} is not a "
                    "numeric column"
                )
                break
        if bad_reason is None:
            for key in _CATEGORICAL_GROUP_PARAMS.get(task.primitive, ()):
                col = task.params.get(key)
                if col is None:
                    continue
                if isinstance(col, str) and col not in categorical:
                    bad_reason = (
                        f"{task.primitive}.{key} = {col!r} but {col!r} is not "
                        "a low-cardinality categorical column"
                    )
                    break
        if bad_reason is not None:
            drops.append(f"dropped {task.id!r}: {bad_reason}")
            continue
        out.append(task)
    return out, drops


# ---------- main API ----------


def _build_profile_spec(
    generated: _GeneratedProfile,
    data_source: DataSource,
    name: str | None,
    *,
    header_label_row: int | None = None,
    dataset_profile: dict[str, Any] | None = None,
) -> tuple[ProfileSpec, list[str]]:
    """Build a `ProfileSpec` from the LLM output, applying the post-LLM
    safety nets and returning a list of human-readable hardening notes
    (e.g. "dropped 'compare_q16': value_column 'q16' is not numeric")
    so the CLI can surface them to the user.
    """
    raw = [
        SubTaskSpec(
            id=t.id,
            primitive=t.primitive,
            depends_on=list(t.depends_on),
            params=dict(t.params),
        )
        for t in generated.sub_tasks
    ]
    notes: list[str] = []
    sub_tasks = _harden_prepare_params(raw)
    if dataset_profile is not None:
        roles = _role_sets(dataset_profile)
        before_coerce = sub_tasks
        sub_tasks = _harden_coerce_dtypes(sub_tasks, dataset_profile)
        for before, after in zip(before_coerce, sub_tasks, strict=False):
            if before.primitive == "prepare":
                bc = before.params.get("coerce_dtypes") or {}
                ac = after.params.get("coerce_dtypes") or {}
                dropped = sorted(set(bc) - set(ac))
                if dropped:
                    notes.append(
                        f"prepare.{before.id}: removed coerce_dtypes for "
                        f"un-castable columns {dropped}"
                    )
        sub_tasks = _harden_numeric_features(sub_tasks, roles["numeric"])
        sub_tasks, drop_reasons = _harden_role_columns(sub_tasks, roles)
        notes.extend(drop_reasons)
    spec = ProfileSpec(
        name=name or generated.name,
        description=generated.description,
        data_source=_source_to_spec(data_source, header_label_row=header_label_row),
        seed=42,
        sub_tasks=sub_tasks,
        narrative=NarrativeSpec(),
    )
    return spec, notes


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
        spec, notes = _build_profile_spec(
            generated,
            data_source,
            name,
            header_label_row=label_row,
            dataset_profile=dataset_profile,
        )
    except ValidationError as e:
        raise GeneratorError(
            generated_payload=generated.model_dump_json(),
            validation_error=str(e),
        ) from e
    for note in notes:
        print(f"  ! {note}")
    return spec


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
