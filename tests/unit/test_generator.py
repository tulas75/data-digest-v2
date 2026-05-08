"""Tests for the profile generator (digest/generator.py)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from digest.data_sources.csv_source import CsvSource
from digest.generator import (
    _KNOWN_PRIMITIVES,
    _build_prompt,
    _describe_primitives,
    _profile_dataset,
    _synthesize_column_roles,
    generate_profile_yaml,
    propose_profile,
)
from digest.llm.client import count_tokens
from digest.spec import CsvSourceSpec, ProfileSpec, load_profile_spec


def _fake_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _valid_generated_payload() -> str:
    return json.dumps(
        {
            "name": "generated_overview",
            "description": "An overview of the dataset.",
            "sub_tasks": [
                {
                    "id": "prep",
                    "primitive": "prepare",
                    "depends_on": [],
                    "params": {"dropna": True},
                },
                {
                    "id": "stats",
                    "primitive": "descriptive_stats",
                    "depends_on": ["prep"],
                    "params": {},
                },
            ],
        }
    )


def _csv_source(tmp_path: Path) -> CsvSource:
    csv = tmp_path / "data.csv"
    csv.write_text(
        "value,score,region\n"
        + "\n".join(f"{i * 0.5},{i + 10},EU" for i in range(20))
        + "\n"
        + "\n".join(f"{i * 0.5 + 1},{i + 12},US" for i in range(20))
        + "\n"
    )
    return CsvSource(path=csv)


# ---------- _profile_dataset ----------


def test_profile_dataset_top_level_fields() -> None:
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    profile = _profile_dataset(df)
    assert profile["n_rows"] == 3
    assert profile["n_columns"] == 2
    assert {c["name"] for c in profile["columns"]} == {"a", "b"}


def test_profile_dataset_numeric_column_has_min_max_mean() -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    profile = _profile_dataset(df)
    col = next(c for c in profile["columns"] if c["name"] == "a")
    assert col["dtype"].startswith(("int", "float"))
    assert col["min"] == 1.0
    assert col["max"] == 3.0
    assert col["mean"] == 2.0


def test_profile_dataset_categorical_column_has_top_values() -> None:
    df = pd.DataFrame({"region": ["EU"] * 5 + ["US"] * 3 + ["APAC"] * 2})
    profile = _profile_dataset(df)
    col = profile["columns"][0]
    assert "top_values" in col
    assert col["top_values"][0]["value"] == "EU"


def test_profile_dataset_datetime_column_has_range() -> None:
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=10, freq="D")})
    profile = _profile_dataset(df)
    col = profile["columns"][0]
    assert "min_ts" in col
    assert "max_ts" in col


def test_profile_dataset_counts_missing() -> None:
    df = pd.DataFrame({"a": [1, None, 3, None]})
    profile = _profile_dataset(df)
    col = profile["columns"][0]
    assert col["n_missing"] == 2
    assert col["n_unique"] == 2


# ---------- _describe_primitives ----------


def test_describe_primitives_lists_all_15() -> None:
    text = _describe_primitives()
    for name in (
        "prepare",
        "descriptive_stats",
        "correlate",
        "compare_groups",
        "segment_kmeans",
        "detect_outliers",
        "forecast_arima",
        "profile_groups",
        "trend_detection",
        "time_series_profile",
        "composite_index",
        "pairwise_compare",
        "group_ranking",
        "keyword_themes",
        "sentiment_classify",
    ):
        assert name in text


def test_describe_primitives_warns_about_coerce_dtypes_pairing() -> None:
    """The prompt should tell the LLM to pair `coerce_dtypes` with
    `errors: coerce` and `dropna: true`. Without that, casts on
    NaN-containing columns crash at run time."""
    text = _describe_primitives()
    assert "coerce_dtypes" in text
    assert 'errors: "coerce"' in text or "errors: \"coerce\"" in text
    assert "dropna: true" in text or "dropna_subset" in text


def test_describe_primitives_uses_use_when_pattern() -> None:
    """Every primitive row should explain WHEN to pick it ('use ...' phrase).
    Small models pick wrong primitives without this hint."""
    text = _describe_primitives()
    for line in text.splitlines():
        if not line.startswith("- "):
            continue
        # The pattern is 'use <when|after|...> ...' so any 'use ' near the
        # start counts. Allow case-insensitive match.
        assert " use " in line.lower(), f"missing 'use' guidance in: {line[:120]}"


def test_describe_primitives_carries_example_params_per_entry() -> None:
    """Every primitive entry should be followed by a `params example:` line
    showing the expected JSON shape - small models reliably copy from
    seen examples."""
    text = _describe_primitives()
    primitive_lines = [line for line in text.splitlines() if line.startswith("- ")]
    example_lines = [line for line in text.splitlines() if "params example:" in line]
    assert len(example_lines) == len(primitive_lines), (
        f"expected one 'params example:' per primitive; got "
        f"{len(example_lines)} examples for {len(primitive_lines)} primitives"
    )


def test_known_primitives_literal_matches_registry() -> None:
    """Drift guard: the Literal in `_GeneratedSubTask.primitive` must match
    the set of registered primitives. Adding a new primitive without
    updating the schema would silently let the LLM propose it but fail
    schema validation."""
    from digest.primitives.base import _import_all, all_primitives

    _import_all()
    registry_names = set(all_primitives().keys())
    literal_names = set(_KNOWN_PRIMITIVES)
    assert literal_names == registry_names, (
        f"Literal/registry drift. Only in Literal: {literal_names - registry_names}. "
        f"Only in registry: {registry_names - literal_names}."
    )


# ---------- _build_prompt ----------


def test_build_prompt_includes_intent_and_dataset_and_primitives(tmp_path: Path) -> None:
    src = _csv_source(tmp_path)
    profile = _profile_dataset(src.load())
    system, user = _build_prompt(profile, intent="find regional differences")
    assert system  # non-empty
    assert "find regional differences" in user
    assert "value" in user  # column name from dataset
    assert "descriptive_stats" in user  # primitive name


def test_build_prompt_handles_no_intent(tmp_path: Path) -> None:
    src = _csv_source(tmp_path)
    profile = _profile_dataset(src.load())
    _, user = _build_prompt(profile, intent=None)
    assert "(none" in user.lower() or "default" in user.lower()


def test_build_prompt_under_token_budget(tmp_path: Path) -> None:
    src = _csv_source(tmp_path)
    profile = _profile_dataset(src.load())
    system, user = _build_prompt(profile, intent="cluster customers by spending")
    # AC-3: each prompt ≤ 1500 tokens
    assert count_tokens(system) < 1500
    assert count_tokens(user) < 1500


def test_build_prompt_includes_column_roles_block(tmp_path: Path) -> None:
    """The role guide is the LLM's primary 'which column for which param'
    hint. It must appear in every user prompt and contain at least the
    headers."""
    src = _csv_source(tmp_path)
    profile = _profile_dataset(src.load())
    _, user = _build_prompt(profile, intent="anything")
    assert "Column roles" in user
    assert "Numeric" in user
    assert "Datetime" in user


def test_few_shot_examples_present_in_system_prompt(tmp_path: Path) -> None:
    """Few-shot examples are baked into the system prompt so the LLM
    sees concrete shape before it picks primitives."""
    src = _csv_source(tmp_path)
    profile = _profile_dataset(src.load())
    system, _ = _build_prompt(profile, intent=None)
    assert "Example A" in system
    assert "Example B" in system
    # The examples should reference real primitives.
    assert "compare_groups" in system
    assert "forecast_arima" in system


# ---------- _synthesize_column_roles ----------


def test_synthesize_column_roles_classifies_known_shapes() -> None:
    """Hand-crafted profile with one column per role: each lands in the
    matching bucket."""
    profile = {
        "n_rows": 100,
        "n_columns": 6,
        "columns": [
            {"name": "score", "dtype": "int64", "n_unique": 5, "n_missing": 0,
             "min": 1.0, "max": 5.0, "mean": 3.0},
            {"name": "amount", "dtype": "float64", "n_unique": 87, "n_missing": 0,
             "min": 0.0, "max": 1000.0, "mean": 500.0},
            {"name": "region", "dtype": "object", "n_unique": 6, "n_missing": 0,
             "top_values": [{"value": "EU", "count": 30}]},
            {"name": "created_at", "dtype": "datetime64[ns]", "n_unique": 95,
             "n_missing": 0, "min_ts": "2024-01-01", "max_ts": "2024-12-31"},
            {"name": "comments", "dtype": "object", "n_unique": 96, "n_missing": 0,
             "top_values": [
                 {"value": "great course but session too long", "count": 1},
                 {"value": "really useful for our team", "count": 1},
             ]},
            {"name": "user_id", "dtype": "object", "n_unique": 100, "n_missing": 0,
             "top_values": [{"value": "u-0001", "count": 1}]},
        ],
    }
    text = _synthesize_column_roles(profile)
    # Numeric columns visible.
    assert "score" in text
    assert "amount" in text
    # Categorical columns get a level count.
    assert "region (6 levels)" in text
    # Datetime gets a range hint.
    assert "created_at" in text and "2024-01-01" in text
    # Free-text column lands in the text bucket (high cardinality + long values).
    assert "comments" in text
    # ID-like column lands in the skip bucket.
    assert "user_id" in text


def test_synthesize_column_roles_handles_empty_profile() -> None:
    text = _synthesize_column_roles({"n_rows": 0, "n_columns": 0, "columns": []})
    assert "Column roles" in text
    assert "(none in this dataset)" in text


def test_synthesize_column_roles_flags_low_cardinality_uuid_column_as_id() -> None:
    """Edge case: a column with only 2 unique values but those values are
    UUIDs / opaque hashes is NOT a meaningful group_column. The shape of
    the values overrides the cardinality heuristic so the LLM does not
    pick it as a categorical group."""
    profile = {
        "n_rows": 600,
        "n_columns": 2,
        "columns": [
            {
                "name": "user_data_ref_id",
                "dtype": "object",
                "n_unique": 2,
                "n_missing": 0,
                "top_values": [
                    {"value": "8ee53e82-89c7-436d-b3d1-856ce9128a61", "count": 500},
                    {"value": "a4520fde-cb8a-4ee2-9120-7c84d2f10cdf", "count": 100},
                ],
            },
            {
                "name": "score",
                "dtype": "int64",
                "n_unique": 5,
                "n_missing": 0,
                "min": 1.0,
                "max": 5.0,
                "mean": 3.0,
            },
        ],
    }
    text = _synthesize_column_roles(profile)
    # Should land in the ID-like bucket, not in categorical.
    assert "user_data_ref_id" in text
    # Crude position check: name should appear under 'ID-like' line.
    id_line = next(line for line in text.splitlines() if "ID-like" in line)
    cat_line = next(
        line for line in text.splitlines() if "Low-cardinality categorical" in line
    )
    assert "user_data_ref_id" in id_line
    assert "user_data_ref_id" not in cat_line


# ---------- propose_profile ----------


def test_propose_profile_returns_runnable_spec(tmp_path: Path) -> None:
    src = _csv_source(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(_valid_generated_payload())
        spec = propose_profile(src)
    assert isinstance(spec, ProfileSpec)
    assert spec.name == "generated_overview"
    assert isinstance(spec.data_source, CsvSourceSpec)
    assert [t.id for t in spec.sub_tasks] == ["prep", "stats"]


def test_propose_profile_uses_glue_model_by_default(tmp_path: Path) -> None:
    from digest.llm.client import GLUE_DEFAULT_MODEL

    src = _csv_source(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(_valid_generated_payload())
        propose_profile(src)
    assert comp.call_args.kwargs["model"] == GLUE_DEFAULT_MODEL


def test_propose_profile_honors_custom_glue_model(tmp_path: Path) -> None:
    src = _csv_source(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(_valid_generated_payload())
        propose_profile(src, glue_model="openai/some-other.gguf")
    assert comp.call_args.kwargs["model"] == "openai/some-other.gguf"


def test_propose_profile_uses_explicit_name_override(tmp_path: Path) -> None:
    src = _csv_source(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(_valid_generated_payload())
        spec = propose_profile(src, name="my_override")
    assert spec.name == "my_override"


def test_propose_profile_raises_on_invalid_primitive_name(tmp_path: Path) -> None:
    """The schema constrains `primitive` to a Literal of registered names.
    A typo / hallucinated primitive triggers complete_structured's retry
    path; if the model fails twice it raises LLMValidationError, which is
    the right loud failure for an unrecoverable LLM mistake."""
    from digest.llm.client import LLMValidationError

    bad_payload = json.dumps(
        {
            "name": "bad",
            "description": "x",
            "sub_tasks": [
                {"id": "a", "primitive": "not_a_real_primitive", "depends_on": [], "params": {}}
            ],
        }
    )
    src = _csv_source(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(bad_payload)
        with pytest.raises(LLMValidationError, match="not_a_real_primitive"):
            propose_profile(src)


def test_propose_profile_includes_intent_in_prompt(tmp_path: Path) -> None:
    src = _csv_source(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(_valid_generated_payload())
        propose_profile(src, intent="hunt for outliers")
    msgs = comp.call_args.kwargs["messages"]
    user_text = next(m["content"] for m in msgs if m["role"] == "user")
    assert "hunt for outliers" in user_text


# ---------- generate_profile_yaml ----------


def test_generate_profile_yaml_round_trips(tmp_path: Path) -> None:
    src = _csv_source(tmp_path)
    out = tmp_path / "profile.yaml"
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(_valid_generated_payload())
        path = generate_profile_yaml(src, out)
    assert path == out
    assert out.exists()
    spec = load_profile_spec(out)
    assert spec.name == "generated_overview"


# ---------- prepare safety net ----------


def _generated_with_int_coercion() -> str:
    """LLM output that asks for int coercion but forgets `errors: coerce`
    and `dropna_subset`. Without the safety net this crashes at run time
    when the column has NaN. The target column (`score`) is real in the
    `_csv_source` fixture so the coerce_dtypes filter keeps it."""
    return json.dumps(
        {
            "name": "g",
            "description": "d",
            "sub_tasks": [
                {
                    "id": "prep",
                    "primitive": "prepare",
                    "depends_on": [],
                    "params": {
                        "dropna": False,
                        "drop_columns": [],
                        "coerce_dtypes": {"score": "int64"},
                    },
                }
            ],
        }
    )


def test_propose_profile_hardens_prepare_against_nan_int_cast(tmp_path: Path) -> None:
    """The generator post-processes prepare params: when coerce_dtypes is
    non-empty and `errors`/`dropna_subset` aren't set, force the safe
    defaults so the spec actually runs."""
    src = _csv_source(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(_generated_with_int_coercion())
        spec = propose_profile(src)
    prep = next(t for t in spec.sub_tasks if t.id == "prep")
    assert prep.params["errors"] == "coerce"
    assert prep.params["dropna"] is True
    assert prep.params["dropna_subset"] == ["score"]


def test_propose_profile_safety_net_overrides_explicit_dropna_false(
    tmp_path: Path,
) -> None:
    """Even when the LLM explicitly says dropna=False, the safety net
    flips it because keeping NaN rows alongside an int cast would crash.
    Users wanting strict behaviour should edit the generated YAML."""
    payload = json.dumps(
        {
            "name": "g",
            "description": "d",
            "sub_tasks": [
                {
                    "id": "prep",
                    "primitive": "prepare",
                    "depends_on": [],
                    "params": {
                        "dropna": False,
                        "drop_columns": [],
                        "coerce_dtypes": {"value": "int64"},
                        "errors": "raise",
                    },
                }
            ],
        }
    )
    src = _csv_source(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        spec = propose_profile(src)
    prep = next(t for t in spec.sub_tasks if t.id == "prep")
    assert prep.params["errors"] == "coerce"
    assert prep.params["dropna"] is True


def test_propose_profile_skips_safety_net_when_no_coercion(tmp_path: Path) -> None:
    """No coerce_dtypes means no auto-set; otherwise the generator would
    inject `dropna: true` even when the user wanted the raw frame."""
    src = _csv_source(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(_valid_generated_payload())
        spec = propose_profile(src)
    prep = next(t for t in spec.sub_tasks if t.id == "prep")
    # Original payload sets dropna=True but no coerce_dtypes; nothing to add.
    assert prep.params.get("errors") is None or prep.params.get("errors") == "raise"


def _csv_with_text_categorical(tmp_path: Path) -> CsvSource:
    """Survey-shaped CSV: q1 numeric, q2 numeric, region categorical (3
    levels), recommend categorical text (4 levels of NPS-like values)."""
    csv = tmp_path / "survey.csv"
    rows = []
    rec_levels = ["likely", "neutral", "unlikely", "very_unlikely"]
    for i in range(40):
        rows.append(
            f"{(i % 5) + 1},{(i % 4) + 1},EU,{rec_levels[i % 4]}"
        )
    csv.write_text("q1,q2,region,recommend\n" + "\n".join(rows) + "\n")
    return CsvSource(path=csv)


def test_propose_profile_filters_categorical_from_coerce_dtypes(
    tmp_path: Path,
) -> None:
    """LLM picks a categorical text column for coerce_dtypes int64. With
    `errors: coerce` every value would NaN, then `dropna_subset` would
    drop every row. The generator drops the bogus coerce entry instead."""
    payload = json.dumps(
        {
            "name": "g",
            "description": "d",
            "sub_tasks": [
                {
                    "id": "prep",
                    "primitive": "prepare",
                    "depends_on": [],
                    "params": {
                        "dropna": True,
                        "coerce_dtypes": {
                            "q1": "int64",
                            "q2": "int64",
                            "recommend": "int64",  # text categorical -> drop
                        },
                        "dropna_subset": ["q1", "q2", "recommend"],
                    },
                }
            ],
        }
    )
    src = _csv_with_text_categorical(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        spec = propose_profile(src)
    prep = next(t for t in spec.sub_tasks if t.id == "prep")
    assert "recommend" not in prep.params["coerce_dtypes"]
    assert "q1" in prep.params["coerce_dtypes"]
    assert "q2" in prep.params["coerce_dtypes"]
    # dropna_subset is also trimmed so the cleaned frame retains rows even
    # though `recommend` has text values.
    assert "recommend" not in prep.params["dropna_subset"]


def test_propose_profile_drops_compare_groups_with_text_value_column(
    tmp_path: Path,
) -> None:
    """LLM picks a text/categorical column as `value_column` for
    compare_groups - that column is not numeric so the test cannot run.
    The generator drops the task entirely so the user sees a clean YAML
    without the bogus comparison."""
    payload = json.dumps(
        {
            "name": "g",
            "description": "d",
            "sub_tasks": [
                {
                    "id": "prep",
                    "primitive": "prepare",
                    "depends_on": [],
                    "params": {"dropna": True},
                },
                {
                    "id": "bad_compare",
                    "primitive": "compare_groups",
                    "depends_on": ["prep"],
                    "params": {
                        "value_column": "recommend",  # text - bad
                        "group_column": "region",
                        "test": "kruskal",
                    },
                },
                {
                    "id": "good_compare",
                    "primitive": "compare_groups",
                    "depends_on": ["prep"],
                    "params": {
                        "value_column": "q1",
                        "group_column": "region",
                        "test": "kruskal",
                    },
                },
            ],
        }
    )
    src = _csv_with_text_categorical(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        spec = propose_profile(src)
    task_ids = [t.id for t in spec.sub_tasks]
    assert "bad_compare" not in task_ids
    assert "good_compare" in task_ids


def test_propose_profile_drops_compare_groups_with_id_like_group_column(
    tmp_path: Path,
) -> None:
    """LLM picks an ID-like column (one unique value per row) as
    `group_column`. With ~1 unique value per row, kruskal would crash on
    degenerate input. The generator drops the task."""
    csv = tmp_path / "events.csv"
    rows = [f"u-{i:04d},{(i % 5) + 1},EU" for i in range(60)]
    csv.write_text("user_id,score,region\n" + "\n".join(rows) + "\n")
    src = CsvSource(path=csv)

    payload = json.dumps(
        {
            "name": "g",
            "description": "d",
            "sub_tasks": [
                {
                    "id": "prep",
                    "primitive": "prepare",
                    "depends_on": [],
                    "params": {"dropna": True},
                },
                {
                    "id": "bad_compare",
                    "primitive": "compare_groups",
                    "depends_on": ["prep"],
                    "params": {
                        "value_column": "score",
                        "group_column": "user_id",  # id-like - bad
                        "test": "kruskal",
                    },
                },
            ],
        }
    )
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        spec = propose_profile(src)
    assert "bad_compare" not in [t.id for t in spec.sub_tasks]


def test_detect_label_row_via_type_mismatch(tmp_path: Path) -> None:
    """Heuristic should detect a label row when q-named columns hold
    question-text strings in row 0 but ratings in row 1+, even when only
    a few cells echo their column header."""
    csv = tmp_path / "feedback.csv"
    rows = [f"u-{i},{(i % 4) + 1},{(i % 4) + 1}" for i in range(60)]
    csv.write_text(
        "id,q4,q5\n"
        "id,Quanto sei soddisfatto/a?,Adeguatezza materiali?\n"
        + "\n".join(rows)
        + "\n"
    )
    from digest.spec import CsvSourceSpec

    src = CsvSource(path=csv)
    payload = json.dumps(
        {
            "name": "g",
            "description": "d",
            "sub_tasks": [
                {"id": "prep", "primitive": "prepare", "depends_on": [],
                 "params": {"dropna": True}},
            ],
        }
    )
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        spec = propose_profile(src)
    assert isinstance(spec.data_source, CsvSourceSpec)
    assert spec.data_source.header_label_row == 0


# ---------- label row detection ----------


def _csv_with_label_row(tmp_path: Path) -> CsvSource:
    csv = tmp_path / "feedback.csv"
    csv.write_text(
        "id,q4,q5\n"
        "id,Quanto sei soddisfatto/a?,Adeguatezza materiali?\n"
        + "\n".join(f"00{i},{(i % 4) + 1},{(i % 4) + 1}" for i in range(20))
        + "\n"
    )
    return CsvSource(path=csv)


def test_propose_profile_auto_detects_csv_label_row(tmp_path: Path) -> None:
    """Legacy survey CSVs ship a question-text row in row 0. The generator
    should detect it and set `header_label_row: 0` on the data source so
    the row never reaches primitives as data and its labels surface as
    tooltips."""
    from digest.spec import CsvSourceSpec

    src = _csv_with_label_row(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(_valid_generated_payload())
        spec = propose_profile(src)
    assert isinstance(spec.data_source, CsvSourceSpec)
    assert spec.data_source.header_label_row == 0


def test_propose_profile_filters_non_numeric_features(tmp_path: Path) -> None:
    """The LLM sometimes picks a categorical column for a primitive that
    requires numeric features (group_ranking, segment_kmeans, etc.). The
    generator filters those out using the dataset profile so the spec
    actually runs."""
    payload = json.dumps(
        {
            "name": "g",
            "description": "d",
            "sub_tasks": [
                {
                    "id": "rank",
                    "primitive": "group_ranking",
                    "depends_on": [],
                    "params": {
                        "value_column": "value",
                        "group_column": "region",
                        "feature_columns": ["score", "region"],  # region is categorical
                    },
                },
                {
                    "id": "kmeans",
                    "primitive": "segment_kmeans",
                    "depends_on": [],
                    "params": {
                        "features": ["score", "region"],
                        "k": 2,
                    },
                },
            ],
        }
    )
    src = _csv_source(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        spec = propose_profile(src)
    rank = next(t for t in spec.sub_tasks if t.id == "rank")
    kmeans = next(t for t in spec.sub_tasks if t.id == "kmeans")
    assert rank.params["feature_columns"] == ["score"]
    assert kmeans.params["features"] == ["score"]


def test_propose_profile_does_not_invent_label_row_for_clean_csv(
    tmp_path: Path,
) -> None:
    src = _csv_source(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(_valid_generated_payload())
        spec = propose_profile(src)
    from digest.spec import CsvSourceSpec

    assert isinstance(spec.data_source, CsvSourceSpec)
    assert spec.data_source.header_label_row is None
