"""Tests for the profile generator (digest/generator.py)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from digest.data_sources.csv_source import CsvSource
from digest.generator import (
    GeneratorError,
    _build_prompt,
    _describe_primitives,
    _profile_dataset,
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
        with pytest.raises(GeneratorError, match="not_a_real_primitive"):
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
    when the column has NaN."""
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
                        "coerce_dtypes": {"year_creation": "int64"},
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
    assert prep.params["dropna_subset"] == ["year_creation"]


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
                        "coerce_dtypes": {"a": "int64"},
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
