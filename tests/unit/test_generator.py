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


def test_describe_primitives_lists_all_eight() -> None:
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
    ):
        assert name in text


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
