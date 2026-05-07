"""Tests for digest/llm/narrative.py."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from unittest.mock import MagicMock, patch

from digest.llm.client import count_tokens
from digest.llm.narrative import (
    _build_prompt,
    _findings_to_prompt_payload,
    _trim_lists,
    render_narrative,
)
from digest.orchestrator import RunResults, run_profile
from digest.spec import ProfileSpec


def _fake_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _real_results(tmp_path: Path) -> tuple[ProfileSpec, RunResults]:
    csv = tmp_path / "data.csv"
    csv.write_text(
        "value,score,region\n"
        + "\n".join(f"{i * 0.5},{i + 10},EU" for i in range(20))
        + "\n"
        + "\n".join(f"{i * 0.5 + 1},{i + 12},US" for i in range(20))
        + "\n"
    )
    spec = ProfileSpec.model_validate(
        {
            "name": "narrative-fixture",
            "description": "Tiny dataset for narrative prompt tests.",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [
                {"id": "prep", "primitive": "prepare", "params": {"dropna": True}},
                {"id": "stats", "primitive": "descriptive_stats", "depends_on": ["prep"]},
                {"id": "corr", "primitive": "correlate", "depends_on": ["prep"]},
            ],
        }
    )
    results = run_profile(spec, tmp_path / "run0")
    return spec, results


# ---------- _trim_lists ----------


def test_trim_lists_caps_long_lists() -> None:
    deep = {"a": list(range(50)), "b": {"c": list(range(50))}}
    trimmed = _trim_lists(deep, cap=10)
    assert len(trimmed["a"]) == 10
    assert len(trimmed["b"]["c"]) == 10


def test_trim_lists_preserves_short_lists() -> None:
    deep = {"a": [1, 2, 3]}
    assert _trim_lists(deep, cap=10) == deep


# ---------- _build_prompt + _findings_to_prompt_payload ----------


def test_build_prompt_includes_profile_name_and_description(tmp_path: Path) -> None:
    spec, results = _real_results(tmp_path)
    system, user = _build_prompt(spec, results)
    assert "narrative-fixture" in user
    assert "Tiny dataset" in user
    assert system  # non-empty


def test_build_prompt_under_token_budget(tmp_path: Path) -> None:
    spec, results = _real_results(tmp_path)
    system, user = _build_prompt(spec, results)
    # AC-3: each prompt ≤ 1500 tokens
    assert count_tokens(system) < 1500
    assert count_tokens(user) < 1500


def test_findings_payload_keys_match_task_ids(tmp_path: Path) -> None:
    _, results = _real_results(tmp_path)
    payload = _findings_to_prompt_payload(results)
    assert set(payload) == set(results)


# ---------- render_narrative ----------


def test_render_narrative_returns_assistant_text(tmp_path: Path) -> None:
    spec, results = _real_results(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("First paragraph.\n\nSecond paragraph.")
        out = render_narrative(spec, results)
    assert "First paragraph." in out
    assert "Second paragraph." in out


def test_render_narrative_uses_narrative_model_by_default(tmp_path: Path) -> None:
    from digest.llm.client import NARRATIVE_DEFAULT_MODEL

    spec, results = _real_results(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("OK.")
        render_narrative(spec, results)
    assert comp.call_args.kwargs["model"] == NARRATIVE_DEFAULT_MODEL


def test_render_narrative_honors_custom_model(tmp_path: Path) -> None:
    spec, results = _real_results(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("OK.")
        render_narrative(spec, results, model="gpt-4o-mini")
    assert comp.call_args.kwargs["model"] == "gpt-4o-mini"


def test_render_narrative_empty_results_still_runs() -> None:
    spec = ProfileSpec.model_validate(
        {
            "name": "empty",
            "data_source": {"type": "csv", "path": "/tmp/none.csv"},
            "sub_tasks": [{"id": "stats", "primitive": "descriptive_stats"}],
        }
    )
    results: RunResults = OrderedDict()
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("Nothing to report.")
        out = render_narrative(spec, results)
    assert out == "Nothing to report."
