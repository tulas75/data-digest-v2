"""Tests for digest/llm/narrative.py and digest/llm/narrative_sections.py."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from unittest.mock import MagicMock, patch

from digest.llm.client import count_tokens
from digest.llm.narrative import NarrativeResult, render_narrative
from digest.llm.narrative_sections import (
    _format_executive_user_prompt,
    _format_salient_user_prompt,
    is_narratable,
    salient_for_primitive,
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


# ---------- is_narratable / salient_for_primitive ----------


def test_prepare_is_not_narratable() -> None:
    assert is_narratable("prepare") is False
    assert salient_for_primitive("prepare", {"rows_after": 100}) is None


def test_unknown_primitive_returns_none() -> None:
    assert salient_for_primitive("does_not_exist", {}) is None


def test_descriptive_stats_salient_extracts_column_counts() -> None:
    findings = {
        "primitive": "descriptive_stats",
        "numeric": {
            "a": {"mean": 1.0, "std": 0.5, "min": 0, "max": 2, "n_missing": 3, "count": 10},
            "b": {"mean": 5.0, "std": 1.0, "min": 4, "max": 6, "n_missing": 0, "count": 13},
        },
        "categorical": {"region": {"n_unique": 3}},
    }
    out = salient_for_primitive("descriptive_stats", findings)
    assert out is not None
    assert out["n_numeric_columns"] == 2
    assert out["n_categorical_columns"] == 1
    assert out["highest_missing_column"]["column"] == "a"


def test_compare_groups_salient_picks_highest_and_lowest() -> None:
    findings = {
        "primitive": "compare_groups",
        "value_column": "score",
        "group_column": "region",
        "test_used": "kruskal",
        "statistic": 12.5,
        "p_value": 0.002,
        "significant": True,
        "alpha": 0.05,
        "groups": [
            {"name": "EU", "n": 20, "mean": 11.5, "std": 1.0, "median": 11.0},
            {"name": "US", "n": 20, "mean": 13.5, "std": 1.0, "median": 13.0},
        ],
    }
    out = salient_for_primitive("compare_groups", findings)
    assert out is not None
    assert out["highest"]["name"] == "US"
    assert out["lowest"]["name"] == "EU"
    assert out["significant"] is True


def test_correlate_salient_returns_top_pos_and_neg() -> None:
    findings = {
        "primitive": "correlate",
        "method": "pearson",
        "pairs": [
            {"col_a": "a", "col_b": "b", "r": 0.9, "n": 100},
            {"col_a": "a", "col_b": "c", "r": -0.7, "n": 100},
            {"col_a": "b", "col_b": "c", "r": 0.1, "n": 100},
        ],
    }
    out = salient_for_primitive("correlate", findings)
    assert out is not None
    assert out["top_positive"][0]["r"] == 0.9
    assert out["top_negative"][0]["r"] == -0.7


# ---------- prompt budgets (AC-3) ----------


def test_section_prompt_under_token_budget(tmp_path: Path) -> None:
    _, results = _real_results(tmp_path)
    for tid, output in results.items():
        primitive = output.findings.primitive
        salient = salient_for_primitive(primitive, output.findings.model_dump(mode="json"))
        if salient is None:
            continue
        user = _format_salient_user_prompt(tid, primitive, salient)
        assert count_tokens(user) < 1500


def test_executive_prompt_under_token_budget() -> None:
    sections = {
        "stats": "First section paragraph with some content. " * 5,
        "corr": "Second section paragraph. " * 5,
        "compare": "Third section paragraph. " * 5,
        "trend": "Fourth section paragraph. " * 5,
    }
    user = _format_executive_user_prompt("test-profile", "Test description.", sections)
    assert count_tokens(user) < 1500


# ---------- render_narrative end-to-end ----------


def test_render_narrative_returns_narrative_result(tmp_path: Path) -> None:
    spec, results = _real_results(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("Section text. With **42** in it.")
        out = render_narrative(spec, results)
    assert isinstance(out, NarrativeResult)
    assert out.executive  # exec call happened
    # `prep` is non-narratable so it's omitted; stats and corr produce sections.
    assert "stats" in out.sections
    assert "corr" in out.sections
    assert "prep" not in out.sections


def test_render_narrative_call_count_equals_sections_plus_executive(
    tmp_path: Path,
) -> None:
    spec, results = _real_results(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("OK.")
        render_narrative(spec, results)
    # stats + corr → 2 sections + 1 executive = 3
    assert comp.call_count == 3


def test_render_narrative_zero_calls_when_no_narratable_tasks() -> None:
    """A profile with only `prepare` produces no narrative calls."""
    spec = ProfileSpec.model_validate(
        {
            "name": "empty-narratable",
            "data_source": {"type": "csv", "path": "/tmp/none.csv"},
            "sub_tasks": [{"id": "prep", "primitive": "prepare"}],
        }
    )
    results: RunResults = OrderedDict()
    with patch("digest.llm.client.litellm.completion") as comp:
        out = render_narrative(spec, results)
    assert comp.call_count == 0
    assert out.executive == ""
    assert out.sections == {}


def test_render_narrative_section_failure_does_not_abort_run(tmp_path: Path) -> None:
    """One bad section call is swallowed; other sections + exec still produced."""
    spec, results = _real_results(tmp_path)

    call_idx = {"n": 0}

    def side_effect(*args: object, **kwargs: object) -> MagicMock:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            raise RuntimeError("transient LLM failure")
        return _fake_response("Recovered text.")

    with patch("digest.llm.client.litellm.completion", side_effect=side_effect):
        out = render_narrative(spec, results)
    # First section failed → skipped; second + exec succeed.
    assert len(out.sections) == 1
    assert out.executive  # exec still ran


def test_render_narrative_honors_custom_model(tmp_path: Path) -> None:
    spec, results = _real_results(tmp_path)
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("OK.")
        render_narrative(spec, results, model="gpt-4o-mini")
    for call in comp.call_args_list:
        assert call.kwargs["model"] == "gpt-4o-mini"
