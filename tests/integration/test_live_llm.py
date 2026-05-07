"""Live LLM smoke test (AC-2, AC-3, AC-4 verification).

Skipped unless `DIGEST_LIVE_LLM=1`. Exercises the actual deployed targets:
- glue model: local llama.cpp serving Qwen3.5-9B-Q4_K_M (`OPENAI_API_BASE`).
- narrative model: `deepseek/deepseek-chat` (`DEEPSEEK_API_KEY`).

Run:
    DIGEST_LIVE_LLM=1 uv run pytest tests/integration/test_live_llm.py -v -s

The `-s` flag is recommended so token-usage prints are visible.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import BaseModel

from digest.data_sources.csv_source import CsvSource
from digest.generator import propose_profile
from digest.llm.client import complete_structured
from digest.llm.glue import classify
from digest.llm.narrative import render_narrative
from digest.llm.narrative_sections import (
    _format_executive_user_prompt,
    _format_salient_user_prompt,
    salient_for_primitive,
)
from digest.orchestrator import run_profile
from digest.spec import ProfileSpec, load_profile_spec

pytestmark = pytest.mark.skipif(
    os.getenv("DIGEST_LIVE_LLM") != "1",
    reason="Set DIGEST_LIVE_LLM=1 (and ensure llama-server + DEEPSEEK_API_KEY are configured) to run.",
)


# ---------- live glue (local llama.cpp) ----------


class _SimpleAnswer(BaseModel):
    answer: int
    note: str


def test_live_glue_complete_structured() -> None:
    out = complete_structured(
        system="You output JSON matching the schema. No prose.",
        user="What is 2 + 2? Provide the answer with a one-line note.",
        schema=_SimpleAnswer,
    )
    assert isinstance(out, _SimpleAnswer)
    assert isinstance(out.answer, int)


def test_live_glue_classify() -> None:
    pick = classify(
        "$1.5M annual revenue",
        ["small", "medium", "large", "enterprise"],
        description="Company revenue size",
    )
    assert pick in {"small", "medium", "large", "enterprise"}


# ---------- live narrative (DeepSeek) ----------


def _real_results(tmp_path: Path) -> tuple[ProfileSpec, Any]:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "value": rng.normal(0, 1, 30),
            "score": rng.normal(10, 2, 30),
            "region": ["EU"] * 10 + ["US"] * 10 + ["APAC"] * 10,
        }
    )
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)
    spec = ProfileSpec.model_validate(
        {
            "name": "live-llm-fixture",
            "description": "Live LLM smoke test data.",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [
                {"id": "prep", "primitive": "prepare", "params": {"dropna": True}},
                {"id": "stats", "primitive": "descriptive_stats", "depends_on": ["prep"]},
                {"id": "corr", "primitive": "correlate", "depends_on": ["prep"]},
            ],
        }
    )
    results = run_profile(spec, tmp_path / "_run0")
    return spec, results


def test_live_narrative_returns_paragraphs(tmp_path: Path) -> None:
    spec, results = _real_results(tmp_path)
    out = render_narrative(spec, results)
    print(f"\n--- executive ---\n{out.executive}\n--- end ---")
    for tid, text in out.sections.items():
        print(f"\n--- section[{tid}] ---\n{text}\n--- end ---")
    assert out.executive.strip()
    assert out.sections, "expected at least one per-section narrative"
    # No headings or bullet lists; light bold (**...**) is allowed.
    assert "##" not in out.executive
    assert "* " not in out.executive


def test_live_narrative_prompt_within_budget(tmp_path: Path) -> None:
    """AC-3: every prompt < 1.5K tokens (per-section + executive)."""
    from digest.llm.client import count_tokens

    spec, results = _real_results(tmp_path)
    section_paragraphs: dict[str, str] = {}
    for tid, output in results.items():
        primitive = output.findings.primitive
        salient = salient_for_primitive(primitive, output.findings.model_dump(mode="json"))
        if salient is None:
            continue
        user = _format_salient_user_prompt(tid, primitive, salient)
        tokens = count_tokens(user)
        print(f"[section/{tid}] user tokens: {tokens}")
        assert tokens < 1500
        section_paragraphs[tid] = "stub paragraph for budget test"

    exec_user = _format_executive_user_prompt(spec.name, spec.description, section_paragraphs)
    exec_tokens = count_tokens(exec_user)
    print(f"[executive] user tokens: {exec_tokens}")
    assert exec_tokens < 1500


# ---------- live full pipeline ----------


def test_live_full_run_with_narrative(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "value": rng.normal(0, 1, 30),
            "score": rng.normal(10, 2, 30),
        }
    )
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)

    yaml_path = tmp_path / "profile.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "name": "live-end-to-end",
                "description": "Live LLM end-to-end smoke.",
                "data_source": {"type": "csv", "path": str(csv)},
                "sub_tasks": [
                    {"id": "prep", "primitive": "prepare", "params": {"dropna": True}},
                    {
                        "id": "stats",
                        "primitive": "descriptive_stats",
                        "depends_on": ["prep"],
                    },
                ],
                "narrative": {"enabled": True},
            }
        )
    )

    spec = load_profile_spec(yaml_path)
    out = tmp_path / "run"
    run_profile(spec, out)

    html = (out / "report.html").read_text(encoding="utf-8")
    assert ">Summary<" in html
    # narrative should produce at least one paragraph block
    assert "<p>" in html.split('class="narrative"', 1)[1]


# ---------- live profile generator (AC-8) ----------


def test_live_generator(tmp_path: Path) -> None:
    """AC-8: generator produces a valid runnable ProfileSpec in <30s wall time."""
    import time

    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "value": rng.normal(0, 1, 50),
            "score": rng.normal(10, 2, 50),
            "region": ["EU"] * 20 + ["US"] * 20 + ["APAC"] * 10,
        }
    )
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)
    src = CsvSource(path=csv)

    t0 = time.monotonic()
    spec = propose_profile(src, intent="give me a quick overview")
    elapsed = time.monotonic() - t0
    print(f"\n[generator] wall time: {elapsed:.2f}s, sub_tasks: {len(spec.sub_tasks)}")
    assert elapsed < 30.0
    assert isinstance(spec, ProfileSpec)
    assert len(spec.sub_tasks) >= 1

    # The generated spec must actually run end-to-end.
    out = tmp_path / "run"
    run_profile(spec, out)
    assert (out / "report.html").exists()
