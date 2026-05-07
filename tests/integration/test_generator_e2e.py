"""End-to-end: generate a profile (mock LLM) → write YAML → load → run."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from digest.data_sources.csv_source import CsvSource
from digest.generator import generate_profile_yaml
from digest.orchestrator import run_profile
from digest.spec import load_profile_spec


def _fake_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _generated_payload() -> str:
    return json.dumps(
        {
            "name": "auto_overview",
            "description": "Auto-generated overview.",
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
                {
                    "id": "corr",
                    "primitive": "correlate",
                    "depends_on": ["prep"],
                    "params": {},
                },
            ],
        }
    )


def test_generated_yaml_is_runnable(tmp_path: Path) -> None:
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

    yaml_path = tmp_path / "generated.yaml"
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(_generated_payload())
        generate_profile_yaml(CsvSource(path=csv), yaml_path)

    spec = load_profile_spec(yaml_path)
    out = tmp_path / "run"
    results = run_profile(spec, out)

    assert {"prep", "stats", "corr"} == set(results.keys())
    assert (out / "findings" / "stats.json").exists()
    assert (out / "findings" / "corr.json").exists()
    assert (out / "report.html").exists()


def test_generator_makes_at_most_two_llm_calls(tmp_path: Path) -> None:
    """AC-8: bounded to ≤ 2 LLM calls.

    First response is bad JSON; complete_structured retries once with a
    valid response. Total = 2 calls. propose_profile must not retry on top.
    """
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"a": rng.normal(0, 1, 10)})
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)

    with patch("digest.llm.client.litellm.completion") as comp:
        comp.side_effect = [
            _fake_response("not json"),
            _fake_response(_generated_payload()),
        ]
        generate_profile_yaml(CsvSource(path=csv), tmp_path / "g.yaml")
    assert comp.call_count == 2
