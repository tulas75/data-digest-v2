"""Integration test: orchestrator runs the narrative path with a mocked LLM."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import yaml

from digest.orchestrator import run_profile
from digest.spec import load_profile_spec


def _fake_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _setup(tmp_path: Path, *, narrative_enabled: bool) -> Path:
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
    spec = {
        "name": "narrative-run",
        "description": "End-to-end with mocked LLM.",
        "data_source": {"type": "csv", "path": str(csv)},
        "sub_tasks": [
            {"id": "prep", "primitive": "prepare", "params": {"dropna": True}},
            {"id": "stats", "primitive": "descriptive_stats", "depends_on": ["prep"]},
        ],
        "narrative": {"enabled": narrative_enabled},
    }
    yaml_path = tmp_path / "profile.yaml"
    yaml_path.write_text(yaml.safe_dump(spec))
    return yaml_path


def test_narrative_enabled_calls_llm_and_renders_text(tmp_path: Path) -> None:
    spec = load_profile_spec(_setup(tmp_path, narrative_enabled=True))
    out = tmp_path / "run"
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(
            "Average score is 10.\n\nNo missing values after prep."
        )
        run_profile(spec, out)
    # 1 narratable task (descriptive_stats) → 1 section + 1 executive = 2 calls.
    assert comp.call_count == 2
    html = (out / "report.html").read_text(encoding="utf-8")
    assert ">Executive summary<" in html
    assert "Average score is 10." in html
    assert "No missing values after prep." in html


def test_narrative_disabled_makes_no_llm_call(tmp_path: Path) -> None:
    spec = load_profile_spec(_setup(tmp_path, narrative_enabled=False))
    out = tmp_path / "run"
    with patch("digest.llm.client.litellm.completion") as comp:
        run_profile(spec, out)
    assert comp.call_count == 0
    html = (out / "report.html").read_text(encoding="utf-8")
    assert ">Executive summary<" not in html
