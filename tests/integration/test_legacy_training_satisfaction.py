"""End-to-end test for the legacy `training_satisfaction_analysis` import.

Generates a synthetic feedback.csv-shaped fixture (q4-q14 numeric on a 1-4
scale, project_parent_name categorical, created_at datetime), runs the
imported v2 YAML through the orchestrator with a mocked narrative LLM,
and asserts each of the 4 v2 sub-tasks produced sensible findings.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from digest.orchestrator import run_profile
from digest.spec import load_profile_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE_YAML = REPO_ROOT / "examples" / "legacy" / "training_satisfaction_analysis.yaml"

GROUPS = [
    "INTELLIGENZA ARTIFICIALE",
    "DIGITAL FUNDRAISING",
    "EXCEL",
    "SOFT SKILL",
]
RATING_COLS = ["q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q13", "q14"]


def _fake_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _synthetic_feedback_csv(path: Path) -> None:
    """Write a CSV with the same column shape as legacy feedback.csv."""
    rng = np.random.default_rng(42)
    n = 80

    rows: dict[str, list[object]] = {col: [] for col in ["created_at", *RATING_COLS]}
    rows["project_parent_name"] = []

    base_date = pd.Timestamp("2025-01-01")
    for i in range(n):
        group = GROUPS[i % len(GROUPS)]
        rows["project_parent_name"].append(group)
        rows["created_at"].append((base_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d"))
        # group-dependent satisfaction so compare_groups has signal
        center = 2.5 + (GROUPS.index(group) - 1.5) * 0.3
        for col in RATING_COLS:
            v = int(np.clip(round(rng.normal(center, 0.6)), 1, 4))
            rows[col].append(v)

    pd.DataFrame(rows).to_csv(path, index=False)


def test_legacy_training_satisfaction_runs_end_to_end(tmp_path: Path) -> None:
    csv = tmp_path / "feedback.csv"
    _synthetic_feedback_csv(csv)

    spec = load_profile_spec(PROFILE_YAML)
    # Override the placeholder data_source path with the test CSV.
    data = spec.model_dump(mode="json")
    data["data_source"] = {"type": "csv", "path": str(csv)}
    from digest.spec import ProfileSpec

    spec = ProfileSpec.model_validate(data)

    out = tmp_path / "run"
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(
            "Overall satisfaction is moderate.\n\n"
            "EXCEL leads on q11 average. Trends could be analyzed in a follow-up."
        )
        results = run_profile(spec, out)

    assert set(results.keys()) == {"prep", "stats", "compare_q11", "profile_by_group"}
    assert (out / "report.html").exists()
    assert (out / "findings" / "stats.json").exists()
    assert (out / "findings" / "compare_q11.json").exists()
    assert (out / "findings" / "profile_by_group.json").exists()


def test_legacy_yaml_compare_groups_has_all_groups(tmp_path: Path) -> None:
    csv = tmp_path / "feedback.csv"
    _synthetic_feedback_csv(csv)

    spec = load_profile_spec(PROFILE_YAML)
    data = spec.model_dump(mode="json")
    data["data_source"] = {"type": "csv", "path": str(csv)}
    from digest.spec import ProfileSpec

    spec = ProfileSpec.model_validate(data)

    out = tmp_path / "run"
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("ok")
        run_profile(spec, out)

    findings = json.loads((out / "findings" / "compare_q11.json").read_text())
    assert findings["test_used"] == "kruskal"
    assert findings["value_column"] == "q11"
    assert findings["group_column"] == "project_parent_name"
    assert {g["name"] for g in findings["groups"]} == set(GROUPS)


def test_legacy_yaml_profile_groups_has_per_feature_stats(tmp_path: Path) -> None:
    csv = tmp_path / "feedback.csv"
    _synthetic_feedback_csv(csv)

    spec = load_profile_spec(PROFILE_YAML)
    data = spec.model_dump(mode="json")
    data["data_source"] = {"type": "csv", "path": str(csv)}
    from digest.spec import ProfileSpec

    spec = ProfileSpec.model_validate(data)

    out = tmp_path / "run"
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("ok")
        run_profile(spec, out)

    findings = json.loads((out / "findings" / "profile_by_group.json").read_text())
    assert findings["group_column"] == "project_parent_name"
    assert findings["feature_columns"] == sorted(RATING_COLS)
    # every group profiles all 10 rating questions
    for g in findings["groups"]:
        assert set(g["features"]) == set(RATING_COLS)


def test_legacy_yaml_no_narrative_makes_no_llm_call(tmp_path: Path) -> None:
    csv = tmp_path / "feedback.csv"
    _synthetic_feedback_csv(csv)

    spec = load_profile_spec(PROFILE_YAML)
    data = spec.model_dump(mode="json")
    data["data_source"] = {"type": "csv", "path": str(csv)}
    data["narrative"]["enabled"] = False
    from digest.spec import ProfileSpec

    spec = ProfileSpec.model_validate(data)

    out = tmp_path / "run"
    with patch("digest.llm.client.litellm.completion") as comp:
        run_profile(spec, out)
    assert comp.call_count == 0
