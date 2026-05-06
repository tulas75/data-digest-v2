"""End-to-end determinism test: full no-LLM pipeline run twice on the same
input must produce byte-identical findings, charts, and run_manifest.json.

Verifies AC-1 (deterministic findings), AC-6 (no LLM when narrative disabled),
and AC-10 (manifest sufficient to verify identical reruns) together.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from digest.orchestrator import run_profile
from digest.spec import load_profile_spec


def _write_sample_csv(path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 60
    df = pd.DataFrame(
        {
            "value": rng.normal(0, 1, n),
            "score": rng.normal(10, 2, n),
            "region": (["EU"] * 20 + ["US"] * 20 + ["APAC"] * 20),
        }
    )
    df.to_csv(path, index=False)


def _write_profile_yaml(yaml_path: Path, csv_path: Path) -> None:
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "name": "descriptive_overview",
                "description": "Full descriptive overview, no LLM.",
                "data_source": {"type": "csv", "path": str(csv_path)},
                "seed": 42,
                "sub_tasks": [
                    {
                        "id": "prep",
                        "primitive": "prepare",
                        "params": {"dropna": True},
                    },
                    {
                        "id": "stats",
                        "primitive": "descriptive_stats",
                        "depends_on": ["prep"],
                    },
                    {
                        "id": "corr",
                        "primitive": "correlate",
                        "depends_on": ["prep"],
                    },
                ],
                # narrative omitted -> defaults to disabled (AC-6)
            }
        )
    )


def _hash_dir(p: Path) -> dict[str, bytes]:
    """Map relative path -> file bytes for everything under p."""
    out: dict[str, bytes] = {}
    for f in sorted(p.rglob("*")):
        if f.is_file():
            out[str(f.relative_to(p))] = f.read_bytes()
    return out


def test_two_runs_produce_byte_identical_outputs(tmp_path: Path) -> None:
    csv = tmp_path / "data.csv"
    yaml_path = tmp_path / "profile.yaml"
    _write_sample_csv(csv)
    _write_profile_yaml(yaml_path, csv)

    spec = load_profile_spec(yaml_path)

    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_profile(spec, run_a)
    run_profile(spec, run_b)

    files_a = _hash_dir(run_a)
    files_b = _hash_dir(run_b)

    assert files_a.keys() == files_b.keys(), "different file sets between runs"
    for relpath in files_a:
        assert files_a[relpath] == files_b[relpath], f"{relpath} differs between runs"


def test_no_llm_run_makes_no_network_imports(tmp_path: Path) -> None:
    """Smoke check: with narrative disabled, the orchestrator never imports
    `digest.llm.*`. We verify by listing currently loaded modules after a run.
    """
    import sys

    csv = tmp_path / "data.csv"
    yaml_path = tmp_path / "profile.yaml"
    _write_sample_csv(csv)
    _write_profile_yaml(yaml_path, csv)

    spec = load_profile_spec(yaml_path)
    run_profile(spec, tmp_path / "run_x")

    llm_modules = [m for m in sys.modules if m.startswith("digest.llm.")]
    assert llm_modules == [], f"unexpected LLM imports: {llm_modules}"
