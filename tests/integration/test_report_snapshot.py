"""End-to-end snapshot test for the HTML renderer (AC-9).

The orchestrator runs a small profile twice on the same input. The two
`report.html` files must be byte-identical, must contain expected structural
elements, and must be self-contained (no external assets, no scripts).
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
                "name": "snapshot-test",
                "description": "AC-9 snapshot fixture.",
                "data_source": {"type": "csv", "path": str(csv_path)},
                "seed": 42,
                "sub_tasks": [
                    {"id": "prep", "primitive": "prepare", "params": {"dropna": True}},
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
            }
        )
    )


def _setup(tmp_path: Path) -> Path:
    csv = tmp_path / "data.csv"
    yaml_path = tmp_path / "profile.yaml"
    _write_sample_csv(csv)
    _write_profile_yaml(yaml_path, csv)
    return yaml_path


def test_run_profile_writes_report_html(tmp_path: Path) -> None:
    spec = load_profile_spec(_setup(tmp_path))
    out = tmp_path / "run"
    run_profile(spec, out)
    report = out / "report.html"
    assert report.exists()
    assert report.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_two_runs_produce_byte_identical_html(tmp_path: Path) -> None:
    spec = load_profile_spec(_setup(tmp_path))
    a = tmp_path / "a"
    b = tmp_path / "b"
    run_profile(spec, a)
    run_profile(spec, b)
    assert (a / "report.html").read_bytes() == (b / "report.html").read_bytes()


def test_report_contains_expected_structural_elements(tmp_path: Path) -> None:
    spec = load_profile_spec(_setup(tmp_path))
    out = tmp_path / "run"
    run_profile(spec, out)
    html = (out / "report.html").read_text(encoding="utf-8")

    # profile name + description in the header
    assert "snapshot-test" in html
    assert "AC-9 snapshot fixture." in html

    # every task id is present as its own section
    for tid in ("prep", "stats", "corr"):
        assert f'id="task-{tid}"' in html

    # primitive names visible
    for prim in ("prepare", "descriptive_stats", "correlate"):
        assert prim in html

    # No matplotlib base64 PNGs: charts moved to Chart.js.
    assert "data:image/png;base64," not in html


def test_report_only_allowlisted_external_assets(tmp_path: Path) -> None:
    """The report loads Inter, Chart.js and the matrix plugin from a CDN,
    plus inline theme-toggle and chart-bootstrap scripts. Nothing else."""
    spec = load_profile_spec(_setup(tmp_path))
    out = tmp_path / "run"
    run_profile(spec, out)
    html = (out / "report.html").read_text(encoding="utf-8")

    assert "fonts.googleapis.com" in html
    assert "cdn.jsdelivr.net/npm/chart.js" in html
    assert "cdn.jsdelivr.net/npm/chartjs-chart-matrix" in html
    assert html.count("https://") == 3
    assert "http://" not in html
    assert html.count("<script>") == 2
    assert html.count("<script src=") == 2


def test_report_omits_summary_section_when_no_narrative(tmp_path: Path) -> None:
    spec = load_profile_spec(_setup(tmp_path))
    out = tmp_path / "run"
    run_profile(spec, out)
    html = (out / "report.html").read_text(encoding="utf-8")
    # the "Summary" h2 belongs to the optional narrative section
    assert ">Summary<" not in html
