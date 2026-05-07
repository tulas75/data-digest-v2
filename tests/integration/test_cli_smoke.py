"""Subprocess smoke test for the CLI: real `python -m digest.cli` invocations.

The unit tests use Typer's CliRunner; this integration test exercises the
package's entry point as a subprocess so we'd catch packaging regressions
(missing template/profile data files, broken __main__ block, etc.).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _run(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "digest.cli", *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=cwd,
    )


def test_cli_version_subprocess() -> None:
    result = _run("version")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()


def test_cli_list_subprocess() -> None:
    result = _run("list")
    assert result.returncode == 0, result.stderr
    assert "descriptive_overview" in result.stdout


def test_cli_run_subprocess_descriptive_overview(tmp_path: Path) -> None:
    csv = tmp_path / "data.csv"
    csv.write_text(
        "value,score,region\n"
        + "\n".join(f"{i * 0.5},{i + 10},EU" for i in range(20))
        + "\n"
    )
    out = tmp_path / "out"
    result = _run(
        "run",
        "descriptive_overview",
        "--source",
        str(csv),
        "--out",
        str(out),
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert (out / "report.html").exists()
    assert (out / "run_manifest.json").exists()
    assert (out / "findings" / "stats.json").exists()
    # Charts are now inline Chart.js JSON inside report.html, no PNG side-files.
    assert '<canvas id="chart-' in (out / "report.html").read_text()
