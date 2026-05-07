"""Tests for the digest CLI (Typer)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from digest.cli import app
from digest.profile_catalog import list_shipped, resolve

runner = CliRunner()


# ---------- profile_catalog ----------


def test_profile_catalog_lists_shipped() -> None:
    profiles = list_shipped()
    names = {p.name for p in profiles}
    assert {
        "descriptive_overview",
        "correlation_drivers",
        "segmentation_kmeans",
        "time_series_forecast",
        "outlier_audit",
    } <= names


def test_profile_catalog_resolves_by_name() -> None:
    path = resolve("descriptive_overview")
    assert path.suffix == ".yaml"
    assert path.exists()


def test_profile_catalog_resolves_by_path(tmp_path: Path) -> None:
    p = tmp_path / "my.yaml"
    p.write_text("name: x\n")
    assert resolve(str(p)) == p


def test_profile_catalog_missing_name_lists_alternatives() -> None:
    import pytest

    with pytest.raises(FileNotFoundError, match="Available shipped profiles"):
        resolve("not_a_real_profile")


# ---------- digest version ----------


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip()


# ---------- digest list ----------


def test_cli_list_includes_descriptive_overview() -> None:
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0
    assert "descriptive_overview" in result.stdout
    assert "correlation_drivers" in result.stdout


# ---------- digest run ----------


def _write_csv(tmp_path: Path) -> Path:
    csv = tmp_path / "data.csv"
    csv.write_text(
        "value,score,region\n"
        + "\n".join(f"{i * 0.5},{i + 10},EU" for i in range(20))
        + "\n"
    )
    return csv


def test_cli_run_shipped_profile_with_source_override(tmp_path: Path) -> None:
    csv = _write_csv(tmp_path)
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        ["run", "descriptive_overview", "--source", str(csv), "--out", str(out)],
    )
    assert result.exit_code == 0, result.stdout
    assert (out / "report.html").exists()
    assert (out / "findings" / "stats.json").exists()


def test_cli_run_local_yaml_path(tmp_path: Path) -> None:
    csv = _write_csv(tmp_path)
    profile_yaml = tmp_path / "profile.yaml"
    profile_yaml.write_text(
        f"""
name: local
data_source:
  type: csv
  path: {csv}
sub_tasks:
  - id: s
    primitive: descriptive_stats
"""
    )
    out = tmp_path / "out"
    result = runner.invoke(app, ["run", str(profile_yaml), "--out", str(out)])
    assert result.exit_code == 0, result.stdout
    assert (out / "report.html").exists()


def test_cli_run_no_narrative_overrides_yaml(tmp_path: Path) -> None:
    csv = _write_csv(tmp_path)
    profile_yaml = tmp_path / "profile.yaml"
    profile_yaml.write_text(
        f"""
name: with_narr
data_source:
  type: csv
  path: {csv}
sub_tasks:
  - id: s
    primitive: descriptive_stats
narrative:
  enabled: true
"""
    )
    out = tmp_path / "out"
    with patch("digest.llm.client.litellm.completion") as comp:
        result = runner.invoke(
            app, ["run", str(profile_yaml), "--no-narrative", "--out", str(out)]
        )
    assert result.exit_code == 0, result.stdout
    assert comp.call_count == 0


def test_cli_run_mutually_exclusive_narrative_flags(tmp_path: Path) -> None:
    csv = _write_csv(tmp_path)
    profile_yaml = tmp_path / "profile.yaml"
    profile_yaml.write_text(
        f"name: x\ndata_source:\n  type: csv\n  path: {csv}\n"
        "sub_tasks:\n  - id: s\n    primitive: descriptive_stats\n"
    )
    result = runner.invoke(
        app,
        [
            "run",
            str(profile_yaml),
            "--no-narrative",
            "--with-narrative",
            "--out",
            str(tmp_path / "o"),
        ],
    )
    assert result.exit_code != 0
    assert "mutually exclusive" in result.stdout.lower() or "mutually exclusive" in str(result.exception or "")


def test_cli_run_unknown_profile_name(tmp_path: Path) -> None:
    csv = _write_csv(tmp_path)
    result = runner.invoke(
        app, ["run", "no_such_profile", "--source", str(csv), "--out", str(tmp_path / "o")]
    )
    assert result.exit_code != 0


def test_cli_run_unsupported_source_extension(tmp_path: Path) -> None:
    bad = tmp_path / "data.txt"
    bad.write_text("nope")
    result = runner.invoke(
        app,
        [
            "run",
            "descriptive_overview",
            "--source",
            str(bad),
            "--out",
            str(tmp_path / "o"),
        ],
    )
    assert result.exit_code != 0


# ---------- digest generate ----------


def _fake_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def test_cli_generate_writes_yaml(tmp_path: Path) -> None:
    csv = _write_csv(tmp_path)
    out = tmp_path / "generated.yaml"
    payload = (
        '{"name": "auto", "description": "", "sub_tasks": '
        '[{"id": "s", "primitive": "descriptive_stats", "depends_on": [], "params": {}}]}'
    )
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        result = runner.invoke(
            app, ["generate", "--source", str(csv), "--out", str(out)]
        )
    assert result.exit_code == 0, result.stdout
    assert out.exists()
    text = out.read_text()
    assert "descriptive_stats" in text


def test_cli_generate_passes_intent(tmp_path: Path) -> None:
    csv = _write_csv(tmp_path)
    out = tmp_path / "generated.yaml"
    payload = (
        '{"name": "auto", "description": "", "sub_tasks": '
        '[{"id": "s", "primitive": "descriptive_stats", "depends_on": [], "params": {}}]}'
    )
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        runner.invoke(
            app,
            [
                "generate",
                "--source",
                str(csv),
                "--out",
                str(out),
                "--intent",
                "find outliers",
            ],
        )
    msgs = comp.call_args.kwargs["messages"]
    user_text = next(m["content"] for m in msgs if m["role"] == "user")
    assert "find outliers" in user_text


def test_cli_run_source_override_preserves_header_label_row(tmp_path: Path) -> None:
    """Regression: `--source` used to clobber the entire data_source block,
    silently dropping header_label_row. The first data row of a survey CSV
    then leaked into pandas type inference and broke every numeric task.
    Override now merges into the same-type block."""
    src = tmp_path / "survey.csv"
    src.write_text(
        "id,score\n"
        "id,Quanto sei soddisfatto/a?\n"
        + "\n".join(f"00{i},{(i % 4) + 1}" for i in range(20))
        + "\n"
    )
    profile_yaml = tmp_path / "profile.yaml"
    profile_yaml.write_text(
        "name: x\n"
        "data_source:\n  type: csv\n  path: /nonexistent/placeholder.csv\n"
        "  header_label_row: 0\n"
        "sub_tasks:\n  - id: s\n    primitive: descriptive_stats\n"
    )
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "run",
            str(profile_yaml),
            "--source",
            str(src),
            "--no-narrative",
            "--out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.stdout
    findings = (out / "findings" / "s.json").read_text()
    # If header_label_row had been dropped, score would be `object` dtype and
    # the numeric block in descriptive_stats would be empty.
    import json as _j
    f = _j.loads(findings)
    assert "score" in f["numeric"]
