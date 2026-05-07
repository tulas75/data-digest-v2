"""Tests for the run_manifest.json writer (AC-10)."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

from digest.findings import Findings
from digest.manifest import write_manifest
from digest.orchestrator import RunResults
from digest.primitives.base import PrimitiveOutput
from digest.spec import ProfileSpec


class _FakeFindings(Findings):
    payload: int


def _spec(tmp_path: Path) -> ProfileSpec:
    csv = tmp_path / "x.csv"
    csv.write_text("a\n1\n")
    return ProfileSpec.model_validate(
        {
            "name": "manifest-test",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [{"id": "s", "primitive": "descriptive_stats"}],
        }
    )


def _results(payload: int) -> RunResults:
    r: RunResults = OrderedDict()
    r["s"] = PrimitiveOutput(findings=_FakeFindings(primitive="x", payload=payload))
    return r


def test_manifest_is_byte_identical_for_identical_inputs(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    a = tmp_path / "a"
    a.mkdir()
    b = tmp_path / "b"
    b.mkdir()
    write_manifest(spec, _results(1), source_fingerprint="fp", output_dir=a)
    write_manifest(spec, _results(1), source_fingerprint="fp", output_dir=b)

    assert (a / "run_manifest.json").read_bytes() == (b / "run_manifest.json").read_bytes()


def test_manifest_findings_hash_changes_when_findings_change(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    a = tmp_path / "a"
    a.mkdir()
    b = tmp_path / "b"
    b.mkdir()
    write_manifest(spec, _results(1), source_fingerprint="fp", output_dir=a)
    write_manifest(spec, _results(2), source_fingerprint="fp", output_dir=b)

    ma = json.loads((a / "run_manifest.json").read_text())
    mb = json.loads((b / "run_manifest.json").read_text())
    assert ma["combined_findings_hash"] != mb["combined_findings_hash"]


def test_manifest_spec_hash_changes_when_spec_changes(tmp_path: Path) -> None:
    csv = tmp_path / "x.csv"
    csv.write_text("a\n1\n")
    spec_a = ProfileSpec.model_validate(
        {
            "name": "alpha",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [{"id": "s", "primitive": "descriptive_stats"}],
        }
    )
    spec_b = ProfileSpec.model_validate(
        {
            "name": "beta",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [{"id": "s", "primitive": "descriptive_stats"}],
        }
    )
    a = tmp_path / "a"
    a.mkdir()
    b = tmp_path / "b"
    b.mkdir()
    write_manifest(spec_a, _results(1), source_fingerprint="fp", output_dir=a)
    write_manifest(spec_b, _results(1), source_fingerprint="fp", output_dir=b)

    ma = json.loads((a / "run_manifest.json").read_text())
    mb = json.loads((b / "run_manifest.json").read_text())
    assert ma["profile_spec_hash"] != mb["profile_spec_hash"]


def test_manifest_source_hash_changes_when_source_changes(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    a = tmp_path / "a"
    a.mkdir()
    b = tmp_path / "b"
    b.mkdir()
    write_manifest(spec, _results(1), source_fingerprint="fp1", output_dir=a)
    write_manifest(spec, _results(1), source_fingerprint="fp2", output_dir=b)

    ma = json.loads((a / "run_manifest.json").read_text())
    mb = json.loads((b / "run_manifest.json").read_text())
    assert ma["source_hash"] != mb["source_hash"]


def test_manifest_contains_no_timestamp(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    write_manifest(spec, _results(1), source_fingerprint="fp", output_dir=out)

    text = (out / "run_manifest.json").read_text().lower()
    for forbidden in ("timestamp", "created_at", "ran_at", "datetime"):
        assert forbidden not in text


def test_manifest_records_task_order(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    results: RunResults = OrderedDict()
    results["a"] = PrimitiveOutput(findings=_FakeFindings(primitive="x", payload=1))
    results["b"] = PrimitiveOutput(findings=_FakeFindings(primitive="x", payload=2))
    write_manifest(spec, results, source_fingerprint="fp", output_dir=out)

    m = json.loads((out / "run_manifest.json").read_text())
    assert m["task_order"] == ["a", "b"]
    assert set(m["findings_hashes"]) == {"a", "b"}


def test_manifest_deterministic_true_by_default(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    write_manifest(spec, _results(1), source_fingerprint="fp", output_dir=out)
    m = json.loads((out / "run_manifest.json").read_text())
    assert m["deterministic"] is True


def test_manifest_deterministic_false_when_any_task_flags_it(tmp_path: Path) -> None:
    """A finding with ``deterministic=False`` (e.g. sentiment_classify) should
    propagate to a top-level ``deterministic: false`` in the manifest."""

    class _NondetF(Findings):
        deterministic: bool = False

    spec = _spec(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    results: RunResults = OrderedDict()
    results["a"] = PrimitiveOutput(findings=_FakeFindings(primitive="x", payload=1))
    results["b"] = PrimitiveOutput(findings=_NondetF(primitive="sentiment_classify"))
    write_manifest(spec, results, source_fingerprint="fp", output_dir=out)

    m = json.loads((out / "run_manifest.json").read_text())
    assert m["deterministic"] is False
