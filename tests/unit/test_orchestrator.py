"""Tests for the DAG orchestrator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from digest.orchestrator import _input_dataframe, run_profile, topological_order
from digest.primitives.base import PrimitiveOutput
from digest.spec import ProfileSpec, SubTaskSpec


def _spec_with_tasks(tmp_path: Path, tasks: list[SubTaskSpec]) -> ProfileSpec:
    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2\n3,4\n5,6\n")
    return ProfileSpec.model_validate(
        {
            "name": "test",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [t.model_dump() for t in tasks],
        }
    )


# ---------- topological_order ----------


def test_topological_order_respects_dependencies(tmp_path: Path) -> None:
    spec = _spec_with_tasks(
        tmp_path,
        [
            SubTaskSpec(id="b", primitive="descriptive_stats", depends_on=["a"]),
            SubTaskSpec(id="a", primitive="descriptive_stats"),
        ],
    )
    assert topological_order(spec) == ["a", "b"]


def test_topological_order_alphabetical_tie_break(tmp_path: Path) -> None:
    spec = _spec_with_tasks(
        tmp_path,
        [
            SubTaskSpec(id="c", primitive="descriptive_stats"),
            SubTaskSpec(id="a", primitive="descriptive_stats"),
            SubTaskSpec(id="b", primitive="descriptive_stats"),
        ],
    )
    assert topological_order(spec) == ["a", "b", "c"]


def test_topological_order_diamond(tmp_path: Path) -> None:
    spec = _spec_with_tasks(
        tmp_path,
        [
            SubTaskSpec(id="root", primitive="descriptive_stats"),
            SubTaskSpec(id="left", primitive="descriptive_stats", depends_on=["root"]),
            SubTaskSpec(id="right", primitive="descriptive_stats", depends_on=["root"]),
            SubTaskSpec(
                id="join", primitive="descriptive_stats", depends_on=["left", "right"]
            ),
        ],
    )
    order = topological_order(spec)
    assert order.index("root") < order.index("left")
    assert order.index("root") < order.index("right")
    assert order.index("left") < order.index("join")
    assert order.index("right") < order.index("join")


def test_topological_order_detects_cycle(tmp_path: Path) -> None:
    csv = tmp_path / "data.csv"
    csv.write_text("a\n1\n")
    # ProfileSpec validates depends_on resolves; building two-node cycle
    # requires bypassing pydantic validation. Construct via __dict__ patching.
    spec = ProfileSpec.model_validate(
        {
            "name": "test",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [
                {"id": "a", "primitive": "descriptive_stats"},
                {"id": "b", "primitive": "descriptive_stats", "depends_on": ["a"]},
            ],
        }
    )
    # Inject a cycle by mutating the underlying tasks (bypassing frozen).
    object.__setattr__(
        spec.sub_tasks[0],
        "depends_on",
        ["b"],
    )
    with pytest.raises(ValueError, match="cycle"):
        topological_order(spec)


# ---------- _input_dataframe routing ----------


def test_input_dataframe_uses_source_when_no_deps() -> None:
    src = pd.DataFrame({"a": [1]})
    task = SubTaskSpec(id="x", primitive="descriptive_stats")
    assert _input_dataframe(task, {}, src) is src  # type: ignore[arg-type]


def test_input_dataframe_uses_first_dep_with_dataframe() -> None:
    src = pd.DataFrame({"a": [1]})
    upstream_df = pd.DataFrame({"a": [99]})
    from collections import OrderedDict

    from digest.findings import Findings

    class _F(Findings):
        pass

    results: OrderedDict[str, PrimitiveOutput] = OrderedDict()
    results["upstream"] = PrimitiveOutput(
        findings=_F(primitive="dummy"), dataframe=upstream_df
    )
    task = SubTaskSpec(id="x", primitive="descriptive_stats", depends_on=["upstream"])
    assert _input_dataframe(task, results, src) is upstream_df


def test_input_dataframe_falls_back_to_source_when_dep_has_no_dataframe() -> None:
    src = pd.DataFrame({"a": [1]})
    from collections import OrderedDict

    from digest.findings import Findings

    class _F(Findings):
        pass

    results: OrderedDict[str, PrimitiveOutput] = OrderedDict()
    results["upstream"] = PrimitiveOutput(findings=_F(primitive="dummy"))
    task = SubTaskSpec(id="x", primitive="descriptive_stats", depends_on=["upstream"])
    assert _input_dataframe(task, results, src) is src


# ---------- run_profile end-to-end (single task) ----------


def test_run_profile_writes_findings_and_manifest(tmp_path: Path) -> None:
    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2\n3,4\n5,6\n")
    spec = ProfileSpec.model_validate(
        {
            "name": "tiny",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [{"id": "stats", "primitive": "descriptive_stats"}],
        }
    )
    out = tmp_path / "run"
    results = run_profile(spec, out)

    assert "stats" in results
    assert (out / "findings" / "stats.json").exists()
    # Charts moved from PNG side-files to inline Chart.js JSON in report.html.
    assert not (out / "charts").exists()
    assert (out / "run_manifest.json").exists()


def test_run_profile_passes_prep_dataframe_to_downstream(tmp_path: Path) -> None:
    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2\n3,4\n,6\n")  # row with NaN in column a
    spec = ProfileSpec.model_validate(
        {
            "name": "with-prep",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [
                {"id": "prep", "primitive": "prepare", "params": {"dropna": True}},
                {
                    "id": "stats",
                    "primitive": "descriptive_stats",
                    "depends_on": ["prep"],
                },
            ],
        }
    )
    out = tmp_path / "run"
    results = run_profile(spec, out)
    # `stats` should have seen the cleaned (2-row) frame
    stats = results["stats"]
    assert stats.findings.numeric["a"].count == 2  # type: ignore[attr-defined]
