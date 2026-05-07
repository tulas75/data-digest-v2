"""DAG orchestrator.

Runs a `ProfileSpec` end-to-end: resolves dependencies into a deterministic
topological order, instantiates each primitive's params model, threads
upstream DataFrames through the graph, and writes findings + charts to disk.
No LLM calls happen here (Phase 4 wires in the narrative path).
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import pandas as pd

from digest.data_sources.base import DataSource
from digest.primitives.base import PrimitiveOutput, _import_all
from digest.primitives.base import get as get_primitive
from digest.spec import ProfileSpec, SubTaskSpec, build_data_source

RunResults = OrderedDict[str, PrimitiveOutput]


def topological_order(spec: ProfileSpec) -> list[str]:
    """Return task ids in dependency order. Ties are broken alphabetically.

    Raises ValueError on cycles, with the offending cycle in the message.
    """
    by_id: dict[str, SubTaskSpec] = {t.id: t for t in spec.sub_tasks}
    indegree: dict[str, int] = {tid: len(t.depends_on) for tid, t in by_id.items()}
    # children[tid] = list of tasks that have tid in their depends_on
    children: dict[str, list[str]] = {tid: [] for tid in by_id}
    for tid, t in by_id.items():
        for dep in t.depends_on:
            children[dep].append(tid)

    ready = sorted(tid for tid, d in indegree.items() if d == 0)
    order: list[str] = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        next_ready: list[str] = []
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                next_ready.append(child)
        ready = sorted(ready + next_ready)

    if len(order) != len(by_id):
        unresolved = sorted(set(by_id) - set(order))
        raise ValueError(f"sub_task DAG has a cycle involving: {unresolved}")
    return order


def _input_dataframe(
    task: SubTaskSpec, results: RunResults, source_df: pd.DataFrame
) -> pd.DataFrame:
    """First `depends_on` whose output has a DataFrame; else the source."""
    for dep_id in task.depends_on:
        upstream = results.get(dep_id)
        if upstream is not None and upstream.dataframe is not None:
            return upstream.dataframe
    return source_df


def _write_findings(output_dir: Path, results: RunResults) -> None:
    findings_dir = output_dir / "findings"
    charts_dir = output_dir / "charts"
    findings_dir.mkdir(parents=True, exist_ok=True)

    any_chart = any(o.chart_png is not None for o in results.values())
    if any_chart:
        charts_dir.mkdir(parents=True, exist_ok=True)

    for task_id, output in results.items():
        (findings_dir / f"{task_id}.json").write_text(
            output.findings.model_dump_json(indent=2)
        )
        if output.chart_png is not None:
            (charts_dir / f"{task_id}.png").write_bytes(output.chart_png)


def run_profile(spec: ProfileSpec, output_dir: Path) -> RunResults:
    """Run a ProfileSpec end-to-end and persist findings + charts.

    The caller chooses `output_dir` (typically `runs/{utc_timestamp}/`).
    Returns the in-memory `RunResults` so callers (CLI, tests, future
    HTML renderer) can work with it without re-reading from disk.
    """
    _import_all()

    source: DataSource = build_data_source(spec.data_source)
    source_df = source.load()

    order = topological_order(spec)
    by_id = {t.id: t for t in spec.sub_tasks}

    results: RunResults = OrderedDict()
    for tid in order:
        task = by_id[tid]
        primitive = get_primitive(task.primitive)
        params = primitive.params_model.model_validate(task.params)
        df_in = _input_dataframe(task, results, source_df)
        results[tid] = primitive.run(df_in, params, seed=spec.seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_findings(output_dir, results)

    from digest.manifest import write_manifest
    from digest.render.html import write_report

    source_fingerprint = source.fingerprint()
    write_manifest(spec, results, source_fingerprint, output_dir)

    narrative: str | None = None
    if spec.narrative.enabled:
        from digest.llm.narrative import render_narrative

        narrative = render_narrative(spec, results, model=spec.narrative.model)

    write_report(spec, results, source_fingerprint, output_dir, narrative=narrative)
    return results
