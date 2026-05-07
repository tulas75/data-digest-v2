"""Multi-call narrative writer.

Produces:
- one focused paragraph per analytical task (via `narrative_sections`)
- one 2-3 paragraph executive summary that synthesises them.

Returns a structured `NarrativeResult` so the renderer can place the
executive summary at the top of the report and the per-section paragraphs
under their respective task headings, mirroring the legacy report shape.

Determinism: this is the only nondeterministic step in a default run.
`spec.narrative.enabled = false` disables every call here, preserving AC-6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from digest.llm.narrative_sections import (
    salient_for_primitive,
    summarize_executive,
    summarize_section,
)

if TYPE_CHECKING:
    from digest.orchestrator import RunResults
    from digest.spec import ProfileSpec


@dataclass(frozen=True)
class NarrativeResult:
    """Structured narrative output passed to the HTML renderer."""

    executive: str
    sections: dict[str, str] = field(default_factory=dict)


def _safe_section(
    task_id: str, primitive: str, salient: dict[str, object], model: str | None
) -> str | None:
    """Generate a section paragraph; swallow LLM errors so one bad call does
    not lose the rest of the run. Failed sections are simply omitted from
    the executive summary input and from the report."""
    try:
        return summarize_section(task_id, primitive, salient, model=model).strip()
    except Exception:
        return None


def render_narrative(
    spec: ProfileSpec,
    results: RunResults,
    *,
    model: str | None = None,
) -> NarrativeResult:
    """Generate per-section paragraphs + an executive summary."""
    sections: dict[str, str] = {}
    for task_id, output in results.items():
        primitive = output.findings.primitive
        findings_dump = output.findings.model_dump(mode="json")
        salient = salient_for_primitive(primitive, findings_dump)
        if salient is None:
            continue
        paragraph = _safe_section(task_id, primitive, salient, model)
        if paragraph:
            sections[task_id] = paragraph

    if sections:
        try:
            executive = summarize_executive(
                spec.name, spec.description, sections, model=model
            ).strip()
        except Exception:
            executive = ""
    else:
        executive = ""

    return NarrativeResult(executive=executive, sections=sections)
