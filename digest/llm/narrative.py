"""Single-call narrative writer.

Takes structured `RunResults` + a `ProfileSpec` and produces 2-4 paragraphs
of plain text suitable for the report's narrative slot. Every claim should
be grounded in the findings - the system prompt enforces this, and we keep
the prompt under AC-3's 1.5K-token budget by trimming long lists.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from digest.llm.client import NARRATIVE_DEFAULT_MODEL, complete_text

if TYPE_CHECKING:
    from digest.orchestrator import RunResults
    from digest.spec import ProfileSpec


_LIST_CAP = 10
_SYSTEM_PROMPT = (
    "You are a data analyst summarizing analysis findings. "
    "Output 2 to 4 short paragraphs of plain text. "
    "No headings, lists, bullets, markdown, or HTML. "
    "Lead with the most important number or comparison. "
    "Keep every claim grounded in the provided findings. "
    "Separate paragraphs with a single blank line."
)


def _trim_lists(obj: Any, cap: int = _LIST_CAP) -> Any:
    if isinstance(obj, list):
        return [_trim_lists(x, cap) for x in obj[:cap]]
    if isinstance(obj, dict):
        return {k: _trim_lists(v, cap) for k, v in obj.items()}
    return obj


def _findings_to_prompt_payload(results: RunResults) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for task_id, output in results.items():
        dump = output.findings.model_dump(mode="json")
        payload[task_id] = _trim_lists(dump)
    return payload


def _build_prompt(spec: ProfileSpec, results: RunResults) -> tuple[str, str]:
    payload = _findings_to_prompt_payload(results)
    findings_json = json.dumps(payload, indent=2, ensure_ascii=False)
    user_lines = [f"Profile: {spec.name}"]
    if spec.description:
        user_lines.append(spec.description)
    user_lines.append("")
    user_lines.append("Findings (JSON):")
    user_lines.append(findings_json)
    user_lines.append("")
    user_lines.append("Write the summary.")
    return _SYSTEM_PROMPT, "\n".join(user_lines)


def render_narrative(
    spec: ProfileSpec,
    results: RunResults,
    *,
    model: str | None = None,
) -> str:
    """Generate the narrative paragraphs from structured findings."""
    system, user = _build_prompt(spec, results)
    return complete_text(
        system,
        user,
        model=model or NARRATIVE_DEFAULT_MODEL,
        max_tokens=1500,
        temperature=0.3,
    )
