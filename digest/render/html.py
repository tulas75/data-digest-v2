"""HTML report renderer.

Renders a `RunResults` into a self-contained `report.html`. The output is
deterministic: two calls with the same inputs produce byte-identical HTML
(AC-1 + AC-9). No external assets, no `<script>` tags.
"""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from jinja2 import Environment, FileSystemLoader, select_autoescape

from digest import __version__
from digest.manifest import _spec_hash

if TYPE_CHECKING:
    from digest.orchestrator import RunResults
    from digest.spec import ProfileSpec


_TEMPLATE_DIR = Path(__file__).parent / "templates"

_INLINE_CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
       margin: 0; color: #1f2328; background: #ffffff; }
header { background: #f6f8fa; border-bottom: 1px solid #d0d7de; padding: 24px 32px; }
header h1 { margin: 0 0 4px 0; font-size: 24px; }
header .description { margin: 4px 0 8px 0; color: #57606a; }
header .meta { color: #6e7781; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
section { padding: 24px 32px; border-bottom: 1px solid #eaeef2; }
section h2 { margin-top: 0; font-size: 18px; }
section h2 small { color: #6e7781; font-weight: normal; font-size: 14px; }
section h3 { font-size: 14px; color: #57606a; margin: 16px 0 8px 0; }
.metrics { display: flex; flex-wrap: wrap; gap: 12px; }
.card { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 6px; padding: 12px 16px; min-width: 140px; }
.card .label { font-size: 12px; color: #57606a; text-transform: uppercase; letter-spacing: 0.04em; }
.card .value { font-size: 20px; font-weight: 600; margin-top: 2px; }
table { border-collapse: collapse; margin: 0 0 8px 0; font-size: 13px; }
th, td { border: 1px solid #d0d7de; padding: 4px 10px; text-align: left; vertical-align: top; }
th { background: #f6f8fa; font-weight: 600; }
table.kv th { width: 200px; }
img { max-width: 100%; height: auto; border: 1px solid #eaeef2; border-radius: 4px; margin: 8px 0; }
.narrative p { margin: 0 0 10px 0; line-height: 1.5; }
.empty { color: #8c959f; font-style: italic; }
.null { color: #8c959f; }
footer { padding: 16px 32px; color: #8c959f; font-size: 12px; }
""".strip()


class MetricCard(TypedDict):
    label: str
    value: str


class _TaskView(TypedDict):
    id: str
    primitive: str
    chart_b64: str
    findings_html: str


# ---------- scalar / value formatting ----------


def _format_scalar(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return escape(v)
    return escape(str(v))


def _is_scalar(v: Any) -> bool:
    return v is None or isinstance(v, bool | int | float | str)


# ---------- findings → HTML ----------


def _findings_to_html(d: dict[str, Any]) -> str:
    """Render a Findings dump into HTML.

    The `primitive` discriminator field is suppressed (already shown in the
    section header). Every other top-level field becomes an `<h3>` followed
    by a shape-appropriate rendering of its value.
    """
    parts: list[str] = []
    for key, value in d.items():
        if key == "primitive":
            continue
        parts.append(f"<h3>{escape(key)}</h3>")
        parts.append(_value_to_html(value))
    return "\n".join(parts)


def _value_to_html(v: Any) -> str:
    if _is_scalar(v):
        return f"<span>{_format_scalar(v)}</span>"
    if isinstance(v, list):
        return _list_to_html(v)
    if isinstance(v, dict):
        return _dict_to_html(v)
    return f"<span>{escape(str(v))}</span>"


def _list_to_html(lst: list[Any]) -> str:
    if not lst:
        return '<span class="empty">(empty)</span>'
    if all(isinstance(x, dict) for x in lst):
        return _table_from_list_of_dicts(lst)
    return ", ".join(_format_scalar(x) for x in lst)


def _dict_to_html(d: dict[str, Any]) -> str:
    if not d:
        return '<span class="empty">(empty)</span>'
    if all(isinstance(v, dict) for v in d.values()):
        return _table_from_dict_of_dicts(d)
    if all(_is_scalar(v) or isinstance(v, list) for v in d.values()):
        return _kv_table(d)
    # mixed shape — fall back to per-key sub-rendering
    rows: list[str] = ["<table class=\"kv\">"]
    for k, v in d.items():
        rows.append(f"<tr><th>{escape(str(k))}</th><td>{_value_to_html(v)}</td></tr>")
    rows.append("</table>")
    return "\n".join(rows)


def _kv_table(d: dict[str, Any]) -> str:
    rows = ["<table class=\"kv\">"]
    for k, v in d.items():
        cell = _list_to_html(v) if isinstance(v, list) else f"<span>{_format_scalar(v)}</span>"
        rows.append(f"<tr><th>{escape(str(k))}</th><td>{cell}</td></tr>")
    rows.append("</table>")
    return "\n".join(rows)


def _table_from_dict_of_dicts(d: dict[str, dict[str, Any]]) -> str:
    # Column union, preserving first-seen order.
    columns: list[str] = []
    seen: set[str] = set()
    for inner in d.values():
        for k in inner:
            if k not in seen:
                seen.add(k)
                columns.append(k)

    out = ["<table>", "<thead><tr><th></th>"]
    for c in columns:
        out.append(f"<th>{escape(c)}</th>")
    out.append("</tr></thead>")
    out.append("<tbody>")
    for outer_key, inner in d.items():
        out.append(f"<tr><th>{escape(str(outer_key))}</th>")
        for c in columns:
            cell_value = inner.get(c)
            cell = _value_to_html(cell_value) if not _is_scalar(cell_value) else _format_scalar(cell_value)
            out.append(f"<td>{cell}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def _table_from_list_of_dicts(lst: list[dict[str, Any]]) -> str:
    columns: list[str] = []
    seen: set[str] = set()
    for row in lst:
        for k in row:
            if k not in seen:
                seen.add(k)
                columns.append(k)

    out = ["<table>", "<thead><tr>"]
    for c in columns:
        out.append(f"<th>{escape(c)}</th>")
    out.append("</tr></thead>")
    out.append("<tbody>")
    for row in lst:
        out.append("<tr>")
        for c in columns:
            cell_value = row.get(c)
            cell = (
                _value_to_html(cell_value)
                if not _is_scalar(cell_value)
                else _format_scalar(cell_value)
            )
            out.append(f"<td>{cell}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


# ---------- narrative ----------


def _narrative_to_paragraphs(narrative: str | None) -> str:
    if not narrative:
        return ""
    paragraphs = [p.strip() for p in narrative.split("\n\n") if p.strip()]
    return "\n".join(f"<p>{escape(p)}</p>" for p in paragraphs)


# ---------- metric cards ----------


def _card(label: str, value: str) -> MetricCard:
    return {"label": label, "value": value}


def _metric_cards(results: RunResults) -> list[MetricCard]:
    cards: list[MetricCard] = []
    for output in results.values():
        f = output.findings.model_dump(mode="json")
        kind = f.get("primitive")
        if kind == "prepare":
            cards.append(_card("rows", str(f.get("rows_after", "—"))))
        elif kind == "descriptive_stats":
            cards.append(_card("numeric cols", str(len(f.get("numeric") or {}))))
            cards.append(_card("categorical cols", str(len(f.get("categorical") or {}))))
        elif kind == "correlate":
            pairs = f.get("pairs") or []
            if pairs:
                top = pairs[0]
                cards.append(_card("top |r|", _format_scalar(top.get("r"))))
        elif kind == "segment_kmeans":
            cards.append(_card("k", str(f.get("k", "—"))))
            sil = f.get("silhouette")
            if sil is not None:
                cards.append(_card("silhouette", _format_scalar(sil)))
        elif kind == "detect_outliers":
            n = f.get("n_outliers", 0)
            pct = f.get("outlier_pct", 0.0)
            cards.append(_card("outliers", f"{n} ({_format_scalar(pct)})"))
    return cards


# ---------- public API ----------


def _build_task_views(results: RunResults) -> list[_TaskView]:
    views: list[_TaskView] = []
    for tid, output in results.items():
        chart_b64 = (
            base64.b64encode(output.chart_png).decode("ascii")
            if output.chart_png is not None
            else ""
        )
        views.append(
            {
                "id": tid,
                "primitive": output.findings.primitive,
                "chart_b64": chart_b64,
                "findings_html": _findings_to_html(output.findings.model_dump(mode="json")),
            }
        )
    return views


def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "j2"]),
        keep_trailing_newline=True,
    )


def render_report(
    spec: ProfileSpec,
    results: RunResults,
    source_fingerprint: str,
    narrative: str | None = None,
) -> str:
    env = _env()
    template = env.get_template("report.html.j2")
    return template.render(
        spec=spec,
        source_fingerprint=source_fingerprint,
        spec_hash=_spec_hash(spec),
        version=__version__,
        inline_css=_INLINE_CSS,
        narrative_html=_narrative_to_paragraphs(narrative),
        metric_cards=_metric_cards(results),
        task_views=_build_task_views(results),
    )


def write_report(
    spec: ProfileSpec,
    results: RunResults,
    source_fingerprint: str,
    output_dir: Path,
    narrative: str | None = None,
) -> Path:
    html = render_report(spec, results, source_fingerprint, narrative)
    path = output_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return path
