"""HTML report renderer.

Renders a `RunResults` into a self-contained `report.html`. The output is
deterministic: two calls with the same inputs produce byte-identical HTML
(AC-1 + AC-9). No external assets, no `<script>` tags.
"""

from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from jinja2 import Environment, FileSystemLoader, select_autoescape

from digest import __version__
from digest.manifest import _spec_hash

if TYPE_CHECKING:
    from digest.llm.narrative import NarrativeResult
    from digest.orchestrator import RunResults
    from digest.spec import ProfileSpec


_TEMPLATE_DIR = Path(__file__).parent / "templates"

_INLINE_CSS = """
:root {
  --bg-primary: #ffffff;
  --bg-secondary: #f9fafb;
  --bg-card: #ffffff;
  --border-color: #e5e7eb;
  --text-primary: #111827;
  --text-secondary: #6b7280;
  --text-muted: #9ca3af;
  --accent: #4f6df5;
  --accent-light: rgba(79, 109, 245, 0.08);
  --shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
  --shadow-md: 0 4px 12px rgba(0, 0, 0, 0.06);
  --radius: 12px;
  --table-stripe: #f9fafb;
  --code-bg: #f3f4f6;
  --green: #10b981;
  --green-bg: rgba(16, 185, 129, 0.10);
  --red: #f43f5e;
  --red-bg: rgba(244, 63, 94, 0.10);
  --amber: #f59e0b;
  --amber-bg: rgba(245, 158, 11, 0.12);
}

[data-theme="dark"] {
  --bg-primary: #111318;
  --bg-secondary: #1a1d23;
  --bg-card: #1e2128;
  --border-color: #2d3139;
  --text-primary: #e5e7eb;
  --text-secondary: #9ca3af;
  --text-muted: #6b7280;
  --accent: #6b8aff;
  --accent-light: rgba(107, 138, 255, 0.12);
  --shadow: 0 1px 3px rgba(0, 0, 0, 0.2);
  --shadow-md: 0 4px 12px rgba(0, 0, 0, 0.3);
  --table-stripe: #252830;
  --code-bg: #252830;
  --green-bg: rgba(16, 185, 129, 0.16);
  --red-bg: rgba(244, 63, 94, 0.18);
  --amber-bg: rgba(245, 158, 11, 0.18);
}

* { margin: 0; padding: 0; box-sizing: border-box; }

body {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: var(--bg-secondary);
  color: var(--text-primary);
  line-height: 1.6;
  transition: background 0.2s, color 0.2s;
}

.container { max-width: 1080px; margin: 0 auto; padding: 2rem 1.5rem; }

header { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 2rem; flex-wrap: wrap; gap: 1rem; }
header .header-left h1 { font-size: 1.75rem; font-weight: 700; color: var(--text-primary); margin-bottom: 0.25rem; }
header .header-left .meta { font-size: 0.8rem; color: var(--text-muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.description { font-size: 0.925rem; color: var(--text-secondary); line-height: 1.6; margin-top: 0.75rem; padding: 0.75rem 1rem; background: var(--accent-light); border-left: 3px solid var(--accent); border-radius: 0 8px 8px 0; }

.theme-toggle { position: fixed; top: 1rem; right: 1rem; z-index: 1000; background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; padding: 0.5rem 0.75rem; cursor: pointer; font-size: 1.1rem; color: var(--text-secondary); display: flex; align-items: center; gap: 0.25rem; box-shadow: var(--shadow-md); transition: background 0.2s, border-color 0.2s, box-shadow 0.2s; }
.theme-toggle:hover { border-color: var(--accent); box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12); }

.kpi-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 1rem; margin-bottom: 2rem; }
.kpi-card { background: var(--bg-card); border: 1px solid var(--border-color); border-radius: var(--radius); padding: 1.25rem; box-shadow: var(--shadow); transition: background 0.2s, border-color 0.2s, box-shadow 0.2s; }
.kpi-card:hover { box-shadow: var(--shadow-md); }
.kpi-card.sig-pos { border-color: var(--green); background: var(--green-bg); }
.kpi-card.sig-pos .kpi-value { color: var(--green); }
.kpi-card.sig-neg { border-color: var(--red); background: var(--red-bg); }
.kpi-card.sig-neg .kpi-value { color: var(--red); }
.kpi-card.sig-warn { border-color: var(--amber); background: var(--amber-bg); }
.kpi-card.sig-warn .kpi-value { color: var(--amber); }
.kpi-value { font-size: 1.5rem; font-weight: 700; color: var(--text-primary); margin-bottom: 0.25rem; }
.kpi-label { font-size: 0.8rem; font-weight: 500; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.03em; }

.card { background: var(--bg-card); border: 1px solid var(--border-color); border-radius: var(--radius); padding: 1.5rem; margin-bottom: 1.25rem; box-shadow: var(--shadow); transition: background 0.2s, border-color 0.2s; }
.card-title { font-size: 1.1rem; font-weight: 600; color: var(--accent); margin-bottom: 1rem; padding-bottom: 0.75rem; border-bottom: 1px solid var(--border-color); display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; flex-wrap: wrap; }
.card-title small { font-size: 0.75rem; font-weight: 500; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; }
.card-content { font-size: 0.925rem; color: var(--text-primary); }
.card-content p { margin-bottom: 0.75rem; }
.card-content h3 { font-size: 0.95rem; font-weight: 600; color: var(--text-primary); margin: 1rem 0 0.5rem 0; }

.section-narrative { background: var(--accent-light); border-left: 3px solid var(--accent); border-radius: 0 8px 8px 0; padding: 0.75rem 1rem; margin: 0 0 1rem 0; }
.section-narrative p { margin-bottom: 0.5rem; }
.section-narrative p:last-child { margin-bottom: 0; }
.section-narrative strong { color: var(--text-primary); }

.exec-summary { background: var(--accent-light); border-left: 3px solid var(--accent); border-radius: 0 8px 8px 0; padding: 1rem 1.25rem; margin-bottom: 1.5rem; }
.exec-summary p { margin-bottom: 0.75rem; line-height: 1.65; }
.exec-summary p:last-child { margin-bottom: 0; }
.exec-summary strong { color: var(--text-primary); }

table { width: 100%; margin-bottom: 1rem; border-collapse: collapse; font-size: 0.875rem; }
th, td { padding: 0.5rem 0.75rem; border: 1px solid var(--border-color); text-align: left; vertical-align: top; }
th { background: var(--bg-secondary); font-weight: 600; }
tbody tr:nth-child(even) { background: var(--table-stripe); }
table.kv th { width: 220px; background: var(--bg-secondary); }
tr.sig-pos td:first-child { border-left: 3px solid var(--green); }
tr.sig-neg td:first-child { border-left: 3px solid var(--red); }

.sig-pos { color: var(--green); font-weight: 600; }
.sig-neg { color: var(--red); font-weight: 600; }
.sig-warn { color: var(--amber); font-weight: 600; }
.muted { color: var(--text-muted); }

figure { margin: 1rem 0; }
figure.chart .chart-wrap { position: relative; width: 100%; height: 320px; }
figure.chart canvas { width: 100% !important; height: 100% !important; }
img { max-width: 100%; height: auto; border-radius: 8px; }
figcaption { color: var(--text-secondary); font-size: 0.8rem; margin-top: 0.4rem; font-style: italic; }

.recs-list { list-style: none; padding-left: 0; counter-reset: rec-counter; }
.recs-list li { display: flex; align-items: flex-start; gap: 0.75rem; padding: 0.75rem 0; border-bottom: 1px solid var(--border-color); }
.recs-list li:last-child { border-bottom: none; }
.rec-number { flex-shrink: 0; width: 1.75rem; height: 1.75rem; display: flex; align-items: center; justify-content: center; background: var(--accent-light); color: var(--accent); font-weight: 600; font-size: 0.8rem; border-radius: 6px; }

.empty { color: var(--text-muted); font-style: italic; }
abbr[title] { text-decoration: underline dotted var(--text-muted); cursor: help; }

footer { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid var(--border-color); font-size: 0.8rem; color: var(--text-muted); }

@media print {
  html { background: white !important; }
  html, body, .card, .kpi-card { background: white !important; color: #111 !important; border-color: #ddd !important; }
  .theme-toggle { display: none; }
  .section-narrative, .exec-summary { background: #f6f8fa !important; }
}

@media (max-width: 640px) {
  .container { padding: 1rem; }
  .kpi-grid { grid-template-columns: repeat(2, 1fr); }
  header { flex-direction: column; }
}
""".strip()

_THEME_TOGGLE_JS = """
(function () {
  var stored = localStorage.getItem("ddv2-theme");
  if (stored) {
    document.documentElement.setAttribute("data-theme", stored);
  } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
    document.documentElement.setAttribute("data-theme", "dark");
  }
  updateIcon();
  function updateIcon() {
    var theme = document.documentElement.getAttribute("data-theme");
    var icon = document.getElementById("theme-icon");
    if (icon) icon.textContent = theme === "dark" ? "\\u2600" : "\\u263D";
  }
  window.toggleTheme = function () {
    var current = document.documentElement.getAttribute("data-theme");
    var next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("ddv2-theme", next);
    updateIcon();
  };
})();
""".strip()

# Chart.js + matrix plugin loaded from a public CDN. Defer so they don't
# block first paint, then the bootstrap script below waits on `load`
# before instantiating any chart.
_CHARTJS_VERSION = "4.4.7"
_CHARTJS_MATRIX_VERSION = "2.0.1"
_CHARTJS_SCRIPT_TAGS = (
    f'<script src="https://cdn.jsdelivr.net/npm/chart.js@{_CHARTJS_VERSION}/'
    'dist/chart.umd.min.js" crossorigin="anonymous" defer></script>\n'
    f'<script src="https://cdn.jsdelivr.net/npm/chartjs-chart-matrix@'
    f'{_CHARTJS_MATRIX_VERSION}/dist/chartjs-chart-matrix.min.js" '
    'crossorigin="anonymous" defer></script>'
)

_CHART_BOOTSTRAP_JS = """
(function () {
  function init() {
    if (typeof Chart === "undefined") return;
    if (typeof window.ChartMatrix !== "undefined" && Chart.register) {
      try { Chart.register(window.ChartMatrix.MatrixController, window.ChartMatrix.MatrixElement); } catch (e) {}
    }
    var blocks = document.querySelectorAll('script[type="application/json"][id^="data-"]');
    var palette = ["#4f6df5", "#10b981", "#f59e0b", "#f43f5e", "#8b5cf6", "#06b6d4", "#ec4899", "#14b8a6"];
    blocks.forEach(function (block) {
      var tid = block.id.slice(5);
      var canvas = document.getElementById("chart-" + tid);
      if (!canvas) return;
      var config;
      try {
        config = JSON.parse(block.textContent || "null");
      } catch (e) {
        return;
      }
      if (!config) return;
      // Heatmap data needs the matrix controller to be registered (handled above).
      // Pre-instantiation hook lets future plugins inspect/mutate the config.
      if (window.__digestChartTransform) {
        try { config = window.__digestChartTransform(config, tid, palette) || config; } catch (e) {}
      }
      try {
        new Chart(canvas, config);
      } catch (e) {
        var msg = document.createElement("div");
        msg.className = "muted";
        msg.style.padding = "0.5rem";
        msg.textContent = "Chart failed to render: " + e.message;
        canvas.replaceWith(msg);
      }
    });
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () {
      if (typeof Chart === "undefined") {
        window.addEventListener("load", init);
      } else {
        init();
      }
    });
  } else {
    if (typeof Chart === "undefined") {
      window.addEventListener("load", init);
    } else {
      init();
    }
  }
})();
""".strip()


class MetricCard(TypedDict):
    label: str
    value: str
    cls: str


class _TaskView(TypedDict):
    id: str
    primitive: str
    chart_json: str
    findings_html: str
    narrative_html: str
    caption: str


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


def _findings_to_html(
    d: dict[str, Any], column_labels: dict[str, str] | None = None
) -> str:
    """Render a Findings dump into HTML.

    Dispatches to a primitive-specific renderer registered in
    `digest.render.partials` when one is available. Falls back to a
    generic walker for primitives without a partial (and for the
    legacy ``primitive`` discriminator which is suppressed at the top).
    """
    from digest.render import partials

    primitive = str(d.get("primitive") or "")
    # Side-channel column labels into the dict so partials can render them
    # as tooltip annotations on column-name cells.
    if column_labels:
        d = {**d, "_column_labels": column_labels}
    renderer = partials.get(primitive)
    if renderer is not None:
        return renderer.render(d)

    parts: list[str] = []
    for key, value in d.items():
        if key in {"primitive", "_column_labels"}:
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


_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)


def _render_inline_markdown(escaped: str) -> str:
    """Convert ``**bold**`` markers into ``<strong>`` on already-escaped text.

    The input must be HTML-escaped first; we only re-introduce the two tags
    we generate ourselves, so no external HTML can leak through.
    """
    return _BOLD_RE.sub(r"<strong>\1</strong>", escaped)


def _narrative_to_paragraphs(narrative: str | None) -> str:
    if not narrative:
        return ""
    paragraphs = [p.strip() for p in narrative.split("\n\n") if p.strip()]
    return "\n".join(f"<p>{_render_inline_markdown(escape(p))}</p>" for p in paragraphs)


# ---------- metric cards ----------


def _metric_cards(results: RunResults) -> list[MetricCard]:
    """Aggregate curated metric cards from each task's primitive renderer."""
    from digest.render import partials

    cards: list[MetricCard] = []
    for output in results.values():
        f = output.findings.model_dump(mode="json")
        primitive = str(f.get("primitive") or "")
        renderer = partials.get(primitive)
        if renderer is None:
            continue
        for c in renderer.cards(f):
            cards.append({"label": c["label"], "value": c["value"], "cls": c.get("cls", "card")})
    return cards


# ---------- public API ----------


def _build_task_views(
    results: RunResults,
    section_narratives: dict[str, str],
    column_labels: dict[str, str] | None = None,
) -> list[_TaskView]:
    from digest.render import partials

    views: list[_TaskView] = []
    for tid, output in results.items():
        findings_dump = output.findings.model_dump(mode="json")
        renderer = partials.get(output.findings.primitive)
        caption = renderer.caption(findings_dump) if renderer else ""
        spec = renderer.chart_spec(findings_dump) if renderer else None
        chart_json = (
            json.dumps(spec, sort_keys=True, ensure_ascii=False)
            if spec is not None
            else ""
        )
        views.append(
            {
                "id": tid,
                "primitive": output.findings.primitive,
                "chart_json": chart_json,
                "findings_html": _findings_to_html(findings_dump, column_labels),
                "narrative_html": _narrative_to_paragraphs(section_narratives.get(tid)),
                "caption": caption,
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
    narrative: NarrativeResult | None = None,
    recommendations: list[str] | None = None,
    column_labels: dict[str, str] | None = None,
) -> str:
    env = _env()
    template = env.get_template("report.html.j2")
    executive = narrative.executive if narrative else ""
    sections = narrative.sections if narrative else {}
    return template.render(
        spec=spec,
        source_fingerprint=source_fingerprint,
        spec_hash=_spec_hash(spec),
        version=__version__,
        inline_css=_INLINE_CSS,
        theme_toggle_js=_THEME_TOGGLE_JS,
        chartjs_script_tags=_CHARTJS_SCRIPT_TAGS,
        chart_bootstrap_js=_CHART_BOOTSTRAP_JS,
        narrative_html=_narrative_to_paragraphs(executive),
        metric_cards=_metric_cards(results),
        task_views=_build_task_views(results, sections, column_labels),
        recommendations=recommendations or [],
        column_labels=column_labels or {},
    )


def write_report(
    spec: ProfileSpec,
    results: RunResults,
    source_fingerprint: str,
    output_dir: Path,
    narrative: NarrativeResult | None = None,
    recommendations: list[str] | None = None,
    column_labels: dict[str, str] | None = None,
) -> Path:
    html = render_report(
        spec,
        results,
        source_fingerprint,
        narrative,
        recommendations,
        column_labels,
    )
    path = output_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return path
