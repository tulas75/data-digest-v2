"""Per-primitive HTML rendering: tables, cards, captions, chart specs.

Replaces the generic ``_findings_to_html`` walker for known primitives with
domain-aware partials that highlight significance, effect-size magnitude,
and the headline numbers that matter for each analysis. Unknown primitives
fall back to the generic walker.

Each primitive contributes four things:
  1. ``render(findings) -> str`` - the HTML body under its task heading.
  2. ``cards(findings) -> list[MetricCard]`` - curated cards for the
     top-of-report strip.
  3. ``caption(findings) -> str`` - a one-line ``<figcaption>`` printed
     under the primitive's chart.
  4. ``chart_spec(findings) -> dict | None`` - a Chart.js config the
     report embeds as a JSON ``<script>`` block. Returning ``None``
     suppresses the chart (e.g. for purely-tabular primitives).

All four are registered via the ``register()`` factory on a
``PrimitiveRenderer`` record, mirroring how analytical primitives
self-register.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    pass


class MetricCard(TypedDict):
    label: str
    value: str
    cls: str  # CSS class on the .card div, e.g. "card sig-pos"


RenderFn = Callable[[dict[str, Any]], str]
CardsFn = Callable[[dict[str, Any]], list[MetricCard]]
CaptionFn = Callable[[dict[str, Any]], str]
ChartSpecFn = Callable[[dict[str, Any]], dict[str, Any] | None]


def _no_chart(_: dict[str, Any]) -> dict[str, Any] | None:
    return None


@dataclass(frozen=True)
class PrimitiveRenderer:
    name: str
    render: RenderFn
    cards: CardsFn
    caption: CaptionFn
    chart_spec: ChartSpecFn = _no_chart


_REGISTRY: dict[str, PrimitiveRenderer] = {}


def register(r: PrimitiveRenderer) -> None:
    if r.name in _REGISTRY:
        raise ValueError(f"renderer {r.name!r} already registered")
    _REGISTRY[r.name] = r


def get(primitive: str) -> PrimitiveRenderer | None:
    return _REGISTRY.get(primitive)


def all_renderers() -> dict[str, PrimitiveRenderer]:
    return dict(_REGISTRY)


# ---------- formatters ----------


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "&mdash;"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    if isinstance(v, int):
        return str(v)
    return escape(str(v))


def _fmt_pct(v: Any, digits: int = 1) -> str:
    if v is None:
        return "&mdash;"
    return f"{float(v):.{digits}f}%"


def _sig_class(p_value: Any, alpha: Any = 0.05) -> str:
    """CSS class for a p-value: ``sig-pos`` if significant, ``muted`` otherwise."""
    try:
        if p_value is not None and float(p_value) < float(alpha or 0.05):
            return "sig-pos"
    except (TypeError, ValueError):
        pass
    return "muted"


def _effect_class(d: Any) -> str:
    """CSS class for Cohen's d magnitude. Conventional thresholds.

    ``|d| >= 0.8`` → large (sig-pos / sig-neg by sign)
    ``|d| >= 0.5`` → medium (sig-warn)
    otherwise → muted.
    """
    try:
        if d is None:
            return "muted"
        v = float(d)
    except (TypeError, ValueError):
        return "muted"
    if abs(v) >= 0.8:
        return "sig-pos" if v > 0 else "sig-neg"
    if abs(v) >= 0.5:
        return "sig-warn"
    return "muted"


def _trend_class(trend: Any) -> str:
    if trend == "improving":
        return "sig-pos"
    if trend == "declining":
        return "sig-neg"
    return "muted"


def _empty_caption(_: dict[str, Any]) -> str:
    return ""


# ---------- Chart.js helpers ----------
#
# All chart_spec functions return JSON-serialisable dicts shaped as Chart.js
# `Configuration` objects. The renderer dumps them with sort_keys=True so two
# runs on the same findings produce byte-identical script blocks (AC-1).

_CHART_PALETTE: tuple[str, ...] = (
    "#4f6df5", "#10b981", "#f59e0b", "#f43f5e",
    "#8b5cf6", "#06b6d4", "#ec4899", "#14b8a6",
)
_CHART_ACCENT = "#4f6df5"
_CHART_GREEN = "#10b981"
_CHART_RED = "#f43f5e"
_CHART_AMBER = "#f59e0b"
_CHART_MUTED = "#9ca3af"


def _color_for_index(i: int) -> str:
    return _CHART_PALETTE[i % len(_CHART_PALETTE)]


def _correlation_color(r: Any) -> str:
    """Map a correlation coefficient r in [-1, 1] to a colour string.

    Positive r -> blue with intensity = |r|. Negative r -> red with
    intensity = |r|. Near-zero values fade to a neutral light grey.
    """
    try:
        v = float(r)
    except (TypeError, ValueError):
        return "rgba(243, 244, 246, 1)"
    if v != v:  # NaN
        return "rgba(243, 244, 246, 1)"
    intensity = max(0.0, min(1.0, abs(v)))
    if v >= 0:
        # accent #4f6df5 = (79, 109, 245)
        return f"rgba(79, 109, 245, {intensity:.3f})"
    return f"rgba(244, 63, 94, {intensity:.3f})"


def _significance_color(p: Any, alpha: float = 0.05) -> str:
    """Colour for a corrected p-value cell. Significant cells use a green
    intensity proportional to -log10(p); non-significant cells fade out."""
    import math

    try:
        pv = float(p)
    except (TypeError, ValueError):
        return "rgba(243, 244, 246, 1)"
    if pv != pv or pv >= alpha:
        return "rgba(243, 244, 246, 1)"
    # cap at p=1e-6 so any value below that hits full intensity.
    intensity = max(0.2, min(1.0, -math.log10(max(pv, 1e-6)) / 6.0))
    return f"rgba(16, 185, 129, {intensity:.3f})"


def _chart_options(**extra: Any) -> dict[str, Any]:
    """Common Chart.js options merged with per-chart overrides."""
    base: dict[str, Any] = {
        "responsive": True,
        "maintainAspectRatio": False,
        "plugins": {
            "legend": {"display": True, "labels": {"font": {"size": 11}}},
            "tooltip": {"enabled": True},
        },
        "interaction": {"mode": "index", "intersect": False},
    }
    for k, v in extra.items():
        if k == "plugins" and isinstance(v, dict):
            base_plugins = dict(base["plugins"])
            base_plugins.update(v)
            base["plugins"] = base_plugins
        else:
            base[k] = v
    return base


def _label_col(d: dict[str, Any], col: Any) -> str:
    """Render a column name. If a label exists in the side-channel
    ``_column_labels`` dict, wrap it in an ``<abbr>`` so the user can
    hover for the full descriptor (e.g. ``q4`` -> question text).
    """
    name = "" if col is None else str(col)
    labels = d.get("_column_labels") or {}
    label = labels.get(name)
    if not label:
        return escape(name)
    return f'<abbr title="{escape(str(label))}">{escape(name)}</abbr>'


def _card(label: str, value: str, cls: str = "card") -> MetricCard:
    return {"label": label, "value": value, "cls": cls}


# =====================================================================
# prepare
# =====================================================================


def _prepare_render(f: dict[str, Any]) -> str:
    rb = f.get("rows_before")
    ra = f.get("rows_after")
    dropped = f.get("rows_dropped_na", 0)
    cols_dropped = f.get("columns_dropped") or []
    coercions = f.get("dtype_coercions") or {}
    parts = [
        '<table class="kv">',
        f"<tr><th>rows before</th><td>{_fmt(rb)}</td></tr>",
        f"<tr><th>rows after</th><td>{_fmt(ra)}</td></tr>",
        f"<tr><th>rows dropped (na)</th><td>{_fmt(dropped)}</td></tr>",
    ]
    if cols_dropped:
        parts.append(
            f"<tr><th>columns dropped</th><td>{escape(', '.join(cols_dropped))}</td></tr>"
        )
    if coercions:
        rendered = ", ".join(f"{escape(k)}&rarr;{escape(str(v))}" for k, v in coercions.items())
        parts.append(f"<tr><th>dtype coercions</th><td>{rendered}</td></tr>")
    parts.append("</table>")
    return "\n".join(parts)


def _prepare_cards(f: dict[str, Any]) -> list[MetricCard]:
    return [_card("rows", _fmt(f.get("rows_after")))]


register(PrimitiveRenderer("prepare", _prepare_render, _prepare_cards, _empty_caption))


# =====================================================================
# descriptive_stats
# =====================================================================


def _descriptive_render(f: dict[str, Any]) -> str:
    numeric = f.get("numeric") or {}
    categorical = f.get("categorical") or {}
    parts: list[str] = []

    if numeric:
        parts.append("<h3>numeric</h3>")
        parts.append(
            "<table><thead><tr>"
            "<th>column</th><th>count</th><th>missing</th><th>mean</th>"
            "<th>std</th><th>min</th><th>max</th>"
            "</tr></thead><tbody>"
        )
        for col, s in numeric.items():
            n_missing = s.get("n_missing") or 0
            count = s.get("count") or 0
            response_pct = (
                100.0 * count / (count + n_missing)
                if (count + n_missing) > 0
                else 100.0
            )
            miss_cls = "sig-warn" if n_missing else "muted"
            miss_cell = (
                f'<span class="{miss_cls}">{n_missing} '
                f'({_fmt_pct(100.0 - response_pct)})</span>'
            )
            parts.append(
                "<tr>"
                f"<td>{_label_col(f, col)}</td>"
                f"<td>{_fmt(count)}</td>"
                f"<td>{miss_cell}</td>"
                f"<td>{_fmt(s.get('mean'))}</td>"
                f"<td>{_fmt(s.get('std'))}</td>"
                f"<td>{_fmt(s.get('min'))}</td>"
                f"<td>{_fmt(s.get('max'))}</td>"
                "</tr>"
            )
        parts.append("</tbody></table>")

    if categorical:
        parts.append("<h3>categorical</h3>")
        parts.append(
            "<table><thead><tr>"
            "<th>column</th><th>count</th><th>unique</th><th>top</th>"
            "</tr></thead><tbody>"
        )
        for col, s in categorical.items():
            top_values = s.get("top_values") or []
            top_str = ", ".join(
                f"{escape(str(v.get('value')))} ({v.get('count')})"
                for v in top_values[:3]
            )
            parts.append(
                "<tr>"
                f"<td>{_label_col(f, col)}</td>"
                f"<td>{_fmt(s.get('count'))}</td>"
                f"<td>{_fmt(s.get('n_unique'))}</td>"
                f"<td>{top_str or '&mdash;'}</td>"
                "</tr>"
            )
        parts.append("</tbody></table>")

    return "\n".join(parts) if parts else '<span class="empty">(empty)</span>'


def _descriptive_cards(f: dict[str, Any]) -> list[MetricCard]:
    numeric = f.get("numeric") or {}
    cat = f.get("categorical") or {}
    cards: list[MetricCard] = [
        _card("numeric cols", _fmt(len(numeric))),
        _card("categorical cols", _fmt(len(cat))),
    ]
    return cards


def _descriptive_caption(f: dict[str, Any]) -> str:
    n = len(f.get("numeric") or {})
    c = len(f.get("categorical") or {})
    return f"{n} numeric columns, {c} categorical columns."


register(
    PrimitiveRenderer(
        "descriptive_stats",
        _descriptive_render,
        _descriptive_cards,
        _descriptive_caption,
    )
)


# =====================================================================
# correlate
# =====================================================================


def _correlate_render(f: dict[str, Any]) -> str:
    pairs = f.get("pairs") or []
    method = f.get("method") or ""
    if not pairs:
        return '<span class="empty">(no pairs)</span>'
    parts = [f"<p class=\"meta\">method: {escape(str(method))}</p>"]
    parts.append(
        "<table><thead><tr><th>a</th><th>b</th><th>r</th><th>n</th></tr></thead><tbody>"
    )
    for p in pairs:
        r = p.get("r")
        try:
            r_f = float(r) if r is not None else 0.0
        except (TypeError, ValueError):
            r_f = 0.0
        cls = "sig-pos" if r_f >= 0.5 else ("sig-neg" if r_f <= -0.5 else "muted")
        parts.append(
            "<tr>"
            f"<td>{_label_col(f, p.get('col_a'))}</td>"
            f"<td>{_label_col(f, p.get('col_b'))}</td>"
            f'<td class="{cls}">{_fmt(r)}</td>'
            f"<td>{_fmt(p.get('n'))}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")
    return "\n".join(parts)


def _correlate_cards(f: dict[str, Any]) -> list[MetricCard]:
    pairs = f.get("pairs") or []
    if not pairs:
        return []
    # Pick the strongest by |r|.
    top = max(pairs, key=lambda p: abs(p.get("r") or 0))
    label = f"top |r| {escape(str(top.get('col_a')))}-{escape(str(top.get('col_b')))}"
    return [_card(label, _fmt(top.get("r")))]


def _correlate_caption(f: dict[str, Any]) -> str:
    pairs = f.get("pairs") or []
    if not pairs:
        return "no correlation pairs."
    top = max(pairs, key=lambda p: abs(p.get("r") or 0))
    return (
        f"{len(pairs)} pairs; strongest "
        f"{top.get('col_a')}-{top.get('col_b')} r={_fmt(top.get('r'), 3)}."
    )


def _correlate_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    """Heatmap of pairwise correlations using the Matrix plugin."""
    pairs = f.get("pairs") or []
    if not pairs:
        return None
    columns: list[str] = []
    seen: set[str] = set()
    for p in pairs:
        for c in (p.get("col_a"), p.get("col_b")):
            if c is None:
                continue
            cs = str(c)
            if cs not in seen:
                seen.add(cs)
                columns.append(cs)
    columns.sort()
    matrix: dict[tuple[str, str], float] = {}
    for p in pairs:
        a = str(p.get("col_a"))
        b = str(p.get("col_b"))
        try:
            r = float(p.get("r"))
        except (TypeError, ValueError):
            continue
        matrix[(a, b)] = r
        matrix[(b, a)] = r
    for c in columns:
        matrix[(c, c)] = 1.0
    cells: list[dict[str, Any]] = []
    colors: list[str] = []
    for x in columns:
        for y in columns:
            r_val = matrix.get((x, y))
            cells.append({"x": x, "y": y, "v": r_val if r_val is not None else 0})
            colors.append(_correlation_color(r_val))
    return {
        "type": "matrix",
        "data": {
            "datasets": [
                {
                    "label": str(f.get("method") or "correlation"),
                    "data": cells,
                    "backgroundColor": colors,
                    "borderWidth": 1,
                    "borderColor": "rgba(0,0,0,0.05)",
                }
            ]
        },
        "options": _chart_options(
            plugins={"legend": {"display": False}},
            scales={
                "x": {"type": "category", "labels": columns, "ticks": {"font": {"size": 10}}, "grid": {"display": False}},
                "y": {"type": "category", "labels": list(reversed(columns)), "ticks": {"font": {"size": 10}}, "grid": {"display": False}, "offset": True},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "correlate",
        _correlate_render,
        _correlate_cards,
        _correlate_caption,
        chart_spec=_correlate_chart_spec,
    )
)


# =====================================================================
# compare_groups
# =====================================================================


def _compare_groups_render(f: dict[str, Any]) -> str:
    groups = f.get("groups") or []
    sig = f.get("significant")
    p_value = f.get("p_value")
    test = f.get("test_used")
    statistic = f.get("statistic")
    alpha = f.get("alpha", 0.05)

    sig_cls = "sig-pos" if sig else "muted"
    head = (
        '<table class="kv">'
        f"<tr><th>value column</th><td>{_label_col(f, f.get('value_column'))}</td></tr>"
        f"<tr><th>group column</th><td>{_label_col(f, f.get('group_column'))}</td></tr>"
        f"<tr><th>test</th><td>{escape(str(test or ''))}</td></tr>"
        f"<tr><th>statistic</th><td>{_fmt(statistic)}</td></tr>"
        f'<tr><th>p-value</th><td><span class="{sig_cls}">{_fmt(p_value, 6)}</span> '
        f'(&alpha;={_fmt(alpha)})</td></tr>'
        f'<tr><th>significant</th><td><span class="{sig_cls}">{sig}</span></td></tr>'
        "</table>"
    )

    rows = ["<h3>group means</h3><table><thead><tr>"
            "<th>group</th><th>n</th><th>mean</th><th>std</th><th>median</th>"
            "</tr></thead><tbody>"]
    sorted_groups = sorted(groups, key=lambda g: g.get("mean") or 0.0, reverse=True)
    if sorted_groups:
        max_mean = sorted_groups[0].get("mean")
        min_mean = sorted_groups[-1].get("mean")
    else:
        max_mean = min_mean = None
    for g in sorted_groups:
        m = g.get("mean")
        cls = ""
        if sig and m == max_mean:
            cls = "sig-pos"
        elif sig and m == min_mean:
            cls = "sig-neg"
        prefix = f'<tr class="{cls}">' if cls else "<tr>"
        rows.append(
            prefix
            + f"<td>{escape(str(g.get('name')))}</td>"
            + f"<td>{_fmt(g.get('n'))}</td>"
            + f"<td>{_fmt(m)}</td>"
            + f"<td>{_fmt(g.get('std'))}</td>"
            + f"<td>{_fmt(g.get('median'))}</td>"
            + "</tr>"
        )
    rows.append("</tbody></table>")
    return head + "\n" + "\n".join(rows)


def _compare_groups_cards(f: dict[str, Any]) -> list[MetricCard]:
    sig = f.get("significant")
    cls = "card sig-pos" if sig else "card muted"
    test = f.get("test_used") or "test"
    return [
        _card(f"{test} p", _fmt(f.get("p_value"), 4), cls=cls),
        _card("groups", _fmt(len(f.get("groups") or []))),
    ]


def _compare_groups_caption(f: dict[str, Any]) -> str:
    test = f.get("test_used") or "test"
    return (
        f"{test} statistic={_fmt(f.get('statistic'), 3)}, "
        f"p={_fmt(f.get('p_value'), 4)} across "
        f"{len(f.get('groups') or [])} groups."
    )


def _compare_groups_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    groups = f.get("groups") or []
    if not groups:
        return None
    sorted_groups = sorted(groups, key=lambda g: g.get("mean") or 0.0, reverse=True)
    labels = [str(g.get("name")) for g in sorted_groups]
    means = [g.get("mean") for g in sorted_groups]
    stds = [g.get("std") or 0.0 for g in sorted_groups]
    return {
        "type": "bar",
        "data": {
            "labels": labels,
            "datasets": [
                {
                    "label": str(f.get("value_column") or "mean"),
                    "data": means,
                    "backgroundColor": _CHART_ACCENT,
                    "borderColor": _CHART_ACCENT,
                    "borderWidth": 0,
                    "errorBars": [
                        {"plus": s, "minus": s} for s in stds
                    ],
                }
            ],
        },
        "options": _chart_options(
            plugins={"legend": {"display": False}},
            scales={
                "y": {
                    "title": {"display": True, "text": str(f.get("value_column") or "")},
                    "beginAtZero": False,
                },
                "x": {"ticks": {"autoSkip": False, "font": {"size": 10}}},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "compare_groups",
        _compare_groups_render,
        _compare_groups_cards,
        _compare_groups_caption,
        chart_spec=_compare_groups_chart_spec,
    )
)


# =====================================================================
# profile_groups
# =====================================================================


def _profile_groups_render(f: dict[str, Any]) -> str:
    groups = f.get("groups") or []
    feature_columns = f.get("feature_columns") or []
    if not groups:
        return '<span class="empty">(no groups)</span>'

    parts = [
        f'<p class="meta">group column: '
        f'<code>{escape(str(f.get("group_column") or ""))}</code></p>'
    ]

    parts.append("<table><thead><tr><th>group</th><th>n</th>")
    for c in feature_columns:
        parts.append(f"<th>{_label_col(f, c)}</th>")
    parts.append("</tr></thead><tbody>")
    for g in groups:
        parts.append(f"<tr><td>{escape(str(g.get('name')))}</td><td>{_fmt(g.get('n'))}</td>")
        feats = g.get("features") or {}
        for c in feature_columns:
            fp = feats.get(c) or {}
            d = fp.get("effect_size_vs_overall")
            cls = _effect_class(d)
            mean = fp.get("mean")
            cell = (
                f'<span class="{cls}" title="Cohen\'s d={_fmt(d, 3)}">'
                f'{_fmt(mean, 3)}</span>'
            )
            parts.append(f"<td>{cell}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    parts.append(
        '<p class="meta">Cell colour reflects |Cohen\'s d| vs overall: '
        '<span class="sig-pos">large positive</span>, '
        '<span class="sig-neg">large negative</span>, '
        '<span class="sig-warn">medium</span>.</p>'
    )
    return "\n".join(parts)


def _profile_groups_cards(f: dict[str, Any]) -> list[MetricCard]:
    groups = f.get("groups") or []
    notable: list[tuple[str, str, float]] = []
    for g in groups:
        for feat, fp in (g.get("features") or {}).items():
            d = fp.get("effect_size_vs_overall")
            try:
                if d is not None:
                    notable.append((g.get("name") or "?", feat, float(d)))
            except (TypeError, ValueError):
                continue
    cards: list[MetricCard] = [_card("groups", _fmt(len(groups)))]
    if notable:
        notable.sort(key=lambda x: abs(x[2]), reverse=True)
        name, feat, d = notable[0]
        cls = "card " + _effect_class(d)
        cards.append(_card(f"top |d| {name}/{feat}", _fmt(d, 3), cls=cls))
    return cards


def _profile_groups_caption(f: dict[str, Any]) -> str:
    n = len(f.get("groups") or [])
    feats = len(f.get("feature_columns") or [])
    return f"{n} groups across {feats} features; cell colour = |Cohen's d|."


def _profile_groups_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    groups = f.get("groups") or []
    if not groups:
        return None
    labels = [str(g.get("name")) for g in groups]
    sizes = [g.get("n") or 0 for g in groups]
    return {
        "type": "bar",
        "data": {
            "labels": labels,
            "datasets": [
                {
                    "label": "n",
                    "data": sizes,
                    "backgroundColor": _CHART_ACCENT,
                }
            ],
        },
        "options": _chart_options(
            plugins={"legend": {"display": False}},
            scales={
                "y": {"beginAtZero": True, "title": {"display": True, "text": "count"}},
                "x": {"ticks": {"autoSkip": False, "font": {"size": 10}}},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "profile_groups",
        _profile_groups_render,
        _profile_groups_cards,
        _profile_groups_caption,
        chart_spec=_profile_groups_chart_spec,
    )
)


# =====================================================================
# segment_kmeans
# =====================================================================


def _segment_kmeans_render(f: dict[str, Any]) -> str:
    sizes = f.get("cluster_sizes") or []
    centers = f.get("cluster_centers") or []
    features = f.get("features") or []
    parts = [
        '<table class="kv">'
        f"<tr><th>k</th><td>{_fmt(f.get('k'))}</td></tr>"
        f"<tr><th>silhouette</th><td>{_fmt(f.get('silhouette'), 3)}</td></tr>"
        f"<tr><th>inertia</th><td>{_fmt(f.get('inertia'))}</td></tr>"
        f"<tr><th>features</th><td>{escape(', '.join(features))}</td></tr>"
        "</table>"
    ]
    if centers:
        parts.append("<h3>centroids</h3>")
        parts.append("<table><thead><tr><th>cluster</th><th>n</th>")
        for c in features:
            parts.append(f"<th>{escape(c)}</th>")
        parts.append("</tr></thead><tbody>")
        for idx, center in enumerate(centers):
            n = sizes[idx] if idx < len(sizes) else None
            parts.append(f"<tr><td>{idx}</td><td>{_fmt(n)}</td>")
            for v in center:
                parts.append(f"<td>{_fmt(v, 3)}</td>")
            parts.append("</tr>")
        parts.append("</tbody></table>")
    return "\n".join(parts)


def _segment_kmeans_cards(f: dict[str, Any]) -> list[MetricCard]:
    sil = f.get("silhouette")
    sil_cls = "card"
    try:
        if sil is not None:
            v = float(sil)
            sil_cls = "card sig-pos" if v >= 0.5 else (
                "card sig-warn" if v >= 0.25 else "card muted"
            )
    except (TypeError, ValueError):
        pass
    cards = [_card("k", _fmt(f.get("k")))]
    if sil is not None:
        cards.append(_card("silhouette", _fmt(sil, 3), cls=sil_cls))
    return cards


def _segment_kmeans_caption(f: dict[str, Any]) -> str:
    return (
        f"k={f.get('k')}, silhouette={_fmt(f.get('silhouette'), 3)}, "
        f"inertia={_fmt(f.get('inertia'))}."
    )


def _segment_kmeans_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    points = f.get("points") or []
    if not points:
        return None
    by_cluster: dict[int, list[dict[str, float]]] = {}
    for pt in points:
        cid = int(pt.get("cluster") or 0)
        by_cluster.setdefault(cid, []).append(
            {"x": float(pt.get("pc1") or 0.0), "y": float(pt.get("pc2") or 0.0)}
        )
    datasets: list[dict[str, Any]] = []
    for cid in sorted(by_cluster):
        datasets.append(
            {
                "label": f"cluster {cid}",
                "data": by_cluster[cid],
                "backgroundColor": _color_for_index(cid),
                "borderColor": _color_for_index(cid),
                "pointRadius": 3,
                "showLine": False,
            }
        )
    return {
        "type": "scatter",
        "data": {"datasets": datasets},
        "options": _chart_options(
            plugins={"legend": {"display": True}},
            scales={
                "x": {"title": {"display": True, "text": "PC1"}, "ticks": {"font": {"size": 10}}},
                "y": {"title": {"display": True, "text": "PC2"}, "ticks": {"font": {"size": 10}}},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "segment_kmeans",
        _segment_kmeans_render,
        _segment_kmeans_cards,
        _segment_kmeans_caption,
        chart_spec=_segment_kmeans_chart_spec,
    )
)


# =====================================================================
# forecast_arima
# =====================================================================


def _forecast_arima_render(f: dict[str, Any]) -> str:
    forecast = f.get("forecast") or []
    parts = [
        '<table class="kv">'
        f"<tr><th>value column</th><td>{escape(str(f.get('value_column') or ''))}</td></tr>"
        f"<tr><th>horizon</th><td>{_fmt(f.get('horizon'))}</td></tr>"
        f"<tr><th>order</th><td>{escape(str(f.get('order') or ''))}</td></tr>"
        f"<tr><th>AIC</th><td>{_fmt(f.get('aic'))}</td></tr>"
        f"<tr><th>BIC</th><td>{_fmt(f.get('bic'))}</td></tr>"
        f"<tr><th>RMSE (train)</th><td>{_fmt(f.get('rmse_train'))}</td></tr>"
        "</table>"
    ]
    if forecast:
        parts.append("<h3>forecast</h3>")
        parts.append(
            "<table><thead><tr><th>timestamp</th>"
            "<th>mean</th><th>lower 95</th><th>upper 95</th>"
            "</tr></thead><tbody>"
        )
        for p in forecast:
            parts.append(
                "<tr>"
                f"<td>{escape(str(p.get('timestamp')))}</td>"
                f"<td>{_fmt(p.get('mean'))}</td>"
                f"<td>{_fmt(p.get('lower_95'))}</td>"
                f"<td>{_fmt(p.get('upper_95'))}</td>"
                "</tr>"
            )
        parts.append("</tbody></table>")
    return "\n".join(parts)


def _forecast_arima_cards(f: dict[str, Any]) -> list[MetricCard]:
    return [
        _card("horizon", _fmt(f.get("horizon"))),
        _card("RMSE", _fmt(f.get("rmse_train"), 3)),
    ]


def _forecast_arima_caption(f: dict[str, Any]) -> str:
    forecast = f.get("forecast") or []
    last = forecast[-1] if forecast else None
    if last is None:
        return f"ARIMA{f.get('order')} forecast horizon={f.get('horizon')}."
    return (
        f"ARIMA{f.get('order')} → {f.get('horizon')} steps; "
        f"final mean={_fmt(last.get('mean'), 3)} "
        f"[{_fmt(last.get('lower_95'), 3)}, {_fmt(last.get('upper_95'), 3)}]."
    )


def _forecast_arima_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    forecast = f.get("forecast") or []
    history = f.get("history") or []
    if not forecast and not history:
        return None
    history_pts = [
        {"x": str(p.get("timestamp")), "y": p.get("value")} for p in history
    ]
    forecast_pts = [
        {"x": str(p.get("timestamp")), "y": p.get("mean")} for p in forecast
    ]
    upper_pts = [
        {"x": str(p.get("timestamp")), "y": p.get("upper_95")} for p in forecast
    ]
    lower_pts = [
        {"x": str(p.get("timestamp")), "y": p.get("lower_95")} for p in forecast
    ]
    datasets: list[dict[str, Any]] = []
    if history_pts:
        datasets.append(
            {
                "label": str(f.get("value_column") or "history"),
                "data": history_pts,
                "borderColor": _CHART_MUTED,
                "backgroundColor": "rgba(156,163,175,0.05)",
                "borderWidth": 1.5,
                "pointRadius": 0,
                "fill": False,
                "tension": 0.0,
            }
        )
    if forecast_pts:
        datasets.append(
            {
                "label": "forecast",
                "data": forecast_pts,
                "borderColor": _CHART_ACCENT,
                "backgroundColor": "rgba(79,109,245,0.0)",
                "borderWidth": 2,
                "pointRadius": 2,
                "fill": False,
                "tension": 0.0,
            }
        )
        datasets.append(
            {
                "label": "upper 95",
                "data": upper_pts,
                "borderColor": "rgba(79,109,245,0.3)",
                "backgroundColor": "rgba(79,109,245,0.15)",
                "borderWidth": 0,
                "pointRadius": 0,
                "fill": "+1",
                "tension": 0.0,
            }
        )
        datasets.append(
            {
                "label": "lower 95",
                "data": lower_pts,
                "borderColor": "rgba(79,109,245,0.3)",
                "backgroundColor": "rgba(0,0,0,0)",
                "borderWidth": 0,
                "pointRadius": 0,
                "fill": False,
                "tension": 0.0,
            }
        )
    return {
        "type": "line",
        "data": {"datasets": datasets},
        "options": _chart_options(
            plugins={"legend": {"display": True}},
            scales={
                "x": {"type": "category", "ticks": {"autoSkip": True, "maxTicksLimit": 12, "font": {"size": 10}}},
                "y": {"title": {"display": True, "text": str(f.get("value_column") or "")}},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "forecast_arima",
        _forecast_arima_render,
        _forecast_arima_cards,
        _forecast_arima_caption,
        chart_spec=_forecast_arima_chart_spec,
    )
)


# =====================================================================
# detect_outliers
# =====================================================================


def _detect_outliers_render(f: dict[str, Any]) -> str:
    pct = f.get("outlier_pct") or 0.0
    try:
        pct_f = float(pct)
    except (TypeError, ValueError):
        pct_f = 0.0
    cls = "sig-warn" if pct_f >= 5 else ("sig-neg" if pct_f >= 10 else "muted")
    return (
        '<table class="kv">'
        f"<tr><th>column</th><td>{escape(str(f.get('column') or ''))}</td></tr>"
        f"<tr><th>method</th><td>{escape(str(f.get('method') or ''))}</td></tr>"
        f"<tr><th>n total</th><td>{_fmt(f.get('n_total'))}</td></tr>"
        f"<tr><th>n outliers</th><td>{_fmt(f.get('n_outliers'))}</td></tr>"
        f"<tr><th>outlier %</th>"
        f'<td><span class="{cls}">{_fmt(pct, 3)}%</span></td></tr>'
        f"<tr><th>bounds</th>"
        f"<td>[{_fmt(f.get('lower_bound'))}, {_fmt(f.get('upper_bound'))}]</td></tr>"
        f"<tr><th>inlier mean</th><td>{_fmt(f.get('inlier_mean'))}</td></tr>"
        f"<tr><th>outlier mean</th><td>{_fmt(f.get('outlier_mean'))}</td></tr>"
        "</table>"
    )


def _detect_outliers_cards(f: dict[str, Any]) -> list[MetricCard]:
    n = f.get("n_outliers", 0)
    pct = f.get("outlier_pct") or 0.0
    try:
        pct_f = float(pct)
    except (TypeError, ValueError):
        pct_f = 0.0
    cls = "card sig-neg" if pct_f >= 10 else ("card sig-warn" if pct_f >= 5 else "card")
    return [_card("outliers", f"{n} ({_fmt(pct, 3)}%)", cls=cls)]


def _detect_outliers_caption(f: dict[str, Any]) -> str:
    return (
        f"{f.get('method')} on {escape(str(f.get('column') or ''))}: "
        f"{f.get('n_outliers')}/{f.get('n_total')} "
        f"({_fmt(f.get('outlier_pct'), 3)}%) flagged."
    )


def _detect_outliers_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    points = f.get("points") or []
    if not points:
        return None
    inliers: list[dict[str, float]] = []
    outliers: list[dict[str, float]] = []
    for i, pt in enumerate(points):
        item = {"x": float(i), "y": float(pt.get("value") or 0.0)}
        if pt.get("is_outlier"):
            outliers.append(item)
        else:
            inliers.append(item)
    datasets: list[dict[str, Any]] = [
        {
            "label": "inlier",
            "data": inliers,
            "backgroundColor": _CHART_MUTED,
            "pointRadius": 3,
            "showLine": False,
        },
        {
            "label": "outlier",
            "data": outliers,
            "backgroundColor": _CHART_RED,
            "pointRadius": 4,
            "showLine": False,
        },
    ]
    annotations: dict[str, Any] = {}
    if (lo := f.get("lower_bound")) is not None:
        annotations["lower"] = {"value": lo, "color": _CHART_RED}
    if (hi := f.get("upper_bound")) is not None:
        annotations["upper"] = {"value": hi, "color": _CHART_RED}
    return {
        "type": "scatter",
        "data": {"datasets": datasets},
        "options": _chart_options(
            plugins={"legend": {"display": True}},
            scales={
                "x": {"title": {"display": True, "text": "sample index"}},
                "y": {"title": {"display": True, "text": str(f.get("column") or "")}},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "detect_outliers",
        _detect_outliers_render,
        _detect_outliers_cards,
        _detect_outliers_caption,
        chart_spec=_detect_outliers_chart_spec,
    )
)


# =====================================================================
# trend_detection
# =====================================================================


def _trend_render(f: dict[str, Any]) -> str:
    groups = f.get("groups") or []
    parts = [
        '<table class="kv">'
        f"<tr><th>value column</th><td>{escape(str(f.get('value_column') or ''))}</td></tr>"
        f"<tr><th>time column</th><td>{escape(str(f.get('time_column') or ''))}</td></tr>"
        f"<tr><th>&alpha;</th><td>{_fmt(f.get('alpha'))}</td></tr>"
        "</table>"
    ]
    if groups:
        parts.append(
            "<table><thead><tr>"
            "<th>group</th><th>n</th><th>slope</th>"
            "<th>p-value</th><th>r</th><th>trend</th>"
            "</tr></thead><tbody>"
        )
        for g in groups:
            tcls = _trend_class(g.get("trend"))
            scls = _sig_class(g.get("p_value"), f.get("alpha"))
            parts.append(
                "<tr>"
                f"<td>{escape(str(g.get('name')))}</td>"
                f"<td>{_fmt(g.get('n'))}</td>"
                f"<td>{_fmt(g.get('slope'), 6)}</td>"
                f'<td><span class="{scls}">{_fmt(g.get("p_value"), 4)}</span></td>'
                f"<td>{_fmt(g.get('r_value'), 3)}</td>"
                f'<td><span class="{tcls}">{escape(str(g.get("trend") or ""))}</span></td>'
                "</tr>"
            )
        parts.append("</tbody></table>")
    return "\n".join(parts)


def _trend_cards(f: dict[str, Any]) -> list[MetricCard]:
    groups = f.get("groups") or []
    improving = sum(1 for g in groups if g.get("trend") == "improving")
    declining = sum(1 for g in groups if g.get("trend") == "declining")
    return [
        _card("improving", str(improving), cls="card sig-pos"),
        _card("declining", str(declining), cls="card sig-neg"),
        _card("groups", str(len(groups))),
    ]


def _trend_caption(f: dict[str, Any]) -> str:
    groups = f.get("groups") or []
    improving = sum(1 for g in groups if g.get("trend") == "improving")
    declining = sum(1 for g in groups if g.get("trend") == "declining")
    stable = sum(1 for g in groups if g.get("trend") == "stable")
    return (
        f"{improving} improving, {declining} declining, {stable} stable "
        f"(&alpha;={_fmt(f.get('alpha'))})."
    )


def _trend_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    groups = f.get("groups") or []
    if not groups:
        return None
    datasets: list[dict[str, Any]] = []
    for i, g in enumerate(groups):
        color = _color_for_index(i)
        pts = g.get("points") or []
        scatter_data = [
            {"x": str(p.get("timestamp")), "y": float(p.get("value") or 0.0)}
            for p in pts
        ]
        datasets.append(
            {
                "label": str(g.get("name") or f"group {i}"),
                "data": scatter_data,
                "backgroundColor": color,
                "borderColor": color,
                "pointRadius": 3,
                "showLine": False,
            }
        )
        # Per-group regression line: two endpoints from x range mapped via slope/intercept.
        # The slope was fit on integer-nanosecond timestamps; reconstruct y from raw x ints.
        if pts:
            slope = float(g.get("slope") or 0.0)
            intercept = float(g.get("intercept") or 0.0)
            import pandas as _pd

            xs = [_pd.Timestamp(p.get("timestamp")).value for p in pts]
            x_min, x_max = min(xs), max(xs)
            line_data = [
                {"x": _pd.Timestamp(x_min).isoformat(), "y": slope * x_min + intercept},
                {"x": _pd.Timestamp(x_max).isoformat(), "y": slope * x_max + intercept},
            ]
            datasets.append(
                {
                    "type": "line",
                    "label": f"{g.get('name')} fit",
                    "data": line_data,
                    "borderColor": color,
                    "backgroundColor": "rgba(0,0,0,0)",
                    "borderDash": [4, 4],
                    "borderWidth": 1.5,
                    "pointRadius": 0,
                    "fill": False,
                }
            )
    return {
        "type": "scatter",
        "data": {"datasets": datasets},
        "options": _chart_options(
            plugins={"legend": {"display": len(groups) > 1}},
            scales={
                "x": {"type": "category", "ticks": {"autoSkip": True, "maxTicksLimit": 10, "font": {"size": 10}}},
                "y": {"title": {"display": True, "text": str(f.get("value_column") or "")}},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "trend_detection",
        _trend_render,
        _trend_cards,
        _trend_caption,
        chart_spec=_trend_chart_spec,
    )
)


# =====================================================================
# time_series_profile
# =====================================================================


def _ts_profile_render(f: dict[str, Any]) -> str:
    stationary = f.get("is_stationary")
    cls = "sig-pos" if stationary else "sig-warn"
    return (
        '<table class="kv">'
        f"<tr><th>value column</th><td>{escape(str(f.get('value_column') or ''))}</td></tr>"
        f"<tr><th>frequency</th><td>{escape(str(f.get('freq') or '—'))}</td></tr>"
        f"<tr><th>n observations</th><td>{_fmt(f.get('n_observations'))}</td></tr>"
        f"<tr><th>n missing</th><td>{_fmt(f.get('n_missing_under_freq'))}</td></tr>"
        f"<tr><th>span</th>"
        f"<td>{escape(str(f.get('start') or '—'))} &rarr; "
        f"{escape(str(f.get('end') or '—'))}</td></tr>"
        f"<tr><th>mean / std</th>"
        f"<td>{_fmt(f.get('mean'))} / {_fmt(f.get('std'))}</td></tr>"
        f"<tr><th>min / max</th>"
        f"<td>{_fmt(f.get('min'))} / {_fmt(f.get('max'))}</td></tr>"
        f'<tr><th>stationary (ADF)</th>'
        f'<td><span class="{cls}">{stationary}</span> '
        f"(p={_fmt(f.get('adf_pvalue'), 4)})</td></tr>"
        f"<tr><th>seasonality lag</th>"
        f"<td>{_fmt(f.get('seasonality_lag'))} "
        f"(autocorr={_fmt(f.get('seasonality_autocorr'), 3)})</td></tr>"
        "</table>"
    )


def _ts_profile_cards(f: dict[str, Any]) -> list[MetricCard]:
    stationary = f.get("is_stationary")
    cls = "card sig-pos" if stationary else "card sig-warn"
    cards = [_card("stationary", str(stationary), cls=cls)]
    miss = f.get("n_missing_under_freq")
    if miss:
        cards.append(_card("missing", _fmt(miss), cls="card sig-warn"))
    return cards


def _ts_profile_caption(f: dict[str, Any]) -> str:
    return (
        f"{f.get('n_observations')} obs at freq={f.get('freq') or '—'}; "
        f"stationary={f.get('is_stationary')} (ADF p="
        f"{_fmt(f.get('adf_pvalue'), 4)})."
    )


def _ts_profile_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    series = f.get("series") or []
    if not series:
        return None
    value_pts = [
        {"x": str(p.get("timestamp")), "y": p.get("value")}
        for p in series
        if p.get("value") is not None
    ]
    rolling_pts = [
        {"x": str(p.get("timestamp")), "y": p.get("rolling")}
        for p in series
        if p.get("rolling") is not None
    ]
    return {
        "type": "line",
        "data": {
            "datasets": [
                {
                    "label": str(f.get("value_column") or "value"),
                    "data": value_pts,
                    "borderColor": _CHART_ACCENT,
                    "backgroundColor": "rgba(79,109,245,0.05)",
                    "borderWidth": 1,
                    "pointRadius": 0,
                    "fill": False,
                    "tension": 0.0,
                },
                {
                    "label": "rolling mean",
                    "data": rolling_pts,
                    "borderColor": _CHART_GREEN,
                    "backgroundColor": "rgba(0,0,0,0)",
                    "borderWidth": 2,
                    "pointRadius": 0,
                    "fill": False,
                    "tension": 0.0,
                },
            ]
        },
        "options": _chart_options(
            plugins={"legend": {"display": True}},
            scales={
                "x": {"type": "category", "ticks": {"autoSkip": True, "maxTicksLimit": 12, "font": {"size": 10}}},
                "y": {"title": {"display": True, "text": str(f.get("value_column") or "")}},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "time_series_profile",
        _ts_profile_render,
        _ts_profile_cards,
        _ts_profile_caption,
        chart_spec=_ts_profile_chart_spec,
    )
)


# =====================================================================
# keyword_themes
# =====================================================================


def _keyword_themes_render(f: dict[str, Any]) -> str:
    themes = f.get("themes") or []
    if not themes:
        return '<span class="empty">(no themes matched)</span>'
    parts = [
        '<table><thead><tr>'
        "<th>theme</th><th>count</th><th>%</th><th>example quotes</th>"
        "</tr></thead><tbody>"
    ]
    for t in themes:
        quotes = t.get("quotes") or []
        quote_html = "<br>".join(f"“{escape(q)}”" for q in quotes)
        if not quote_html:
            quote_html = '<span class="muted">&mdash;</span>'
        parts.append(
            "<tr>"
            f"<td>{escape(str(t.get('theme')))}</td>"
            f"<td>{_fmt(t.get('count'))}</td>"
            f"<td>{_fmt(t.get('pct'), 3)}%</td>"
            f"<td>{quote_html}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")

    by_group = f.get("by_group") or []
    if by_group:
        parts.append("<h3>by group</h3>")
        # Wide matrix of group x theme counts.
        theme_names = sorted({t.get("theme") for g in by_group for t in (g.get("themes") or [])})
        parts.append("<table><thead><tr><th>group</th><th>n</th>")
        for tn in theme_names:
            parts.append(f"<th>{escape(str(tn))}</th>")
        parts.append("</tr></thead><tbody>")
        for g in by_group:
            row_themes = {t.get("theme"): t for t in (g.get("themes") or [])}
            parts.append(
                f"<tr><td>{escape(str(g.get('name')))}</td>"
                f"<td>{_fmt(g.get('n'))}</td>"
            )
            for tn in theme_names:
                tc = row_themes.get(tn) or {}
                count = tc.get("count") or 0
                pct = tc.get("pct") or 0.0
                cls = "sig-pos" if isinstance(pct, (int, float)) and pct >= 25 else "muted"
                parts.append(
                    f'<td><span class="{cls}">{count}</span> '
                    f"<span class=\"muted\">({_fmt(pct, 2)}%)</span></td>"
                )
            parts.append("</tr>")
        parts.append("</tbody></table>")
    return "\n".join(parts)


def _keyword_themes_cards(f: dict[str, Any]) -> list[MetricCard]:
    themes = f.get("themes") or []
    n_responses = f.get("n_responses") or 0
    cards = [_card("responses", _fmt(n_responses))]
    if themes:
        top = themes[0]
        cards.append(
            _card(
                f"top theme: {escape(str(top.get('theme')))}",
                f"{top.get('count')} ({_fmt(top.get('pct'), 2)}%)",
                cls="card sig-pos",
            )
        )
    return cards


def _keyword_themes_caption(f: dict[str, Any]) -> str:
    themes = f.get("themes") or []
    n = f.get("n_responses") or 0
    if not themes:
        return f"{n} responses; no themes matched."
    top = themes[0]
    return (
        f"{n} responses; top theme '{top.get('theme')}' = {top.get('count')} "
        f"({_fmt(top.get('pct'), 2)}%)."
    )


def _keyword_themes_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    themes = f.get("themes") or []
    if not themes:
        return None
    labels = [str(t.get("theme")) for t in themes]
    counts = [t.get("count") or 0 for t in themes]
    return {
        "type": "bar",
        "data": {
            "labels": labels,
            "datasets": [
                {
                    "label": "responses",
                    "data": counts,
                    "backgroundColor": [_color_for_index(i) for i in range(len(themes))],
                }
            ],
        },
        "options": _chart_options(
            indexAxis="y",
            plugins={"legend": {"display": False}},
            scales={
                "x": {"beginAtZero": True, "title": {"display": True, "text": "responses"}},
                "y": {"ticks": {"autoSkip": False, "font": {"size": 11}}},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "keyword_themes",
        _keyword_themes_render,
        _keyword_themes_cards,
        _keyword_themes_caption,
        chart_spec=_keyword_themes_chart_spec,
    )
)


# =====================================================================
# sentiment_classify
# =====================================================================


def _sentiment_render(f: dict[str, Any]) -> str:
    counts = f.get("counts") or []
    parts = [
        '<table class="kv">'
        f"<tr><th>responses</th><td>{_fmt(f.get('n_responses'))}</td></tr>"
        f"<tr><th>classified</th><td>{_fmt(f.get('n_classified'))}</td></tr>"
        f"<tr><th>fallback batches</th><td>{_fmt(f.get('n_fallback'))}</td></tr>"
        f"<tr><th>deterministic</th>"
        f'<td><span class="sig-warn">{f.get("deterministic")}</span></td></tr>'
        "</table>"
    ]
    if counts:
        parts.append(
            "<table><thead><tr>"
            "<th>category</th><th>count</th><th>%</th>"
            "</tr></thead><tbody>"
        )
        for c in counts:
            cat = str(c.get("category") or "")
            cls = "sig-pos" if cat.lower() == "positive" else (
                "sig-neg" if cat.lower() in {"negative", "constructive"} else "muted"
            )
            parts.append(
                "<tr>"
                f'<td><span class="{cls}">{escape(cat)}</span></td>'
                f"<td>{_fmt(c.get('count'))}</td>"
                f"<td>{_fmt(c.get('pct'), 3)}%</td>"
                "</tr>"
            )
        parts.append("</tbody></table>")

    by_group = f.get("by_group") or []
    if by_group:
        parts.append("<h3>by group</h3>")
        cat_names = [str(c.get("category")) for c in counts]
        parts.append("<table><thead><tr><th>group</th><th>n</th>")
        for cn in cat_names:
            parts.append(f"<th>{escape(cn)}</th>")
        parts.append("</tr></thead><tbody>")
        for g in by_group:
            row = {c.get("category"): c for c in (g.get("counts") or [])}
            parts.append(
                f"<tr><td>{escape(str(g.get('name')))}</td>"
                f"<td>{_fmt(g.get('n'))}</td>"
            )
            for cn in cat_names:
                cc = row.get(cn) or {}
                parts.append(
                    f'<td>{cc.get("count") or 0} '
                    f'<span class="muted">({_fmt(cc.get("pct"), 2)}%)</span></td>'
                )
            parts.append("</tr>")
        parts.append("</tbody></table>")
    return "\n".join(parts)


def _sentiment_cards(f: dict[str, Any]) -> list[MetricCard]:
    counts = f.get("counts") or []
    cards: list[MetricCard] = []
    for c in counts:
        cat = str(c.get("category") or "")
        cls = "card sig-pos" if cat.lower() == "positive" else (
            "card sig-neg" if cat.lower() in {"negative", "constructive"} else "card muted"
        )
        cards.append(
            _card(cat, f"{c.get('count')} ({_fmt(c.get('pct'), 2)}%)", cls=cls)
        )
    return cards


def _sentiment_caption(f: dict[str, Any]) -> str:
    counts = f.get("counts") or []
    n = f.get("n_classified") or 0
    if not counts:
        return f"{n} classified; no categories produced."
    parts = [f"{c.get('category')}={c.get('count')}" for c in counts]
    return f"{n} classified across categories: {', '.join(parts)}."


def _sentiment_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    counts = f.get("counts") or []
    if not counts:
        return None
    labels = [str(c.get("category")) for c in counts]
    values = [c.get("count") or 0 for c in counts]
    colors: list[str] = []
    for cat in labels:
        low = cat.lower()
        if low == "positive":
            colors.append(_CHART_GREEN)
        elif low in {"negative", "constructive"}:
            colors.append(_CHART_RED)
        elif low == "neutral":
            colors.append(_CHART_MUTED)
        else:
            colors.append(_color_for_index(len(colors)))
    return {
        "type": "doughnut",
        "data": {
            "labels": labels,
            "datasets": [
                {
                    "label": "responses",
                    "data": values,
                    "backgroundColor": colors,
                    "borderWidth": 1,
                }
            ],
        },
        "options": _chart_options(
            plugins={"legend": {"display": True, "position": "right"}},
        ),
    }


register(
    PrimitiveRenderer(
        "sentiment_classify",
        _sentiment_render,
        _sentiment_cards,
        _sentiment_caption,
        chart_spec=_sentiment_chart_spec,
    )
)


# =====================================================================
# composite_index
# =====================================================================


def _composite_render(f: dict[str, Any]) -> str:
    contribs = f.get("contributions") or []
    parts = [
        '<table class="kv">'
        f"<tr><th>weighted mean</th><td>{_fmt(f.get('weighted_mean'))}</td></tr>"
        "</table>"
    ]
    if contribs:
        parts.append(
            "<table><thead><tr>"
            "<th>column</th><th>mean</th><th>weight</th><th>contribution</th>"
            "</tr></thead><tbody>"
        )
        for c in contribs:
            parts.append(
                "<tr>"
                f"<td>{_label_col(f, c.get('column'))}</td>"
                f"<td>{_fmt(c.get('mean'))}</td>"
                f"<td>{_fmt(c.get('weight'), 3)}</td>"
                f"<td>{_fmt(c.get('contribution'))}</td>"
                "</tr>"
            )
        parts.append("</tbody></table>")

    nps = f.get("nps")
    if nps:
        score = nps.get("score") or 0.0
        try:
            score_f = float(score)
        except (TypeError, ValueError):
            score_f = 0.0
        cls = "sig-pos" if score_f >= 0 else "sig-neg"
        parts.append("<h3>NPS</h3>")
        parts.append(
            '<table class="kv">'
            f"<tr><th>column</th><td>{escape(str(nps.get('column')))}</td></tr>"
            f"<tr><th>responses</th><td>{_fmt(nps.get('n'))}</td></tr>"
            f'<tr><th>NPS score</th><td><span class="{cls}">{_fmt(score, 2)}</span></td></tr>'
            f"<tr><th>promoter %</th>"
            f'<td><span class="sig-pos">{_fmt(nps.get("promoter_pct"), 2)}%</span> '
            f"({nps.get('promoter')})</td></tr>"
            f"<tr><th>passive %</th>"
            f'<td><span class="muted">{_fmt(nps.get("passive_pct"), 2)}%</span> '
            f"({nps.get('passive')})</td></tr>"
            f"<tr><th>detractor %</th>"
            f'<td><span class="sig-neg">{_fmt(nps.get("detractor_pct"), 2)}%</span> '
            f"({nps.get('detractor')})</td></tr>"
            "</table>"
        )
    return "\n".join(parts)


def _composite_cards(f: dict[str, Any]) -> list[MetricCard]:
    cards: list[MetricCard] = []
    wm = f.get("weighted_mean")
    if wm is not None:
        cards.append(_card("composite", _fmt(wm, 3), cls="card sig-pos"))
    nps = f.get("nps")
    if nps:
        score = nps.get("score") or 0.0
        try:
            score_f = float(score)
        except (TypeError, ValueError):
            score_f = 0.0
        cls = "card sig-pos" if score_f >= 30 else (
            "card sig-warn" if score_f >= 0 else "card sig-neg"
        )
        cards.append(_card("NPS", _fmt(score, 2), cls=cls))
    return cards


def _composite_caption(f: dict[str, Any]) -> str:
    wm = f.get("weighted_mean")
    nps = f.get("nps")
    pieces = [f"weighted mean = {_fmt(wm)}"]
    if nps:
        pieces.append(f"NPS = {_fmt(nps.get('score'), 2)} (n={nps.get('n')})")
    return ", ".join(pieces) + "."


def _composite_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    contribs = f.get("contributions") or []
    if not contribs:
        return None
    labels = [str(c.get("column")) for c in contribs]
    values = [c.get("contribution") or 0.0 for c in contribs]
    return {
        "type": "bar",
        "data": {
            "labels": labels,
            "datasets": [
                {
                    "label": "contribution",
                    "data": values,
                    "backgroundColor": _CHART_ACCENT,
                }
            ],
        },
        "options": _chart_options(
            indexAxis="y",
            plugins={"legend": {"display": False}},
            scales={
                "x": {"beginAtZero": True, "title": {"display": True, "text": "contribution"}},
                "y": {"ticks": {"autoSkip": False, "font": {"size": 11}}},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "composite_index",
        _composite_render,
        _composite_cards,
        _composite_caption,
        chart_spec=_composite_chart_spec,
    )
)


# =====================================================================
# pairwise_compare
# =====================================================================


def _pairwise_render(f: dict[str, Any]) -> str:
    pairs = f.get("pairs") or []
    parts = [
        '<table class="kv">'
        f"<tr><th>value column</th><td>{escape(str(f.get('value_column') or ''))}</td></tr>"
        f"<tr><th>group column</th><td>{escape(str(f.get('group_column') or ''))}</td></tr>"
        f"<tr><th>test</th><td>{escape(str(f.get('test') or ''))}</td></tr>"
        f"<tr><th>correction</th><td>{escape(str(f.get('correction') or ''))}</td></tr>"
        f"<tr><th>n_groups / n_pairs</th>"
        f"<td>{f.get('n_groups')} / {f.get('n_pairs')}</td></tr>"
        f"<tr><th>significant</th>"
        f'<td><span class="sig-pos">{f.get("n_significant")}</span></td></tr>'
        "</table>"
    ]
    if pairs:
        parts.append(
            "<table><thead><tr>"
            "<th>a</th><th>b</th><th>n_a</th><th>n_b</th>"
            "<th>mean_a</th><th>mean_b</th>"
            "<th>statistic</th><th>p</th><th>p_corrected</th>"
            "</tr></thead><tbody>"
        )
        for p in pairs:
            sig = p.get("significant")
            cls = "sig-pos" if sig else "muted"
            parts.append(
                "<tr>"
                f"<td>{escape(str(p.get('a')))}</td>"
                f"<td>{escape(str(p.get('b')))}</td>"
                f"<td>{_fmt(p.get('n_a'))}</td>"
                f"<td>{_fmt(p.get('n_b'))}</td>"
                f"<td>{_fmt(p.get('mean_a'))}</td>"
                f"<td>{_fmt(p.get('mean_b'))}</td>"
                f"<td>{_fmt(p.get('statistic'), 3)}</td>"
                f"<td>{_fmt(p.get('p_value'), 4)}</td>"
                f'<td><span class="{cls}">{_fmt(p.get("p_corrected"), 4)}</span></td>'
                "</tr>"
            )
        parts.append("</tbody></table>")
    return "\n".join(parts)


def _pairwise_cards(f: dict[str, Any]) -> list[MetricCard]:
    n_sig = f.get("n_significant") or 0
    cls = "card sig-pos" if n_sig else "card muted"
    return [
        _card("significant pairs", f"{n_sig}/{f.get('n_pairs')}", cls=cls),
        _card("correction", str(f.get("correction") or "")),
    ]


def _pairwise_caption(f: dict[str, Any]) -> str:
    return (
        f"{f.get('test')} on {f.get('n_pairs')} pairs ({f.get('correction')} "
        f"correction): {f.get('n_significant')} significant at &alpha;={_fmt(f.get('alpha'))}."
    )


def _pairwise_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    pairs = f.get("pairs") or []
    if not pairs:
        return None
    alpha = float(f.get("alpha") or 0.05)
    groups: list[str] = []
    seen: set[str] = set()
    for p in pairs:
        for g in (p.get("a"), p.get("b")):
            if g is None:
                continue
            gs = str(g)
            if gs not in seen:
                seen.add(gs)
                groups.append(gs)
    groups.sort()
    matrix: dict[tuple[str, str], float] = {}
    for p in pairs:
        a = str(p.get("a"))
        b = str(p.get("b"))
        try:
            pc = float(p.get("p_corrected"))
        except (TypeError, ValueError):
            continue
        matrix[(a, b)] = pc
        matrix[(b, a)] = pc
    cells: list[dict[str, Any]] = []
    colors: list[str] = []
    for x in groups:
        for y in groups:
            if x == y:
                cells.append({"x": x, "y": y, "v": None})
                colors.append("rgba(243, 244, 246, 0.5)")
                continue
            pc_val = matrix.get((x, y))
            cells.append({"x": x, "y": y, "v": pc_val})
            colors.append(_significance_color(pc_val, alpha))
    return {
        "type": "matrix",
        "data": {
            "datasets": [
                {
                    "label": "p_corrected",
                    "data": cells,
                    "backgroundColor": colors,
                    "borderWidth": 1,
                    "borderColor": "rgba(0,0,0,0.05)",
                }
            ]
        },
        "options": _chart_options(
            plugins={"legend": {"display": False}},
            scales={
                "x": {"type": "category", "labels": groups, "ticks": {"font": {"size": 10}}, "grid": {"display": False}},
                "y": {"type": "category", "labels": list(reversed(groups)), "ticks": {"font": {"size": 10}}, "grid": {"display": False}, "offset": True},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "pairwise_compare",
        _pairwise_render,
        _pairwise_cards,
        _pairwise_caption,
        chart_spec=_pairwise_chart_spec,
    )
)


# =====================================================================
# group_ranking
# =====================================================================


def _group_ranking_render(f: dict[str, Any]) -> str:
    ranking = f.get("ranking") or []
    notes = f.get("notes") or []
    parts = [
        '<table class="kv">'
        f"<tr><th>value column</th><td>{escape(str(f.get('value_column') or ''))}</td></tr>"
        f"<tr><th>overall mean</th><td>{_fmt(f.get('overall_mean'))}</td></tr>"
        f"<tr><th>overall std</th><td>{_fmt(f.get('overall_std'))}</td></tr>"
        "</table>"
    ]
    if ranking:
        parts.append("<h3>ranking</h3>")
        parts.append(
            "<table><thead><tr>"
            "<th>rank</th><th>group</th><th>n</th>"
            "<th>mean</th><th>std</th><th>&Delta; vs overall</th>"
            "</tr></thead><tbody>"
        )
        for r in ranking:
            d = r.get("delta_vs_overall")
            try:
                d_f = float(d) if d is not None else 0.0
            except (TypeError, ValueError):
                d_f = 0.0
            cls = "sig-pos" if d_f > 0 else ("sig-neg" if d_f < 0 else "muted")
            parts.append(
                "<tr>"
                f"<td>{r.get('rank')}</td>"
                f"<td>{escape(str(r.get('name')))}</td>"
                f"<td>{_fmt(r.get('n'))}</td>"
                f"<td>{_fmt(r.get('mean'))}</td>"
                f"<td>{_fmt(r.get('std'))}</td>"
                f'<td><span class="{cls}">{_fmt(d, 3)}</span></td>'
                "</tr>"
            )
        parts.append("</tbody></table>")

    if notes:
        parts.append("<h3>strengths &amp; weaknesses</h3>")
        parts.append(
            "<table><thead><tr>"
            "<th>group</th><th>n</th><th>strengths</th><th>weaknesses</th>"
            "</tr></thead><tbody>"
        )
        for n in notes:
            strengths = ", ".join(_label_col(f, s) for s in (n.get("strengths") or []))
            weaknesses = ", ".join(_label_col(f, w) for w in (n.get("weaknesses") or []))
            parts.append(
                "<tr>"
                f"<td>{escape(str(n.get('name')))}</td>"
                f"<td>{_fmt(n.get('n'))}</td>"
                f'<td><span class="sig-pos">{strengths or "&mdash;"}</span></td>'
                f'<td><span class="sig-neg">{weaknesses or "&mdash;"}</span></td>'
                "</tr>"
            )
        parts.append("</tbody></table>")
    return "\n".join(parts)


def _group_ranking_cards(f: dict[str, Any]) -> list[MetricCard]:
    top = f.get("top_groups") or []
    bottom = f.get("bottom_groups") or []
    cards: list[MetricCard] = [
        _card("groups", _fmt(f.get("n_groups"))),
    ]
    if top:
        cards.append(_card("top", escape(str(top[0])), cls="card sig-pos"))
    if bottom:
        cards.append(_card("bottom", escape(str(bottom[0])), cls="card sig-neg"))
    return cards


def _group_ranking_caption(f: dict[str, Any]) -> str:
    top = f.get("top_groups") or []
    bottom = f.get("bottom_groups") or []
    pieces: list[str] = [f"{f.get('n_groups')} groups"]
    if top:
        pieces.append(f"top: {', '.join(top)}")
    if bottom:
        pieces.append(f"bottom: {', '.join(bottom)}")
    return "; ".join(pieces) + "."


def _group_ranking_chart_spec(f: dict[str, Any]) -> dict[str, Any] | None:
    ranking = f.get("ranking") or []
    if not ranking:
        return None
    labels = [str(r.get("name")) for r in ranking]
    means = [r.get("mean") for r in ranking]
    overall = f.get("overall_mean")
    colors: list[str] = []
    for r in ranking:
        d = r.get("delta_vs_overall")
        try:
            d_f = float(d) if d is not None else 0.0
        except (TypeError, ValueError):
            d_f = 0.0
        colors.append(_CHART_GREEN if d_f > 0 else (_CHART_RED if d_f < 0 else _CHART_MUTED))
    datasets: list[dict[str, Any]] = [
        {
            "label": str(f.get("value_column") or "mean"),
            "data": means,
            "backgroundColor": colors,
        }
    ]
    if overall is not None:
        # Reference line as a flat dataset.
        datasets.append(
            {
                "type": "line",
                "label": "overall mean",
                "data": [overall] * len(labels),
                "borderColor": _CHART_ACCENT,
                "backgroundColor": "rgba(0,0,0,0)",
                "borderDash": [4, 4],
                "borderWidth": 2,
                "pointRadius": 0,
                "fill": False,
            }
        )
    return {
        "type": "bar",
        "data": {"labels": labels, "datasets": datasets},
        "options": _chart_options(
            indexAxis="y",
            plugins={"legend": {"display": True}},
            scales={
                "x": {"title": {"display": True, "text": str(f.get("value_column") or "mean")}},
                "y": {"ticks": {"autoSkip": False, "font": {"size": 10}}},
            },
        ),
    }


register(
    PrimitiveRenderer(
        "group_ranking",
        _group_ranking_render,
        _group_ranking_cards,
        _group_ranking_caption,
        chart_spec=_group_ranking_chart_spec,
    )
)
