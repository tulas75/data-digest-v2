"""Per-section narrative generation.

The legacy data-digest-pipeline produced one narrative per analytical
chapter, plus an executive summary that synthesised them. v2's original
implementation collapsed both into a single LLM call against the full
findings JSON, which produced bland averages because the model had to
both find the salient numbers AND write about them.

This module splits the work:

1. `salient_for_primitive(...)` extracts the headline numbers from a
   structured Findings dump — no LLM, deterministic. The returned dict
   is small (≤ ~30 fields) and primitive-specific.
2. `summarize_section(...)` builds a focused prompt around those salient
   numbers and asks the narrative model for a single tight paragraph.
3. `summarize_executive(...)` takes the per-section paragraphs and asks
   for a 2-3 paragraph overview that reads as one piece of analysis.

Each call's prompt stays well under AC-3's 1.5K-token budget and the
total run stays inside AC-2's 4K input + 2K output across a typical
4-5 task profile.
"""

from __future__ import annotations

from typing import Any

from digest.llm.client import NARRATIVE_DEFAULT_MODEL, complete_text

# Primitives that don't carry analytical findings worth narrating.
_NO_NARRATIVE_PRIMITIVES = frozenset({"prepare"})

_SECTION_SYSTEM_PROMPT = (
    "You are a senior data analyst writing one tight paragraph about a single analysis result. "
    "Lead with the most important number or contrast. "
    "Use exact figures from the JSON; do not invent numbers. "
    "Wrap the most important figures in **bold**. "
    "Keep it to 2-4 sentences. No headings, lists, or bullets."
)

_EXECUTIVE_SYSTEM_PROMPT = (
    "You are a senior data analyst writing the executive summary for a multi-section report. "
    "Synthesise the per-section findings into 2-3 short paragraphs of plain prose. "
    "Open with the single most important takeaway. "
    "Wrap headline figures in **bold**. "
    "Do not repeat the section paragraphs verbatim — pull out what matters across sections. "
    "No headings, lists, or bullets."
)


def is_narratable(primitive_name: str) -> bool:
    """Return True iff this primitive produces findings worth narrating."""
    return primitive_name not in _NO_NARRATIVE_PRIMITIVES


def _round(v: Any, digits: int = 4) -> Any:
    if isinstance(v, float):
        return round(v, digits)
    return v


def _top_n(items: list[dict[str, Any]], key: str, n: int = 3, *, descending: bool = True) -> list[dict[str, Any]]:
    return sorted(items, key=lambda x: x.get(key, 0), reverse=descending)[:n]


def salient_for_primitive(primitive: str, findings: dict[str, Any]) -> dict[str, Any] | None:
    """Extract the headline numbers for a primitive's findings.

    Returns ``None`` when the primitive has nothing to narrate (e.g. ``prepare``)
    or for unknown primitives — callers should skip these tasks.
    """
    if not is_narratable(primitive):
        return None

    if primitive == "descriptive_stats":
        numeric = findings.get("numeric") or {}
        cat = findings.get("categorical") or {}
        out: dict[str, Any] = {
            "n_numeric_columns": len(numeric),
            "n_categorical_columns": len(cat),
        }
        if numeric:
            highest_missing = max(
                numeric.items(), key=lambda kv: kv[1].get("n_missing", 0) or 0
            )
            col, summary = highest_missing
            out["highest_missing_column"] = {
                "column": col,
                "n_missing": summary.get("n_missing"),
                "count": summary.get("count"),
            }
            sample = {
                col: {
                    "mean": _round(s.get("mean")),
                    "std": _round(s.get("std")),
                    "min": _round(s.get("min")),
                    "max": _round(s.get("max")),
                }
                for col, s in list(numeric.items())[:6]
            }
            out["numeric_sample"] = sample
        return out

    if primitive == "correlate":
        pairs = findings.get("pairs") or []
        return {
            "method": findings.get("method"),
            "n_pairs": len(pairs),
            "top_positive": _top_n(pairs, "r", n=3, descending=True),
            "top_negative": _top_n(pairs, "r", n=3, descending=False),
        }

    if primitive == "compare_groups":
        groups = findings.get("groups") or []
        return {
            "value_column": findings.get("value_column"),
            "group_column": findings.get("group_column"),
            "test": findings.get("test_used"),
            "statistic": _round(findings.get("statistic")),
            "p_value": _round(findings.get("p_value"), 6),
            "significant": findings.get("significant"),
            "alpha": findings.get("alpha"),
            "n_groups": len(groups),
            "highest": max(groups, key=lambda g: g.get("mean", 0) or 0, default=None),
            "lowest": min(groups, key=lambda g: g.get("mean", 0) or 0, default=None),
        }

    if primitive == "profile_groups":
        groups = findings.get("groups") or []
        # Find the group with the largest absolute effect size on any feature.
        notable: list[dict[str, Any]] = []
        for g in groups:
            for feat, fp in (g.get("features") or {}).items():
                d = fp.get("effect_size_vs_overall")
                if d is None:
                    continue
                notable.append(
                    {"group": g.get("name"), "feature": feat, "cohens_d": _round(d, 3)}
                )
        notable.sort(key=lambda x: abs(x.get("cohens_d") or 0), reverse=True)
        return {
            "group_column": findings.get("group_column"),
            "n_groups": len(groups),
            "feature_columns": findings.get("feature_columns"),
            "group_sizes": [{"name": g.get("name"), "n": g.get("n")} for g in groups],
            "top_effects": notable[:5],
        }

    if primitive == "segment_kmeans":
        return {
            "k": findings.get("k"),
            "features": findings.get("features"),
            "cluster_sizes": findings.get("cluster_sizes"),
            "silhouette": _round(findings.get("silhouette"), 3),
            "inertia": _round(findings.get("inertia")),
        }

    if primitive == "forecast_arima":
        forecast = findings.get("forecast") or []
        first = forecast[0] if forecast else None
        last = forecast[-1] if forecast else None
        return {
            "value_column": findings.get("value_column"),
            "horizon": findings.get("horizon"),
            "order": findings.get("order"),
            "rmse_train": _round(findings.get("rmse_train"), 3),
            "first_point": {
                "timestamp": first.get("timestamp") if first else None,
                "mean": _round(first.get("mean")) if first else None,
            }
            if first
            else None,
            "last_point": {
                "timestamp": last.get("timestamp") if last else None,
                "mean": _round(last.get("mean")) if last else None,
                "lower_95": _round(last.get("lower_95")) if last else None,
                "upper_95": _round(last.get("upper_95")) if last else None,
            }
            if last
            else None,
        }

    if primitive == "detect_outliers":
        return {
            "column": findings.get("column"),
            "method": findings.get("method"),
            "n_total": findings.get("n_total"),
            "n_outliers": findings.get("n_outliers"),
            "outlier_pct": _round(findings.get("outlier_pct"), 3),
            "lower_bound": _round(findings.get("lower_bound")),
            "upper_bound": _round(findings.get("upper_bound")),
            "inlier_mean": _round(findings.get("inlier_mean")),
            "outlier_mean": _round(findings.get("outlier_mean")),
        }

    if primitive == "trend_detection":
        groups = findings.get("groups") or []
        improving = [g.get("name") for g in groups if g.get("trend") == "improving"]
        declining = [g.get("name") for g in groups if g.get("trend") == "declining"]
        stable = [g.get("name") for g in groups if g.get("trend") == "stable"]
        return {
            "value_column": findings.get("value_column"),
            "alpha": findings.get("alpha"),
            "improving_groups": improving,
            "declining_groups": declining,
            "stable_groups": stable,
            "groups": [
                {
                    "name": g.get("name"),
                    "slope": _round(g.get("slope"), 6),
                    "p_value": _round(g.get("p_value"), 4),
                    "trend": g.get("trend"),
                }
                for g in groups
            ],
        }

    if primitive == "keyword_themes":
        themes = findings.get("themes") or []
        return {
            "n_responses": findings.get("n_responses"),
            "top_themes": [
                {"theme": t.get("theme"), "count": t.get("count"), "pct": t.get("pct")}
                for t in themes[:5]
            ],
            "n_themes_with_zero_matches": sum(
                1 for t in themes if (t.get("count") or 0) == 0
            ),
        }

    if primitive == "sentiment_classify":
        counts = findings.get("counts") or []
        total = findings.get("n_classified") or 0
        leader = max(counts, key=lambda c: c.get("count") or 0, default=None)
        return {
            "n_classified": total,
            "n_fallback": findings.get("n_fallback"),
            "categories": findings.get("categories"),
            "counts": [
                {"category": c.get("category"), "count": c.get("count"), "pct": c.get("pct")}
                for c in counts
            ],
            "leader": leader.get("category") if leader else None,
        }

    if primitive == "composite_index":
        nps = findings.get("nps")
        return {
            "weighted_mean": findings.get("weighted_mean"),
            "n_columns": len(findings.get("value_columns") or []),
            "top_contributions": _top_n(
                findings.get("contributions") or [], "contribution", n=3
            ),
            "nps_score": nps.get("score") if nps else None,
            "nps_n": nps.get("n") if nps else None,
            "nps_breakdown": (
                {
                    "promoter_pct": nps.get("promoter_pct"),
                    "passive_pct": nps.get("passive_pct"),
                    "detractor_pct": nps.get("detractor_pct"),
                }
                if nps
                else None
            ),
        }

    if primitive == "pairwise_compare":
        pairs = findings.get("pairs") or []
        sig_pairs = [p for p in pairs if p.get("significant")]
        return {
            "test": findings.get("test"),
            "correction": findings.get("correction"),
            "alpha": findings.get("alpha"),
            "n_groups": findings.get("n_groups"),
            "n_pairs": findings.get("n_pairs"),
            "n_significant": findings.get("n_significant"),
            "top_significant": [
                {
                    "a": p.get("a"),
                    "b": p.get("b"),
                    "p_corrected": p.get("p_corrected"),
                    "mean_a": p.get("mean_a"),
                    "mean_b": p.get("mean_b"),
                }
                for p in sorted(sig_pairs, key=lambda p: p.get("p_corrected") or 1.0)[:5]
            ],
        }

    if primitive == "group_ranking":
        ranking = findings.get("ranking") or []
        notes = findings.get("notes") or []
        return {
            "value_column": findings.get("value_column"),
            "overall_mean": findings.get("overall_mean"),
            "n_groups": findings.get("n_groups"),
            "top_groups": findings.get("top_groups"),
            "bottom_groups": findings.get("bottom_groups"),
            "top_ranked": [
                {"name": r.get("name"), "mean": r.get("mean"), "delta": r.get("delta_vs_overall")}
                for r in ranking[:5]
            ],
            "bottom_ranked": [
                {"name": r.get("name"), "mean": r.get("mean"), "delta": r.get("delta_vs_overall")}
                for r in ranking[-3:]
            ],
            "with_strengths": [
                {"group": n.get("name"), "strengths": n.get("strengths"), "weaknesses": n.get("weaknesses")}
                for n in notes
                if (n.get("strengths") or n.get("weaknesses"))
            ][:5],
        }

    if primitive == "time_series_profile":
        return {
            "value_column": findings.get("value_column"),
            "freq": findings.get("freq"),
            "n_observations": findings.get("n_observations"),
            "n_missing_under_freq": findings.get("n_missing_under_freq"),
            "start": findings.get("start"),
            "end": findings.get("end"),
            "mean": _round(findings.get("mean")),
            "std": _round(findings.get("std")),
            "is_stationary": findings.get("is_stationary"),
            "adf_pvalue": _round(findings.get("adf_pvalue"), 4),
            "seasonality_lag": findings.get("seasonality_lag"),
            "seasonality_autocorr": _round(findings.get("seasonality_autocorr"), 3),
        }

    return None


def _format_salient_user_prompt(task_id: str, primitive: str, salient: dict[str, Any]) -> str:
    import json

    return (
        f"Task: {task_id}\n"
        f"Analysis: {primitive}\n"
        f"Findings:\n{json.dumps(salient, indent=2, ensure_ascii=False)}\n\n"
        "Write the paragraph."
    )


def summarize_section(
    task_id: str,
    primitive: str,
    salient: dict[str, Any],
    *,
    model: str | None = None,
) -> str:
    """One-paragraph narrative for a single task's salient findings."""
    user = _format_salient_user_prompt(task_id, primitive, salient)
    return complete_text(
        _SECTION_SYSTEM_PROMPT,
        user,
        model=model or NARRATIVE_DEFAULT_MODEL,
        max_tokens=400,
        temperature=0.3,
    )


def _format_executive_user_prompt(
    profile_name: str,
    profile_description: str | None,
    sections: dict[str, str],
) -> str:
    lines = [f"Profile: {profile_name}"]
    if profile_description:
        lines.append(profile_description)
    lines.append("")
    lines.append("Section paragraphs:")
    for task_id, paragraph in sections.items():
        lines.append(f"\n[{task_id}]\n{paragraph}")
    lines.append("")
    lines.append("Write the executive summary.")
    return "\n".join(lines)


def summarize_executive(
    profile_name: str,
    profile_description: str | None,
    sections: dict[str, str],
    *,
    model: str | None = None,
) -> str:
    """Synthesise per-section paragraphs into 2-3 paragraphs of overview."""
    user = _format_executive_user_prompt(profile_name, profile_description, sections)
    return complete_text(
        _EXECUTIVE_SYSTEM_PROMPT,
        user,
        model=model or NARRATIVE_DEFAULT_MODEL,
        max_tokens=600,
        temperature=0.3,
    )
