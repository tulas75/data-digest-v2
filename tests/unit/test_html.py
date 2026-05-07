"""Tests for the HTML renderer."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from digest.findings import Findings
from digest.orchestrator import RunResults
from digest.primitives.base import PrimitiveOutput
from digest.render.html import (
    _findings_to_html,
    _format_scalar,
    _metric_cards,
    _narrative_to_paragraphs,
    render_report,
    write_report,
)
from digest.spec import ProfileSpec

# ---------- _format_scalar ----------


def test_format_scalar_floats_use_six_significant_digits() -> None:
    assert _format_scalar(1.234567890) == "1.23457"
    assert _format_scalar(0.000123456) == "0.000123456"
    assert _format_scalar(1234567.0) == "1.23457e+06"


def test_format_scalar_int_unchanged() -> None:
    assert _format_scalar(42) == "42"
    assert _format_scalar(-3) == "-3"


def test_format_scalar_escapes_html_in_strings() -> None:
    assert _format_scalar("<script>") == "&lt;script&gt;"


def test_format_scalar_none_renders_as_dash() -> None:
    assert _format_scalar(None) == "—"


# ---------- _findings_to_html ----------


def test_findings_to_html_renders_top_level_scalars_as_h3_sections() -> None:
    html = _findings_to_html({"primitive": "x", "count": 5, "mean": 1.5})
    assert "<h3>count</h3>" in html
    assert "<h3>mean</h3>" in html
    assert ">5</span>" in html
    assert ">1.5</span>" in html
    # the discriminator field is suppressed in the body
    assert "<h3>primitive</h3>" not in html


def test_findings_to_html_renders_list_of_dicts_as_table() -> None:
    html = _findings_to_html(
        {
            "primitive": "x",
            "pairs": [
                {"col_a": "a", "col_b": "b", "r": 0.9},
                {"col_a": "a", "col_b": "c", "r": 0.1},
            ],
        }
    )
    assert "<thead>" in html
    assert "<th>col_a</th>" in html
    assert "<th>col_b</th>" in html
    assert "<th>r</th>" in html
    # rows present
    assert html.count("<tr") >= 3  # header + 2 rows


def test_findings_to_html_renders_dict_of_dicts_as_table() -> None:
    html = _findings_to_html(
        {
            "primitive": "x",
            "numeric": {
                "a": {"count": 5, "mean": 1.0},
                "b": {"count": 4, "mean": 2.0},
            },
        }
    )
    # outer keys in row headers
    assert "<th>a</th>" in html
    assert "<th>b</th>" in html
    # inner keys in column headers
    assert "<th>count</th>" in html
    assert "<th>mean</th>" in html


def test_findings_to_html_renders_list_of_scalars_inline() -> None:
    html = _findings_to_html({"primitive": "x", "columns_dropped": ["a", "b", "c"]})
    assert "a, b, c" in html


def test_findings_to_html_handles_empty_collections() -> None:
    html = _findings_to_html({"primitive": "x", "pairs": [], "summary": {}})
    assert "(empty)" in html


def test_findings_to_html_does_not_emit_script_tags() -> None:
    html = _findings_to_html({"primitive": "x", "value": "<script>alert(1)</script>"})
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


# ---------- _narrative_to_paragraphs ----------


def test_narrative_two_paragraphs() -> None:
    html = _narrative_to_paragraphs("First line.\n\nSecond line.")
    assert html == "<p>First line.</p>\n<p>Second line.</p>"


def test_narrative_escapes_html() -> None:
    html = _narrative_to_paragraphs("Watch out: <script>")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_narrative_empty_returns_empty_string() -> None:
    assert _narrative_to_paragraphs("") == ""
    assert _narrative_to_paragraphs(None) == ""


# ---------- _metric_cards ----------


class _PrepF(Findings):
    rows_after: int


class _DescF(Findings):
    numeric: dict[str, dict[str, int]]
    categorical: dict[str, dict[str, int]]


def _output(findings: Findings) -> PrimitiveOutput:
    return PrimitiveOutput(findings=findings)


def test_metric_cards_for_prepare() -> None:
    results: RunResults = OrderedDict()
    results["prep"] = _output(_PrepF(primitive="prepare", rows_after=120))
    cards = _metric_cards(results)
    assert any(c["label"] == "rows" and c["value"] == "120" for c in cards)


def test_metric_cards_for_descriptive_stats() -> None:
    results: RunResults = OrderedDict()
    results["stats"] = _output(
        _DescF(
            primitive="descriptive_stats",
            numeric={"a": {}, "b": {}},
            categorical={"region": {}},
        )
    )
    cards = _metric_cards(results)
    labels = {c["label"] for c in cards}
    assert "numeric cols" in labels
    assert "categorical cols" in labels


def test_metric_cards_omitted_when_no_supported_primitives() -> None:
    class _OtherF(Findings):
        pass

    results: RunResults = OrderedDict()
    results["x"] = _output(_OtherF(primitive="something_else"))
    assert _metric_cards(results) == []


# ---------- render_report / write_report ----------


def _real_run(tmp_path: Path) -> tuple[ProfileSpec, RunResults, str]:
    """Run a tiny real profile and return its inputs for renderer tests."""
    from digest.orchestrator import run_profile

    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2\n3,4\n5,6\n")
    spec = ProfileSpec.model_validate(
        {
            "name": "tiny-render",
            "description": "for renderer tests",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [{"id": "stats", "primitive": "descriptive_stats"}],
        }
    )
    results = run_profile(spec, tmp_path / "run0")
    # cheap stand-in for source fingerprint
    return spec, results, "abcdef0123456789"


def test_render_report_contains_profile_name(tmp_path: Path) -> None:
    spec, results, fp = _real_run(tmp_path)
    html = render_report(spec, results, source_fingerprint=fp)
    assert "tiny-render" in html
    assert "for renderer tests" in html


def test_render_report_emits_no_base64_chart_images(tmp_path: Path) -> None:
    """Charts moved from base64 PNGs to Chart.js. No PNG data URIs should
    appear anywhere in the rendered report."""
    spec, results, fp = _real_run(tmp_path)
    html = render_report(spec, results, source_fingerprint=fp)
    assert "data:image/png;base64," not in html


def test_render_report_only_allowlisted_external_assets(tmp_path: Path) -> None:
    """The report loads Inter from Google Fonts and Chart.js (+ matrix
    plugin) from a CDN, plus inline theme-toggle and chart-bootstrap
    scripts. No other external URLs or scripts should sneak in."""
    spec, results, fp = _real_run(tmp_path)
    html = render_report(spec, results, source_fingerprint=fp)
    assert "fonts.googleapis.com" in html
    assert "cdn.jsdelivr.net/npm/chart.js" in html
    assert "cdn.jsdelivr.net/npm/chartjs-chart-matrix" in html
    # Three external URLs total: Inter + chart.js + matrix plugin.
    assert html.count("https://") == 3
    assert "http://" not in html
    # Two inline <script> blocks: theme toggle + chart bootstrap.
    assert html.count("<script>") == 2
    # The two CDN tags use src=, that's fine. Make sure no other remote
    # scripts sneak in beyond chart.js and the matrix plugin.
    assert html.count("<script src=") == 2


def test_render_report_narrative_section_appears_when_provided(tmp_path: Path) -> None:
    from digest.llm.narrative import NarrativeResult

    spec, results, fp = _real_run(tmp_path)
    html_a = render_report(spec, results, source_fingerprint=fp, narrative=None)
    html_b = render_report(
        spec,
        results,
        source_fingerprint=fp,
        narrative=NarrativeResult(executive="Hello world.", sections={}),
    )
    assert "Executive summary" not in html_a
    assert "Executive summary" in html_b
    assert "Hello world." in html_b


def test_render_report_renders_section_narratives(tmp_path: Path) -> None:
    from digest.llm.narrative import NarrativeResult

    spec, results, fp = _real_run(tmp_path)
    first_task_id = next(iter(results))
    html = render_report(
        spec,
        results,
        source_fingerprint=fp,
        narrative=NarrativeResult(
            executive="Top-level overview.",
            sections={first_task_id: "Specific section paragraph."},
        ),
    )
    assert "Top-level overview." in html
    assert "Specific section paragraph." in html
    assert "section-narrative" in html


def test_narrative_renders_bold_markers_as_strong() -> None:
    from digest.render.html import _narrative_to_paragraphs

    html = _narrative_to_paragraphs("The mean was **42** today.")
    assert "<strong>42</strong>" in html
    # Ensure the rest of the text is escaped — no raw HTML leaked through.
    assert "&lt;" not in html  # nothing extra escaped here
    assert "<script>" not in html


def test_render_report_is_byte_stable(tmp_path: Path) -> None:
    spec, results, fp = _real_run(tmp_path)
    a = render_report(spec, results, source_fingerprint=fp)
    b = render_report(spec, results, source_fingerprint=fp)
    assert a == b


def test_write_report_creates_file(tmp_path: Path) -> None:
    spec, results, fp = _real_run(tmp_path)
    out = tmp_path / "report_out"
    out.mkdir()
    path = write_report(spec, results, source_fingerprint=fp, output_dir=out)
    assert path == out / "report.html"
    assert path.exists()
    assert path.read_text().startswith("<!DOCTYPE html>")


# ---------- Phase B: per-primitive partials, significance highlighting ----------


class _CompareF(Findings):
    value_column: str
    group_column: str
    test_used: str
    statistic: float
    p_value: float
    significant: bool
    alpha: float
    groups: list[dict[str, object]]


def test_compare_groups_partial_marks_significance() -> None:
    """compare_groups partial highlights p-values and significance with sig classes."""
    f = _CompareF(
        primitive="compare_groups",
        value_column="score",
        group_column="region",
        test_used="kruskal",
        statistic=12.5,
        p_value=0.002,
        significant=True,
        alpha=0.05,
        groups=[
            {"name": "EU", "n": 20, "mean": 11.5, "std": 1.0, "median": 11.0},
            {"name": "US", "n": 20, "mean": 13.5, "std": 1.0, "median": 13.0},
        ],
    )
    html = _findings_to_html(f.model_dump(mode="json"))
    assert "sig-pos" in html  # significant flag highlighted
    assert "kruskal" in html
    # Highest-mean group gets the sig-pos row hint, lowest gets sig-neg.
    assert "<tr class=\"sig-pos\">" in html or 'class="sig-pos"' in html


def test_compare_groups_cards_carry_significance_class() -> None:
    f = _CompareF(
        primitive="compare_groups",
        value_column="score",
        group_column="region",
        test_used="kruskal",
        statistic=12.5,
        p_value=0.002,
        significant=True,
        alpha=0.05,
        groups=[{"name": "EU", "n": 20, "mean": 11.5, "std": 1.0, "median": 11.0}],
    )
    results: RunResults = OrderedDict()
    results["compare"] = _output(f)
    cards = _metric_cards(results)
    p_card = next(c for c in cards if "p" in c["label"])
    assert "sig-pos" in p_card["cls"]


def test_descriptive_partial_highlights_missing_response_rate() -> None:
    """A column with n_missing > 0 gets the sig-warn class."""
    findings = {
        "primitive": "descriptive_stats",
        "numeric": {
            "q4": {"count": 90, "n_missing": 10, "mean": 3.2, "std": 0.5, "min": 1, "max": 4},
        },
        "categorical": {},
    }
    html = _findings_to_html(findings)
    assert "sig-warn" in html


def test_correlate_partial_highlights_strong_pairs() -> None:
    findings = {
        "primitive": "correlate",
        "method": "pearson",
        "pairs": [
            {"col_a": "a", "col_b": "b", "r": 0.85, "n": 100},
            {"col_a": "a", "col_b": "c", "r": 0.05, "n": 100},
        ],
    }
    html = _findings_to_html(findings)
    assert "sig-pos" in html  # |r| >= 0.5 highlighted
    assert "muted" in html  # weak pair muted


def test_render_report_includes_chart_caption(tmp_path: Path) -> None:
    """A primitive whose renderer emits a chart_spec should produce a
    <figcaption> + <canvas> + matching JSON data block."""
    from digest.orchestrator import run_profile

    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2\n3,4\n5,6\n7,9\n11,15\n")
    spec = ProfileSpec.model_validate(
        {
            "name": "caption-test",
            "data_source": {"type": "csv", "path": str(csv)},
            "sub_tasks": [{"id": "corr", "primitive": "correlate"}],
        }
    )
    results = run_profile(spec, tmp_path / "run_caption")
    html = render_report(spec, results, source_fingerprint="abcdef0123456789")
    assert "<figcaption>" in html
    assert '<canvas id="chart-corr"' in html
    assert '<script type="application/json" id="data-corr">' in html


def test_render_report_dark_theme_css_rule_not_html_escaped(tmp_path: Path) -> None:
    """Regression: Jinja2 autoescape was mangling the CSS attribute selector
    `[data-theme="dark"]` into `[data-theme=&#34;dark&#34;]`, which the
    browser silently dropped, breaking the dark-mode toggle. The inline CSS
    must reach the rendered page verbatim."""
    spec, results, fp = _real_run(tmp_path)
    html = render_report(spec, results, source_fingerprint=fp)
    assert '[data-theme="dark"]' in html
    assert "[data-theme=&#34;dark&#34;]" not in html
    assert "[data-theme=&quot;dark&quot;]" not in html


def test_render_report_renders_column_labels_as_abbr_tooltip(tmp_path: Path) -> None:
    """When the data source provides column labels, the renderer shows them
    as ``<abbr title="...">`` annotations so hovering surfaces the question
    text legacy CSVs encode as a label row."""
    spec, results, fp = _real_run(tmp_path)
    html = render_report(
        spec,
        results,
        source_fingerprint=fp,
        column_labels={"a": "Total revenue (EUR)", "b": "Active users"},
    )
    # Either column 'a' or 'b' should appear inside an abbr tag with the label
    # as its title attribute.
    assert 'title="Total revenue (EUR)">a</abbr>' in html or (
        'title="Active users">b</abbr>' in html
    )


def test_render_report_recommendations_section_renders_when_provided(
    tmp_path: Path,
) -> None:
    spec, results, fp = _real_run(tmp_path)
    html_no = render_report(spec, results, source_fingerprint=fp, recommendations=None)
    html_yes = render_report(
        spec,
        results,
        source_fingerprint=fp,
        recommendations=["Investigate group X.", "Re-run after cleanup."],
    )
    assert "Recommendations" not in html_no
    assert "Recommendations" in html_yes
    assert "Investigate group X." in html_yes
