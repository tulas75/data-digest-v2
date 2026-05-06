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


def test_render_report_includes_chart_data_uri(tmp_path: Path) -> None:
    spec, results, fp = _real_run(tmp_path)
    html = render_report(spec, results, source_fingerprint=fp)
    assert "data:image/png;base64," in html


def test_render_report_no_script_tags_or_external_urls(tmp_path: Path) -> None:
    spec, results, fp = _real_run(tmp_path)
    html = render_report(spec, results, source_fingerprint=fp)
    assert "<script" not in html
    assert "http://" not in html
    assert "https://" not in html


def test_render_report_narrative_section_appears_when_provided(tmp_path: Path) -> None:
    spec, results, fp = _real_run(tmp_path)
    html_a = render_report(spec, results, source_fingerprint=fp, narrative=None)
    html_b = render_report(
        spec, results, source_fingerprint=fp, narrative="Hello world."
    )
    assert "Summary" not in html_a
    assert "Summary" in html_b
    assert "Hello world." in html_b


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
