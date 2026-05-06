"""Tests for the deterministic chart helper."""

from __future__ import annotations

from matplotlib.figure import Figure

from digest.render.charts import render_chart


def test_render_chart_returns_png_bytes() -> None:
    def draw(fig: Figure) -> None:
        ax = fig.add_subplot()
        ax.plot([1, 2, 3], [1, 4, 9])

    png = render_chart(draw)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 100


def test_render_chart_is_deterministic() -> None:
    def draw(fig: Figure) -> None:
        ax = fig.add_subplot()
        ax.plot([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 4.0, 9.0])
        ax.set_title("static title")

    a = render_chart(draw)
    b = render_chart(draw)
    assert a == b
