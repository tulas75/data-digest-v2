"""Deterministic matplotlib chart helpers.

Charts must be byte-identical between runs given the same data (AC-1).
We strip the time-varying tEXt chunks (`Software`, `Date`, `Creation Time`,
`Source`) that matplotlib writes by default, and pin the backend to Agg so
display state cannot influence output.
"""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO

import matplotlib

matplotlib.use("Agg")  # non-interactive; must precede pyplot import

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

_DETERMINISTIC_PNG_METADATA: dict[str, str | None] = {
    "Software": None,
    "Source": None,
    "Date": None,
    "Creation Time": None,
}


def render_chart(
    draw: Callable[[Figure], None],
    figsize: tuple[float, float] = (8.0, 5.0),
    dpi: int = 100,
) -> bytes:
    """Render `draw(fig)` to a deterministic PNG byte string.

    The figure is closed afterwards regardless of exceptions in `draw`.
    """
    fig = plt.figure(figsize=figsize, dpi=dpi)
    try:
        draw(fig)
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, metadata=_DETERMINISTIC_PNG_METADATA)
        return buf.getvalue()
    finally:
        plt.close(fig)
