"""Primitive registry + output container.

Each primitive module exports a `Primitive` describing its name, params model,
findings model, and a `run` callable. Primitives register themselves at import
time; the orchestrator looks them up by name.

`PrimitiveOutput` carries:
- `findings`: typed Pydantic structured output (always present). Findings
  carry the data the renderer needs to build interactive Chart.js charts;
  matplotlib is no longer a dependency.
- `dataframe`: optional transformed DataFrame, for primitives that produce
  data downstream tasks consume (e.g. `prepare`, `segment_kmeans`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel

from digest.findings import Findings

if TYPE_CHECKING:
    import pandas as pd


@dataclass(eq=False)
class PrimitiveOutput:
    findings: Findings
    dataframe: pd.DataFrame | None = None


RunFn = Callable[..., PrimitiveOutput]


@dataclass(frozen=True)
class Primitive:
    name: str
    params_model: type[BaseModel]
    findings_model: type[Findings]
    run: RunFn


_registry: dict[str, Primitive] = {}


def register(p: Primitive) -> None:
    if p.name in _registry:
        raise ValueError(f"Primitive {p.name!r} already registered")
    _registry[p.name] = p


def get(name: str) -> Primitive:
    try:
        return _registry[name]
    except KeyError as e:
        available = sorted(_registry)
        raise KeyError(f"Unknown primitive: {name!r}. Available: {available}") from e


def all_primitives() -> dict[str, Primitive]:
    """Return a copy of the registry; for introspection (CLI `digest list`)."""
    return dict(_registry)


def _import_all() -> None:
    """Import every primitive module so they self-register.

    Called by orchestrator/CLI bootstrap. Kept minimal so test code can
    register isolated primitives without pulling in the full library.
    """
    from digest.primitives import (  # noqa: F401
        compare_groups,
        composite_index,
        correlate,
        descriptive,
        detect_outliers,
        forecast_arima,
        group_ranking,
        keyword_themes,
        pairwise_compare,
        prepare,
        profile_groups,
        segment_kmeans,
        sentiment_classify,
        time_series_profile,
        trend_detection,
    )


__all__ = [
    "Primitive",
    "PrimitiveOutput",
    "RunFn",
    "_import_all",
    "_registry",
    "all_primitives",
    "get",
    "register",
]
