"""Tests for the Primitive registry and PrimitiveOutput dataclass."""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
import pytest
from pydantic import BaseModel

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, _registry, get, register


class _Params(BaseModel):
    pass


class _F(Findings):
    pass


def _run(df: pd.DataFrame, params: _Params, *, seed: int | None = None) -> PrimitiveOutput:
    return PrimitiveOutput(findings=_F(primitive="dummy"))


@pytest.fixture(autouse=True)
def _isolated_registry() -> Iterator[None]:
    saved = dict(_registry)
    _registry.clear()
    try:
        yield
    finally:
        _registry.clear()
        _registry.update(saved)


def test_register_and_get_round_trip() -> None:
    p = Primitive(name="dummy", params_model=_Params, findings_model=_F, run=_run)
    register(p)
    assert get("dummy") is p


def test_register_rejects_duplicate_name() -> None:
    p = Primitive(name="dummy", params_model=_Params, findings_model=_F, run=_run)
    register(p)
    with pytest.raises(ValueError, match="already registered"):
        register(p)


def test_get_unknown_primitive_lists_available() -> None:
    p = Primitive(name="dummy", params_model=_Params, findings_model=_F, run=_run)
    register(p)
    with pytest.raises(KeyError, match="dummy"):
        get("missing")


def test_primitive_output_holds_findings_chart_dataframe() -> None:
    df = pd.DataFrame({"a": [1, 2, 3]})
    out = PrimitiveOutput(findings=_F(primitive="dummy"), chart_png=b"\x89PNG", dataframe=df)
    assert out.findings.primitive == "dummy"
    assert out.chart_png == b"\x89PNG"
    assert out.dataframe is df
