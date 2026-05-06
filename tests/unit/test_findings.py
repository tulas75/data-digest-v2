"""Tests for the Findings base model."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from digest.findings import Findings


class _Sample(Findings):
    x: float
    items: list[str]


def test_findings_serializes_with_stable_field_order() -> None:
    a = _Sample(primitive="x", x=1.5, items=["b", "a"])
    b = _Sample(primitive="x", x=1.5, items=["b", "a"])
    assert a.model_dump_json() == b.model_dump_json()


def test_findings_is_frozen() -> None:
    f = _Sample(primitive="x", x=1.5, items=["a"])
    with pytest.raises(ValidationError):
        f.x = 2.0


def test_findings_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        _Sample(primitive="x", x=1.5, items=["a"], unknown=42)  # type: ignore[call-arg]


def test_findings_requires_primitive_field() -> None:
    with pytest.raises(ValidationError):
        _Sample(x=1.5, items=["a"])  # type: ignore[call-arg]
