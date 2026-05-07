"""Tests for digest/llm/glue.py — param_fill and classify."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel, ConfigDict, Field

from digest.llm.glue import classify, param_fill


def _fake_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


# ---------- param_fill ----------


class _SegmentParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    features: list[str] = Field(min_length=1)
    k: int = Field(default=4, ge=2)
    scale: bool = True
    random_state: int = 42


def test_param_fill_resolves_auto_marker() -> None:
    explicit = {"features": ["a", "b"], "k": "auto"}
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response('{"k": 3}')
        result = param_fill(
            "segment_kmeans", explicit, "20 rows, 2 numeric cols", _SegmentParams
        )
    assert isinstance(result, _SegmentParams)
    assert result.k == 3
    assert result.features == ["a", "b"]


def test_param_fill_no_auto_markers_skips_llm() -> None:
    explicit = {"features": ["a", "b"], "k": 4}
    with patch("digest.llm.client.litellm.completion") as comp:
        result = param_fill("segment_kmeans", explicit, "summary", _SegmentParams)
    assert comp.call_count == 0
    assert result.k == 4


def test_param_fill_uses_glue_model() -> None:
    from digest.llm.client import GLUE_DEFAULT_MODEL

    explicit = {"features": ["a"], "k": "auto"}
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response('{"k": 2}')
        param_fill("segment_kmeans", explicit, "summary", _SegmentParams)
    assert comp.call_args.kwargs["model"] == GLUE_DEFAULT_MODEL


def test_param_fill_prompt_mentions_primitive_and_summary() -> None:
    explicit = {"features": ["a"], "k": "auto"}
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response('{"k": 2}')
        param_fill("segment_kmeans", explicit, "20 rows, foo bar", _SegmentParams)
    msgs = comp.call_args.kwargs["messages"]
    user_text = next(m["content"] for m in msgs if m["role"] == "user")
    assert "segment_kmeans" in user_text
    assert "20 rows, foo bar" in user_text


def test_param_fill_raises_on_unknown_param() -> None:
    explicit = {"unknown_param": "auto", "features": ["a"]}
    with pytest.raises(ValueError, match="not declared"):
        param_fill("segment_kmeans", explicit, "summary", _SegmentParams)


# ---------- classify ----------


def test_classify_returns_one_of_options() -> None:
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response('{"choice": "high"}')
        out = classify("$1.2M revenue", ["low", "medium", "high"])
    assert out == "high"


def test_classify_uses_glue_model() -> None:
    from digest.llm.client import GLUE_DEFAULT_MODEL

    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response('{"choice": "a"}')
        classify("v", ["a", "b"])
    assert comp.call_args.kwargs["model"] == GLUE_DEFAULT_MODEL


def test_classify_includes_description_in_prompt() -> None:
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response('{"choice": "yes"}')
        classify("$500", ["yes", "no"], description="Is this expensive?")
    msgs = comp.call_args.kwargs["messages"]
    user_text = next(m["content"] for m in msgs if m["role"] == "user")
    assert "Is this expensive?" in user_text


def test_classify_requires_at_least_two_options() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        classify("v", ["only"])
