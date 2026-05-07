"""Tests for the LiteLLM client wrapper."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from digest.llm.client import (
    GLUE_DEFAULT_MODEL,
    NARRATIVE_DEFAULT_MODEL,
    LLMValidationError,
    complete_structured,
    complete_text,
    count_tokens,
)


def _fake_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


# ---------- count_tokens ----------


def test_count_tokens_returns_int() -> None:
    n = count_tokens("hello world")
    assert isinstance(n, int)
    assert n > 0


def test_count_tokens_empty_is_zero() -> None:
    assert count_tokens("") == 0


# ---------- complete_text ----------


def test_complete_text_returns_message_content() -> None:
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("Hello, world.")
        out = complete_text("sys", "user")
    assert out == "Hello, world."


def test_complete_text_uses_narrative_model_by_default() -> None:
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("ok")
        complete_text("sys", "user")
    kwargs = comp.call_args.kwargs
    assert kwargs["model"] == NARRATIVE_DEFAULT_MODEL


def test_complete_text_passes_messages_in_order() -> None:
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response("ok")
        complete_text("system prompt", "user prompt")
    msgs = comp.call_args.kwargs["messages"]
    assert msgs[0] == {"role": "system", "content": "system prompt"}
    assert msgs[1] == {"role": "user", "content": "user prompt"}


# ---------- complete_structured ----------


class _Schema(BaseModel):
    answer: int
    label: str


def test_complete_structured_returns_validated_instance() -> None:
    payload = '{"answer": 42, "label": "ok"}'
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        out = complete_structured("sys", "user", _Schema)
    assert isinstance(out, _Schema)
    assert out.answer == 42
    assert out.label == "ok"


def test_complete_structured_uses_glue_model_by_default() -> None:
    payload = '{"answer": 1, "label": "x"}'
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        complete_structured("sys", "user", _Schema)
    assert comp.call_args.kwargs["model"] == GLUE_DEFAULT_MODEL


def test_complete_structured_sends_response_format_json_schema() -> None:
    payload = '{"answer": 1, "label": "x"}'
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        complete_structured("sys", "user", _Schema)
    rf = comp.call_args.kwargs.get("response_format")
    assert rf is not None
    assert rf["type"] == "json_schema"
    assert "schema" in rf["json_schema"]


def test_complete_structured_routes_glue_api_base_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    payload = '{"answer": 1, "label": "x"}'
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        complete_structured("sys", "user", _Schema)
    assert comp.call_args.kwargs["api_base"] == "http://localhost:8080/v1"
    assert comp.call_args.kwargs["api_key"] == "sk-no-key"


def test_complete_structured_honors_env_api_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "http://other:9999/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    payload = '{"answer": 1, "label": "x"}'
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.return_value = _fake_response(payload)
        complete_structured("sys", "user", _Schema)
    assert comp.call_args.kwargs["api_base"] == "http://other:9999/v1"
    assert comp.call_args.kwargs["api_key"] == "secret"


def test_complete_structured_retries_once_on_validation_failure() -> None:
    bad = "not json at all"
    good = '{"answer": 7, "label": "yes"}'
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.side_effect = [_fake_response(bad), _fake_response(good)]
        out = complete_structured("sys", "user", _Schema)
    assert out.answer == 7
    assert comp.call_count == 2

    # Second call must include the assistant's bad reply + a corrective message
    second_msgs: list[dict[str, Any]] = comp.call_args_list[1].kwargs["messages"]
    roles = [m["role"] for m in second_msgs]
    assert "assistant" in roles
    assert any("validation" in m["content"].lower() for m in second_msgs if m["role"] == "user")


def test_complete_structured_raises_after_two_failures() -> None:
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.side_effect = [_fake_response("garbage"), _fake_response("still garbage")]
        with pytest.raises(LLMValidationError):
            complete_structured("sys", "user", _Schema)
    assert comp.call_count == 2


def test_complete_structured_retries_on_pydantic_validation_error() -> None:
    """Valid JSON but wrong shape — should still retry once."""
    bad_shape = '{"answer": "not-an-int", "label": 5}'
    good = '{"answer": 1, "label": "ok"}'
    with patch("digest.llm.client.litellm.completion") as comp:
        comp.side_effect = [_fake_response(bad_shape), _fake_response(good)]
        out = complete_structured("sys", "user", _Schema)
    assert out.label == "ok"
    assert comp.call_count == 2


# ---------- .env loader + role-default models ----------


def test_load_dotenv_does_not_override_existing_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing process env wins over .env unless override=True."""
    from digest.llm.client import _load_dotenv

    repo_root = Path(__file__).resolve().parents[2]
    dotenv = repo_root / ".env"
    pre_existed = dotenv.exists()
    original = dotenv.read_text(encoding="utf-8") if pre_existed else None
    dotenv.write_text("DIGEST_DOTENV_PRECEDENCE_TEST=from-dotenv\n")
    monkeypatch.setenv("DIGEST_DOTENV_PRECEDENCE_TEST", "from-shell")
    try:
        _load_dotenv()
        assert os.environ["DIGEST_DOTENV_PRECEDENCE_TEST"] == "from-shell"
        _load_dotenv(override=True)
        assert os.environ["DIGEST_DOTENV_PRECEDENCE_TEST"] == "from-dotenv"
    finally:
        if original is not None:
            dotenv.write_text(original)
        else:
            dotenv.unlink()


def test_load_dotenv_returns_path_when_file_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loader returns the resolved Path on hit, None on miss."""
    from digest.llm.client import _load_dotenv

    repo_root = Path(__file__).resolve().parents[2]
    dotenv = repo_root / ".env"
    pre_existed = dotenv.exists()
    original = dotenv.read_text(encoding="utf-8") if pre_existed else None
    dotenv.write_text("DIGEST_DOTENV_RETURN_TEST=ok\n")
    try:
        result = _load_dotenv()
        assert result is not None
        assert result.name == ".env"
    finally:
        if original is not None:
            dotenv.write_text(original)
        else:
            dotenv.unlink()
        os.environ.pop("DIGEST_DOTENV_RETURN_TEST", None)


def test_role_defaults_split_narrative_glue_generator() -> None:
    """The three role-default symbols exist and carry valid LiteLLM model
    ids (provider-prefixed). Each role can be aimed at a different model
    via its own env var without affecting the others."""
    from digest.llm.client import (
        GENERATOR_DEFAULT_MODEL,
        GLUE_DEFAULT_MODEL,
        NARRATIVE_DEFAULT_MODEL,
    )

    for value in (NARRATIVE_DEFAULT_MODEL, GLUE_DEFAULT_MODEL, GENERATOR_DEFAULT_MODEL):
        assert isinstance(value, str)
        assert value.strip()
        assert "/" in value  # provider-prefix convention


def test_generator_uses_generator_default_model() -> None:
    """Wiring check: digest.generator imports GENERATOR_DEFAULT_MODEL,
    not GLUE_DEFAULT_MODEL, so a GENERATOR_MODEL env var actually
    routes the generator's call independently."""
    import digest.generator as gen

    assert hasattr(gen, "GENERATOR_DEFAULT_MODEL")
    assert not hasattr(gen, "GLUE_DEFAULT_MODEL")
