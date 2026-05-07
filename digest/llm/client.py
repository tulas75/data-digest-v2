"""Thin LiteLLM wrapper for narrative + structured calls.

Two entrypoints:

- `complete_text(system, user, ...)` for free-form generation (narrative).
- `complete_structured(system, user, schema, ...)` for JSON-schema-constrained
  generation. On validation failure we retry once with a corrective hint and
  raise `LLMValidationError` if the second attempt also fails.

Configuration is environment-driven, with a `.env` file at the repo root
auto-loaded at import time. Five knobs:

- ``OPENAI_API_BASE``: URL of the OpenAI-compatible server (llama.cpp, vLLM,
  LM Studio, Ollama, ...). Defaults to ``http://localhost:8080/v1``.
- ``OPENAI_API_KEY``: placeholder for the local server. Defaults to ``sk-no-key``.
- ``NARRATIVE_DEFAULT_MODEL``: default model for the narrative role
  (executive summary + per-section paragraphs).
- ``GLUE_DEFAULT_MODEL``: default model for structured glue calls used by
  primitives like ``sentiment_classify``.
- ``GENERATOR_MODEL``: default model for ``digest generate`` (the profile
  proposer). Separate from ``GLUE_DEFAULT_MODEL`` because the generator
  often benefits from a stronger model than per-row classification glue.

LiteLLM model id conventions still apply: the ``openai/`` prefix routes the
call through ``OPENAI_API_BASE``; ``deepseek/deepseek-chat`` hits DeepSeek's
hosted API and requires ``DEEPSEEK_API_KEY`` in the environment.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import litellm
import tiktoken
from pydantic import BaseModel, ValidationError


def _load_dotenv(*, override: bool = False) -> Path | None:
    """Lightweight `.env` loader. Walks up from this file looking for a
    `.env` at a project root, parses ``KEY=VALUE`` lines, and populates
    ``os.environ``. Real environment variables take precedence by default
    (set ``override=True`` to flip that). No external dependency.
    """
    here = Path(__file__).resolve()
    candidate: Path | None = None
    for parent in here.parents:
        path = parent / ".env"
        if path.exists():
            candidate = path
            break
    if candidate is None:
        return None
    try:
        text = candidate.read_text(encoding="utf-8")
    except OSError:
        return None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        # Strip a single matching pair of surrounding quotes.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
    return candidate


_load_dotenv()


def _env_or(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value else default


_LOCAL_DEFAULT_MODEL = "openai/Qwen3.5-9B-Q4_K_M.gguf"

NARRATIVE_DEFAULT_MODEL = _env_or("NARRATIVE_DEFAULT_MODEL", _LOCAL_DEFAULT_MODEL)
GLUE_DEFAULT_MODEL = _env_or("GLUE_DEFAULT_MODEL", _LOCAL_DEFAULT_MODEL)
GENERATOR_DEFAULT_MODEL = _env_or("GENERATOR_MODEL", GLUE_DEFAULT_MODEL)

_TOKENIZER = tiktoken.encoding_for_model("gpt-4")


class LLMValidationError(Exception):
    """Raised after two consecutive failed parse/validation attempts."""

    def __init__(self, message: str, last_response: str, last_error: str) -> None:
        super().__init__(message)
        self.last_response = last_response
        self.last_error = last_error


def count_tokens(text: str) -> int:
    """Return token count using GPT-4's tokenizer as a stable proxy.

    Used for prompt-size assertions (AC-3). Actual token counts at the
    provider differ slightly but the order of magnitude is reliable.
    """
    if not text:
        return 0
    return len(_TOKENIZER.encode(text))


def _glue_api_base() -> str:
    return os.getenv("OPENAI_API_BASE", "http://localhost:8080/v1")


def _glue_api_key() -> str:
    return os.getenv("OPENAI_API_KEY", "sk-no-key")


def _is_glue_model(model: str) -> bool:
    """OpenAI-compatible local server models route through OPENAI_API_BASE."""
    return model.startswith("openai/")


def complete_text(
    system: str,
    user: str,
    *,
    model: str = NARRATIVE_DEFAULT_MODEL,
    max_tokens: int = 2000,
    temperature: float = 0.2,
    api_base: str | None = None,
    api_key: str | None = None,
) -> str:
    """Run a single-turn text completion. Returns the assistant message string."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if _is_glue_model(model):
        kwargs["api_base"] = api_base or _glue_api_base()
        kwargs["api_key"] = api_key or _glue_api_key()
    elif api_base is not None or api_key is not None:
        if api_base is not None:
            kwargs["api_base"] = api_base
        if api_key is not None:
            kwargs["api_key"] = api_key

    response = litellm.completion(**kwargs)
    content = response.choices[0].message.content
    return str(content)


def complete_structured[T: BaseModel](
    system: str,
    user: str,
    schema: type[T],
    *,
    model: str = GLUE_DEFAULT_MODEL,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    api_base: str | None = None,
    api_key: str | None = None,
) -> T:
    """Run a structured completion validated against a Pydantic schema.

    On validation failure, retries once with a follow-up message that
    includes the failed response and the validation error. Raises
    `LLMValidationError` if the second attempt also fails.
    """
    json_schema = schema.model_json_schema()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    base_kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": json_schema},
        },
    }
    if _is_glue_model(model):
        base_kwargs["api_base"] = api_base or _glue_api_base()
        base_kwargs["api_key"] = api_key or _glue_api_key()
    else:
        if api_base is not None:
            base_kwargs["api_base"] = api_base
        if api_key is not None:
            base_kwargs["api_key"] = api_key

    last_response = ""
    last_error = ""
    for attempt in range(2):
        response = litellm.completion(messages=messages, **base_kwargs)
        last_response = str(response.choices[0].message.content or "")
        try:
            return schema.model_validate_json(last_response)
        except (ValidationError, json.JSONDecodeError) as e:
            last_error = str(e)
            if attempt == 0:
                messages = [
                    *messages,
                    {"role": "assistant", "content": last_response},
                    {
                        "role": "user",
                        "content": (
                            "Your previous output failed validation: "
                            f"{last_error}. Output ONLY the JSON now."
                        ),
                    },
                ]

    raise LLMValidationError(
        f"structured output failed validation twice: {last_error}",
        last_response=last_response,
        last_error=last_error,
    )
