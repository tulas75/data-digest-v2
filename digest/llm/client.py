"""Thin LiteLLM wrapper for narrative + structured calls.

Two entrypoints:

- `complete_text(system, user, ...)` for free-form generation (narrative).
- `complete_structured(system, user, schema, ...)` for JSON-schema-constrained
  generation. On validation failure we retry once with a corrective hint and
  raise `LLMValidationError` if the second attempt also fails.

Defaults match `ROADMAP.md`'s locked decisions: narrative goes to
`deepseek/deepseek-chat`, glue goes to a local llama.cpp server identified
by `openai/Qwen3.5-9B-Q4_K_M.gguf` at `http://localhost:8080/v1`.
"""

from __future__ import annotations

import json
import os
from typing import Any

import litellm
import tiktoken
from pydantic import BaseModel, ValidationError

#NARRATIVE_DEFAULT_MODEL = "deepseek/deepseek-chat"
NARRATIVE_DEFAULT_MODEL = "openai/Qwen3.5-9B-Q4_K_M.gguf"
GLUE_DEFAULT_MODEL = "openai/Qwen3.5-9B-Q4_K_M.gguf"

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
