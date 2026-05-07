"""Structured glue calls — param_fill and classify.

These are the two LLM call types the orchestrator and (later) the profile
generator use. Both go to the small local glue model, both return
Pydantic-validated objects, both are single round-trips.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, create_model

from digest.llm.client import complete_structured

_AUTO_MARKER = "auto"


def _auto_keys(params: dict[str, Any]) -> list[str]:
    return [k for k, v in params.items() if isinstance(v, str) and v == _AUTO_MARKER]


def _validate_keys_against_schema(keys: list[str], schema: type[BaseModel]) -> None:
    declared = set(schema.model_fields)
    unknown = [k for k in keys if k not in declared]
    if unknown:
        raise ValueError(
            f"param_fill: keys not declared on {schema.__name__}: {unknown}"
        )


def _subschema_for_auto_keys(
    parent: type[BaseModel], keys: list[str]
) -> type[BaseModel]:
    """Build a Pydantic model with one field per `auto` key, typed as parent."""
    field_defs: dict[str, Any] = {}
    for k in keys:
        info = parent.model_fields[k]
        field_defs[k] = (info.annotation, ...)
    sub: type[BaseModel] = create_model(
        f"_{parent.__name__}Auto",
        __config__=ConfigDict(extra="forbid"),
        **field_defs,
    )
    return sub


def param_fill(
    primitive_name: str,
    explicit_params: dict[str, Any],
    dataset_summary: str,
    schema: type[BaseModel],
) -> BaseModel:
    """Resolve "auto" markers in `explicit_params` against `schema`.

    Fields with explicit values stay as-is; only `"auto"` strings are
    replaced by the LLM's choices. Returns a fully-populated `schema`.
    """
    auto = _auto_keys(explicit_params)
    if not auto:
        return schema.model_validate(explicit_params)

    _validate_keys_against_schema(auto, schema)

    sub_schema = _subschema_for_auto_keys(schema, auto)

    system = (
        "You choose parameter values for a data analysis primitive. "
        "Output ONLY the JSON object matching the requested schema. "
        "Pick values that fit the dataset summary. Do not explain."
    )
    user = (
        f"Primitive: {primitive_name}\n"
        f"Dataset summary: {dataset_summary}\n"
        f"Choose values for these parameters: {sorted(auto)}"
    )
    filled = complete_structured(system, user, sub_schema)

    merged = dict(explicit_params)
    for k in auto:
        merged[k] = getattr(filled, k)
    return schema.model_validate(merged)


def classify(
    value: str,
    options: list[str],
    *,
    description: str = "",
) -> str:
    """Pick one element of `options` for `value`. Returns the chosen string."""
    if len(options) < 2:
        raise ValueError("classify: need at least 2 options")

    schema: type[BaseModel] = create_model(
        "_Choice",
        __config__=ConfigDict(extra="forbid"),
        choice=(Literal[tuple(options)], ...),
    )

    system = (
        "You classify values into one of the provided options. "
        "Output ONLY the JSON object with the chosen option. Do not explain."
    )
    user_lines = [f"Value: {value}"]
    if description:
        user_lines.append(f"Question: {description}")
    user_lines.append(f"Options: {options}")
    user = "\n".join(user_lines)

    result = complete_structured(system, user, schema)
    return str(result.choice)  # type: ignore[attr-defined]
