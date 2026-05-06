"""Base Findings model for primitive structured outputs.

All primitive outputs subclass `Findings`. JSON serialization must be stable
(byte-identical) across runs for AC-1 — never use `set` types in subclasses,
and sort any collection that does not have a natural order before storing it.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Findings(BaseModel):
    """Base for structured primitive outputs.

    Subclasses describe the shape of one primitive's findings. The base is
    `frozen` so test assertions on hash stability remain meaningful, and
    `extra="forbid"` so typos in primitive code surface immediately.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    primitive: str
