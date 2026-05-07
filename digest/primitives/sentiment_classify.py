"""`sentiment_classify` primitive - LLM-driven per-response sentiment labels.

This primitive is the only built-in primitive that calls an LLM. The legacy
data-digest-pipeline used a coarse aggregate sentiment classification on
free-text columns; v2 reproduces that capability via small structured calls
to the glue model (Qwen3.5-9B by default).

Determinism caveat
==================
The findings emit ``deterministic=False`` so the manifest writer can mark
the run nondeterministic. AC-1 (byte-identical reruns) does NOT hold for
profiles using this primitive. Consumers that require strict determinism
should either disable this primitive or set ``narrative.enabled=false``
and remove ``sentiment_classify`` from the spec.

Each batch is one ``complete_structured`` call against the glue model with
a Pydantic schema. On any per-batch failure (transport, validation, length
mismatch), every row in that batch falls back to ``fallback_category`` so
one bad batch does not lose the run.
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from digest.findings import Findings
from digest.llm.client import GLUE_DEFAULT_MODEL, complete_structured
from digest.primitives.base import Primitive, PrimitiveOutput, register

DEFAULT_CATEGORIES: tuple[str, ...] = ("positive", "neutral", "constructive")


class SentimentClassifyParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text_columns: list[str] = Field(min_length=1)
    categories: list[str] = Field(default=list(DEFAULT_CATEGORIES), min_length=2)
    group_by: str | None = None
    batch_size: int = Field(default=8, ge=1, le=32)
    model: str | None = None
    fallback_category: str | None = None


class CategoryCount(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: str
    count: int
    pct: float


class GroupSentiment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    n: int
    counts: list[CategoryCount]


class SentimentClassifyFindings(Findings):
    text_columns: list[str]
    categories: list[str]
    group_by: str | None
    n_responses: int
    n_classified: int
    n_fallback: int
    counts: list[CategoryCount]
    by_group: list[GroupSentiment]
    deterministic: bool = False


class _BatchSchema(BaseModel):
    """Schema for a single LLM batch response."""

    model_config = ConfigDict(extra="forbid")

    labels: list[str]


_SYSTEM_PROMPT = (
    "You classify short free-text responses into one category each. "
    "Output JSON with a single key 'labels' whose value is an array of "
    "category strings, one per input text in the same order as the input. "
    "Use only the categories from the provided list - no other words."
)


def _validate_columns(
    df: pd.DataFrame, text_cols: list[str], group_by: str | None
) -> None:
    needed = list(text_cols) + ([group_by] if group_by else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(
            f"sentiment_classify: columns missing from dataframe: {missing}"
        )


def _row_text(row: pd.Series, text_cols: list[str]) -> str:
    parts: list[str] = []
    for c in text_cols:
        v = row.get(c)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        s = str(v).strip()
        if s:
            parts.append(s)
    return " | ".join(parts)


def _build_batch_user_prompt(texts: list[str], categories: list[str]) -> str:
    enumerated = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
    return (
        f"Categories: {', '.join(categories)}\n\n"
        f"Texts to classify ({len(texts)} total):\n{enumerated}\n\n"
        f"Return one label per text, in the same order, drawn from the "
        f"categories list. Output JSON with a 'labels' array of length {len(texts)}."
    )


def _classify_batch(
    texts: list[str],
    categories: list[str],
    fallback: str,
    model: str | None,
) -> list[str]:
    user = _build_batch_user_prompt(texts, categories)
    try:
        result = complete_structured(
            _SYSTEM_PROMPT,
            user,
            _BatchSchema,
            model=model or GLUE_DEFAULT_MODEL,
            max_tokens=512,
            temperature=0.0,
        )
    except Exception:
        return [fallback] * len(texts)

    labels = result.labels
    if len(labels) != len(texts):
        return [fallback] * len(texts)
    cat_set = set(categories)
    cleaned: list[str] = []
    for label in labels:
        normalised = label.strip().lower()
        match = next((c for c in categories if c.lower() == normalised), None)
        cleaned.append(match if match in cat_set else fallback)
    return cleaned


def _aggregate(
    labels: list[str], categories: list[str], n_total: int
) -> list[CategoryCount]:
    counts = dict.fromkeys(categories, 0)
    for label in labels:
        if label in counts:
            counts[label] += 1
    out: list[CategoryCount] = []
    for c in categories:
        n = counts[c]
        pct = (100.0 * n / n_total) if n_total else 0.0
        out.append(CategoryCount(category=c, count=n, pct=round(pct, 3)))
    return out


def run(
    df: pd.DataFrame,
    params: SentimentClassifyParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed  # the LLM is the source of nondeterminism; seed has no effect here
    _validate_columns(df, params.text_columns, params.group_by)

    fallback = params.fallback_category or params.categories[0]
    if fallback not in params.categories:
        raise ValueError(
            f"sentiment_classify: fallback_category {fallback!r} "
            f"not in categories {params.categories}"
        )

    # Map original DataFrame index -> non-empty text. We only call the LLM on
    # rows with text, but we keep a label slot for every row so per-group
    # aggregation lines up with the input order.
    indexed_texts: list[tuple[int, str]] = []
    for pos, (_, row) in enumerate(df.iterrows()):
        text = _row_text(row, params.text_columns)
        if text:
            indexed_texts.append((pos, text))

    labels_by_pos: dict[int, str] = {}
    n_fallback = 0
    for batch_start in range(0, len(indexed_texts), params.batch_size):
        batch = indexed_texts[batch_start : batch_start + params.batch_size]
        batch_texts = [t for _, t in batch]
        batch_labels = _classify_batch(
            batch_texts, params.categories, fallback, params.model
        )
        for (pos, _), label in zip(batch, batch_labels, strict=True):
            labels_by_pos[pos] = label
            if label == fallback and len(batch_labels) > 0 and all(
                lab == fallback for lab in batch_labels
            ):
                # Heuristic: a whole batch returning the fallback usually
                # means the LLM call failed and we filled in defaults.
                n_fallback += 1

    classified_labels = list(labels_by_pos.values())
    n_classified = len(classified_labels)
    counts = _aggregate(classified_labels, params.categories, n_classified)

    by_group: list[GroupSentiment] = []
    if params.group_by is not None:
        group_col = df[params.group_by].astype(str).tolist()
        for name in sorted({g for g in group_col if g and g != "nan"}):
            group_labels = [
                labels_by_pos[pos]
                for pos in labels_by_pos
                if group_col[pos] == name
            ]
            group_n = len(group_labels)
            group_counts = _aggregate(group_labels, params.categories, group_n)
            by_group.append(GroupSentiment(name=name, n=group_n, counts=group_counts))

    findings = SentimentClassifyFindings(
        primitive="sentiment_classify",
        text_columns=list(params.text_columns),
        categories=list(params.categories),
        group_by=params.group_by,
        n_responses=len(df),
        n_classified=n_classified,
        n_fallback=n_fallback,
        counts=counts,
        by_group=by_group,
    )
    return PrimitiveOutput(findings=findings)


primitive = Primitive(
    name="sentiment_classify",
    params_model=SentimentClassifyParams,
    findings_model=SentimentClassifyFindings,
    run=run,
)
register(primitive)
