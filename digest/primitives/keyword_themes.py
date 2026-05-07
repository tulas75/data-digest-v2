"""`keyword_themes` primitive - deterministic theme extraction from free text.

The legacy data-digest-pipeline classified qualitative q15/q17 responses by
matching simple keyword dictionaries (Italian: "Metodologia Didattica" ->
practical exercises, "Durata e Tempo" -> duration, etc.). v2 keeps the same
shape but exposes the theme dictionary as a parameter so it works for any
language and any survey.

Deterministic by design: each response is scanned for substring matches
against lowercased keywords; a response counts once per theme regardless
of how many of that theme's keywords appear. Tied counts are sorted by
theme name to keep output byte-identical across runs (AC-1).
"""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register


class KeywordThemesParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text_columns: list[str] = Field(min_length=1)
    theme_dictionary: dict[str, list[str]] = Field(min_length=1)
    group_by: str | None = None
    top_k_quotes: int = Field(default=3, ge=0, le=10)
    quote_max_chars: int = Field(default=160, ge=20, le=1000)


class ThemeCount(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    theme: str
    count: int
    pct: float
    quotes: list[str]


class GroupThemes(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    n: int
    themes: list[ThemeCount]


class KeywordThemesFindings(Findings):
    text_columns: list[str]
    group_by: str | None
    n_responses: int
    themes: list[ThemeCount]
    by_group: list[GroupThemes]


def _validate(
    df: pd.DataFrame, text_cols: list[str], group_by: str | None
) -> None:
    needed = list(text_cols) + ([group_by] if group_by else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"keyword_themes: columns missing from dataframe: {missing}")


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


def _matches_theme(lowered: str, keywords: list[str]) -> bool:
    return any(k.lower() in lowered for k in keywords if k)


def _truncate(s: str, max_chars: int) -> str:
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1].rstrip() + "…"


def _theme_counts(
    texts: list[str],
    theme_dict: dict[str, list[str]],
    *,
    n_total: int,
    top_k_quotes: int,
    quote_max_chars: int,
) -> list[ThemeCount]:
    out: list[ThemeCount] = []
    # Sort theme names so output is stable regardless of dict iteration order.
    for theme in sorted(theme_dict):
        keywords = theme_dict[theme]
        count = 0
        quotes: list[str] = []
        for text in texts:
            if not text:
                continue
            lowered = text.lower()
            if _matches_theme(lowered, keywords):
                count += 1
                if len(quotes) < top_k_quotes:
                    quotes.append(_truncate(text, quote_max_chars))
        pct = (100.0 * count / n_total) if n_total else 0.0
        out.append(
            ThemeCount(theme=theme, count=count, pct=round(pct, 3), quotes=quotes)
        )
    # Stable secondary order by descending count for human readability;
    # tie-break by theme name (already sorted above).
    out.sort(key=lambda t: (-t.count, t.theme))
    return out


def run(
    df: pd.DataFrame,
    params: KeywordThemesParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    del seed  # text matching is deterministic
    _validate(df, params.text_columns, params.group_by)

    texts = [_row_text(row, params.text_columns) for _, row in df.iterrows()]
    non_empty = [t for t in texts if t]
    n_responses = len(non_empty)

    overall = _theme_counts(
        non_empty,
        params.theme_dictionary,
        n_total=n_responses,
        top_k_quotes=params.top_k_quotes,
        quote_max_chars=params.quote_max_chars,
    )

    by_group: list[GroupThemes] = []
    if params.group_by is not None:
        group_col = df[params.group_by].astype(str)
        for name in sorted(group_col.dropna().unique()):
            mask = group_col == name
            sub_texts = [t for t, m in zip(texts, mask, strict=True) if m and t]
            group_n = len(sub_texts)
            group_themes = _theme_counts(
                sub_texts,
                params.theme_dictionary,
                n_total=group_n,
                top_k_quotes=params.top_k_quotes,
                quote_max_chars=params.quote_max_chars,
            )
            by_group.append(GroupThemes(name=name, n=group_n, themes=group_themes))

    findings = KeywordThemesFindings(
        primitive="keyword_themes",
        text_columns=list(params.text_columns),
        group_by=params.group_by,
        n_responses=n_responses,
        themes=overall,
        by_group=by_group,
    )
    return PrimitiveOutput(findings=findings)


primitive = Primitive(
    name="keyword_themes",
    params_model=KeywordThemesParams,
    findings_model=KeywordThemesFindings,
    run=run,
)
register(primitive)
