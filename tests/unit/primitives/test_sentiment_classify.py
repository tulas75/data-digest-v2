"""Tests for the `sentiment_classify` primitive (mock-LLM only)."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from digest.primitives.sentiment_classify import (
    SentimentClassifyParams,
    _BatchSchema,
    run,
)


def _df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "Loved the trainer",
                "Could be shorter",
                "Excellent material and pace",
                None,
                "Useful but tiring",
                "Great experience overall",
            ],
            "track": ["A", "A", "B", "A", "B", "B"],
        }
    )


def _stub(labels: list[str]) -> _BatchSchema:
    return _BatchSchema(labels=labels)


def test_sentiment_classify_marks_findings_nondeterministic() -> None:
    df = _df()
    with patch(
        "digest.primitives.sentiment_classify.complete_structured",
        return_value=_stub(["positive"] * 5),
    ):
        out = run(df, SentimentClassifyParams(text_columns=["text"]))
    assert out.findings.deterministic is False  # type: ignore[attr-defined]


def test_sentiment_classify_aggregates_counts() -> None:
    df = _df()
    with patch(
        "digest.primitives.sentiment_classify.complete_structured",
        return_value=_stub(
            ["positive", "constructive", "positive", "constructive", "positive"]
        ),
    ):
        out = run(df, SentimentClassifyParams(text_columns=["text"]))
    counts = {c.category: c.count for c in out.findings.counts}  # type: ignore[attr-defined]
    assert counts["positive"] == 3
    assert counts["constructive"] == 2
    assert counts["neutral"] == 0
    # n_classified excludes the empty/None row.
    assert out.findings.n_classified == 5  # type: ignore[attr-defined]


def test_sentiment_classify_falls_back_on_batch_failure() -> None:
    df = _df()
    with patch(
        "digest.primitives.sentiment_classify.complete_structured",
        side_effect=RuntimeError("transport failure"),
    ):
        out = run(
            df,
            SentimentClassifyParams(text_columns=["text"], fallback_category="neutral"),
        )
    counts = {c.category: c.count for c in out.findings.counts}  # type: ignore[attr-defined]
    assert counts["neutral"] == 5  # all 5 non-empty rows fell back


def test_sentiment_classify_falls_back_on_length_mismatch() -> None:
    df = _df()
    with patch(
        "digest.primitives.sentiment_classify.complete_structured",
        return_value=_stub(["positive", "neutral"]),  # too few labels
    ):
        out = run(
            df,
            SentimentClassifyParams(
                text_columns=["text"],
                fallback_category="neutral",
                batch_size=8,
            ),
        )
    counts = {c.category: c.count for c in out.findings.counts}  # type: ignore[attr-defined]
    assert counts["neutral"] == 5


def test_sentiment_classify_normalises_unknown_label_to_fallback() -> None:
    df = _df()
    with patch(
        "digest.primitives.sentiment_classify.complete_structured",
        return_value=_stub(
            ["positive", "WHATEVER", "constructive", "Positive", "neutral"]
        ),
    ):
        out = run(
            df,
            SentimentClassifyParams(
                text_columns=["text"], fallback_category="neutral"
            ),
        )
    counts = {c.category: c.count for c in out.findings.counts}  # type: ignore[attr-defined]
    # "Positive" matches case-insensitively. "WHATEVER" falls back.
    assert counts["positive"] == 2
    assert counts["constructive"] == 1
    assert counts["neutral"] == 2


def test_sentiment_classify_per_group_breakdown() -> None:
    df = _df()
    with patch(
        "digest.primitives.sentiment_classify.complete_structured",
        return_value=_stub(
            ["positive", "constructive", "positive", "neutral", "positive"]
        ),
    ):
        out = run(
            df,
            SentimentClassifyParams(text_columns=["text"], group_by="track"),
        )
    by_name = {g.name: g for g in out.findings.by_group}  # type: ignore[attr-defined]
    assert set(by_name) == {"A", "B"}
    # Track A has rows 0,1 (text non-null) -> 2 classified
    # Track B has rows 2,4,5 (text non-null) -> 3 classified
    assert by_name["A"].n == 2
    assert by_name["B"].n == 3


def test_sentiment_classify_invalid_fallback_raises() -> None:
    df = _df()
    with pytest.raises(ValueError, match="fallback_category"):
        run(
            df,
            SentimentClassifyParams(
                text_columns=["text"], fallback_category="not-a-category"
            ),
        )


def test_sentiment_classify_unknown_columns_raise() -> None:
    df = _df()
    with pytest.raises(ValueError, match="missing"):
        run(df, SentimentClassifyParams(text_columns=["nope"]))


def test_sentiment_classify_batches_split_correctly() -> None:
    """A 5-row dataset with batch_size=2 should produce 3 LLM calls."""
    df = _df()
    with patch(
        "digest.primitives.sentiment_classify.complete_structured"
    ) as mock_call:
        mock_call.return_value = _stub(["positive", "neutral"])
        run(df, SentimentClassifyParams(text_columns=["text"], batch_size=2))
    # 5 non-empty rows / batch_size 2 -> ceil(5/2) = 3 calls.
    assert mock_call.call_count == 3
