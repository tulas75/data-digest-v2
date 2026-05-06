"""Tests for the `segment_kmeans` primitive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from digest.primitives.segment_kmeans import SegmentKMeansParams, run


def _three_blob_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 60
    a = np.column_stack([rng.normal(0, 0.3, n), rng.normal(0, 0.3, n)])
    b = np.column_stack([rng.normal(5, 0.3, n), rng.normal(5, 0.3, n)])
    c = np.column_stack([rng.normal(0, 0.3, n), rng.normal(5, 0.3, n)])
    pts = np.vstack([a, b, c])
    return pd.DataFrame({"x": pts[:, 0], "y": pts[:, 1]})


def test_segment_kmeans_assigns_cluster_id_column() -> None:
    df = _three_blob_df()
    out = run(df, SegmentKMeansParams(features=["x", "y"], k=3))
    assert out.dataframe is not None
    assert "cluster_id" in out.dataframe.columns
    assert set(out.dataframe["cluster_id"].unique()) == {0, 1, 2}


def test_segment_kmeans_cluster_sizes_match_assignment() -> None:
    df = _three_blob_df()
    out = run(df, SegmentKMeansParams(features=["x", "y"], k=3))
    sizes_from_findings = out.findings.cluster_sizes  # type: ignore[attr-defined]
    sizes_from_df = (
        out.dataframe["cluster_id"].value_counts().sort_index().tolist()  # type: ignore[union-attr]
    )
    assert sizes_from_findings == sizes_from_df


def test_segment_kmeans_findings_have_k_centers() -> None:
    df = _three_blob_df()
    out = run(df, SegmentKMeansParams(features=["x", "y"], k=3))
    centers = out.findings.cluster_centers  # type: ignore[attr-defined]
    assert len(centers) == 3
    assert all(len(c) == 2 for c in centers)


def test_segment_kmeans_emits_chart() -> None:
    df = _three_blob_df()
    out = run(df, SegmentKMeansParams(features=["x", "y"], k=3))
    assert out.chart_png is not None
    assert out.chart_png.startswith(b"\x89PNG")


def test_segment_kmeans_is_deterministic() -> None:
    df = _three_blob_df()
    params = SegmentKMeansParams(features=["x", "y"], k=3, random_state=42)
    a = run(df, params)
    b = run(df, params)
    assert hash(a.findings.model_dump_json()) == hash(b.findings.model_dump_json())
    assert a.chart_png == b.chart_png


def test_segment_kmeans_unknown_feature_raises() -> None:
    with pytest.raises(ValueError, match="missing"):
        run(_three_blob_df(), SegmentKMeansParams(features=["x", "z"], k=2))


def test_segment_kmeans_non_numeric_feature_raises() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "label": ["a", "b", "c"]})
    with pytest.raises(ValueError, match="numeric"):
        run(df, SegmentKMeansParams(features=["x", "label"], k=2))


def test_segment_kmeans_k_must_be_at_least_2() -> None:
    with pytest.raises(ValueError):
        SegmentKMeansParams(features=["x", "y"], k=1)


def test_segment_kmeans_silhouette_present_for_valid_clustering() -> None:
    df = _three_blob_df()
    out = run(df, SegmentKMeansParams(features=["x", "y"], k=3))
    assert out.findings.silhouette is not None  # type: ignore[attr-defined]
    assert -1.0 <= out.findings.silhouette <= 1.0  # type: ignore[attr-defined,operator]
