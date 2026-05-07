"""`segment_kmeans` primitive — KMeans clustering with optional standardization.

The cleaned dataframe is augmented with a `cluster_id` column for downstream
tasks (e.g. `profile_groups`). Cluster centers are reported in the original
feature space, even when `scale=True`, for interpretability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register


class SegmentKMeansParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    features: list[str] = Field(min_length=1)
    k: int = Field(default=4, ge=2)
    scale: bool = True
    random_state: int = 42


class ClusterPoint(BaseModel):
    """A subsampled (PC1, PC2) projection coloured by cluster id."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pc1: float
    pc2: float
    cluster: int


class SegmentKMeansFindings(Findings):
    k: int
    features: list[str]
    cluster_sizes: list[int]
    cluster_centers: list[list[float]]
    inertia: float
    silhouette: float | None
    points: list[ClusterPoint]


_POINTS_CAP = 300


def _validate_features(df: pd.DataFrame, features: list[str]) -> None:
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"segment_kmeans: features missing from dataframe: {missing}")
    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"segment_kmeans: features must be numeric: {non_numeric}")


def _subsample_clusters(
    coords: np.ndarray, labels: np.ndarray, k: int, cap: int = _POINTS_CAP
) -> list[ClusterPoint]:
    """Stride-sample each cluster proportionally to its size."""
    if coords.size == 0:
        return []
    chosen: list[int] = []
    n_total = labels.size
    for cid in range(k):
        idx = np.where(labels == cid)[0]
        if idx.size == 0:
            continue
        per_cluster_cap = max(1, int(cap * idx.size / n_total))
        step = max(1, idx.size // per_cluster_cap)
        chosen.extend(int(i) for i in idx[::step][:per_cluster_cap])
    chosen.sort()
    return [
        ClusterPoint(
            pc1=float(coords[i, 0]),
            pc2=float(coords[i, 1]),
            cluster=int(labels[i]),
        )
        for i in chosen
    ]


def run(
    df: pd.DataFrame,
    params: SegmentKMeansParams,
    *,
    seed: int | None = None,
) -> PrimitiveOutput:
    _validate_features(df, params.features)

    sub = df[list(params.features)].dropna()
    if len(sub) < params.k:
        raise ValueError(
            f"segment_kmeans: need at least k={params.k} non-null rows, got {len(sub)}"
        )

    raw = sub.to_numpy(dtype=float)
    rs = seed if seed is not None else params.random_state

    if params.scale:
        scaler = StandardScaler()
        x = scaler.fit_transform(raw)
    else:
        scaler = None
        x = raw

    km = KMeans(n_clusters=params.k, random_state=rs, n_init=10)
    labels = km.fit_predict(x)

    centers_in_x = km.cluster_centers_
    centers = scaler.inverse_transform(centers_in_x) if scaler is not None else centers_in_x

    sil: float | None = (
        float(silhouette_score(x, labels)) if len(set(labels)) > 1 else None
    )

    sizes = [int((labels == cid).sum()) for cid in range(params.k)]

    pca = PCA(n_components=2, random_state=rs)
    coords = pca.fit_transform(x) if x.shape[1] > 2 else x[:, :2]

    out_df = df.loc[sub.index].copy()
    out_df["cluster_id"] = labels.astype("int64")

    findings = SegmentKMeansFindings(
        primitive="segment_kmeans",
        k=params.k,
        features=list(params.features),
        cluster_sizes=sizes,
        cluster_centers=[[float(v) for v in row] for row in centers],
        inertia=float(km.inertia_),
        silhouette=sil,
        points=_subsample_clusters(coords, labels, params.k),
    )
    return PrimitiveOutput(findings=findings, dataframe=out_df)


primitive = Primitive(
    name="segment_kmeans",
    params_model=SegmentKMeansParams,
    findings_model=SegmentKMeansFindings,
    run=run,
)
register(primitive)
