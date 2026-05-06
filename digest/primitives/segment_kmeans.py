"""`segment_kmeans` primitive — KMeans clustering with optional standardization.

The cleaned dataframe is augmented with a `cluster_id` column for downstream
tasks (e.g. `profile_groups`). Cluster centers are reported in the original
feature space, even when `scale=True`, for interpretability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from digest.findings import Findings
from digest.primitives.base import Primitive, PrimitiveOutput, register
from digest.render.charts import render_chart


class SegmentKMeansParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    features: list[str] = Field(min_length=1)
    k: int = Field(default=4, ge=2)
    scale: bool = True
    random_state: int = 42


class SegmentKMeansFindings(Findings):
    k: int
    features: list[str]
    cluster_sizes: list[int]
    cluster_centers: list[list[float]]
    inertia: float
    silhouette: float | None


def _validate_features(df: pd.DataFrame, features: list[str]) -> None:
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"segment_kmeans: features missing from dataframe: {missing}")
    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"segment_kmeans: features must be numeric: {non_numeric}")


def _render_pca_scatter(
    coords: np.ndarray,
    labels: np.ndarray,
    k: int,
) -> bytes:
    def draw(fig: Figure) -> None:
        ax = fig.add_subplot()
        for cid in range(k):
            mask = labels == cid
            ax.scatter(coords[mask, 0], coords[mask, 1], s=15, label=f"c{cid}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(loc="best", fontsize="small")
        fig.tight_layout()

    return render_chart(draw)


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
    )
    chart = _render_pca_scatter(coords, labels, params.k)
    return PrimitiveOutput(findings=findings, chart_png=chart, dataframe=out_df)


primitive = Primitive(
    name="segment_kmeans",
    params_model=SegmentKMeansParams,
    findings_model=SegmentKMeansFindings,
    run=run,
)
register(primitive)
