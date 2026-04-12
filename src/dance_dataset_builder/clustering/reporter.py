"""Cluster evaluation and reporting utilities.

Generates summary statistics for each cluster: size, centroid values,
intra-cluster variance, and nearest example segment IDs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dance_dataset_builder.domain.models import DatasetRecord


def build_cluster_report(
    records: list[DatasetRecord],
    feature_keys: list[str],
    labels: np.ndarray,
    centroids: np.ndarray,
    distances: np.ndarray,
    n_nearest: int = 3,
) -> dict[str, Any]:
    """Build a structured cluster evaluation report.

    Parameters
    ----------
    records:
        DatasetRecord list aligned with *labels* and *distances*.
    feature_keys:
        Ordered list of feature column names (matches centroid columns).
    labels:
        ``[n_samples]`` cluster assignments (int).
    centroids:
        ``[n_clusters, n_features]`` cluster centres.
    distances:
        ``[n_samples]`` per-sample distances to their centroid.
    n_nearest:
        How many nearest-to-centroid examples to include per cluster.

    Returns
    -------
    dict
        Serialisable report with top-level keys:
        - ``n_clusters``: int
        - ``n_segments``: int
        - ``feature_keys``: list[str]
        - ``clusters``: list of per-cluster dicts
    """
    n_clusters = int(centroids.shape[0])
    n_segments = len(records)

    cluster_summaries: list[dict[str, Any]] = []

    for k in range(n_clusters):
        mask = labels == k
        cluster_indices = np.where(mask)[0]
        count = int(mask.sum())

        if count == 0:
            cluster_summaries.append(
                {
                    "cluster_id": k,
                    "count": 0,
                    "centroid": {},
                    "intra_variance": 0.0,
                    "mean_distance": 0.0,
                    "nearest_segment_ids": [],
                }
            )
            continue

        # Centroid as named dict
        centroid_dict = {
            fk: float(centroids[k, i]) for i, fk in enumerate(feature_keys)
        }

        # Intra-cluster variance (mean squared distance)
        cluster_dists = distances[mask]
        intra_variance = float(np.mean(cluster_dists ** 2))
        mean_dist = float(cluster_dists.mean())

        # Nearest examples
        sorted_idx = cluster_indices[np.argsort(cluster_dists)]
        nearest_ids = [records[i].segment_id for i in sorted_idx[:n_nearest]]

        cluster_summaries.append(
            {
                "cluster_id": k,
                "count": count,
                "centroid": centroid_dict,
                "intra_variance": intra_variance,
                "mean_distance": mean_dist,
                "nearest_segment_ids": nearest_ids,
            }
        )

    return {
        "n_clusters": n_clusters,
        "n_segments": n_segments,
        "feature_keys": feature_keys,
        "clusters": cluster_summaries,
    }
