"""KMeans clustering for dance segments.

Assembles a feature matrix from DatasetRecord motion and/or audio features,
runs sklearn KMeans, and returns per-segment cluster assignments and distances
to cluster centroids.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from dance_dataset_builder.domain.models import DatasetRecord


# ---------------------------------------------------------------------------
# Feature matrix builder
# ---------------------------------------------------------------------------


def build_feature_matrix_from_records(
    records: list[DatasetRecord],
    feature_source: str = "motion",
) -> tuple[np.ndarray, list[str], list[str]]:
    """Assemble a 2-D feature matrix from DatasetRecord objects.

    Parameters
    ----------
    records:
        DatasetRecord list.  Records without the requested features are
        included as zero rows so that the returned indices stay aligned.
    feature_source:
        Which features to use: ``"motion"``, ``"audio"``, or ``"combined"``.

    Returns
    -------
    matrix:
        float32 array of shape ``[n_records, n_features]``.
    feature_keys:
        Ordered list of feature column names.
    segment_ids:
        Ordered list of segment IDs, aligned with the matrix rows.

    Raises
    ------
    ValueError
        If ``feature_source`` is not one of the accepted values.
    """
    if feature_source not in ("motion", "audio", "combined"):
        raise ValueError(
            f"feature_source must be 'motion', 'audio', or 'combined', got {feature_source!r}"
        )

    segment_ids = [r.segment_id for r in records]

    # Collect all non-None feature dicts to derive column order
    motion_keys: list[str] = []
    audio_keys: list[str] = []

    if feature_source in ("motion", "combined"):
        for r in records:
            if r.motion_features:
                motion_keys = sorted(r.motion_features.keys())
                break

    if feature_source in ("audio", "combined"):
        for r in records:
            if r.audio_features:
                audio_keys = sorted(r.audio_features.keys())
                break

    feature_keys: list[str]
    if feature_source == "motion":
        feature_keys = motion_keys
    elif feature_source == "audio":
        feature_keys = audio_keys
    else:  # combined
        feature_keys = motion_keys + [f"audio_{k}" for k in audio_keys]

    if not feature_keys:
        return np.empty((len(records), 0), dtype=np.float32), [], segment_ids

    rows: list[list[float]] = []
    for r in records:
        row: list[float] = []

        if feature_source in ("motion", "combined"):
            mf = r.motion_features or {}
            row.extend(float(mf.get(k, 0.0)) for k in motion_keys)

        if feature_source in ("audio", "combined"):
            af = r.audio_features or {}
            row.extend(float(af.get(k, 0.0)) for k in audio_keys)

        rows.append(row)

    matrix = np.array(rows, dtype=np.float32)

    # Replace NaN/Inf with 0.0
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)

    return matrix, feature_keys, segment_ids


# ---------------------------------------------------------------------------
# KMeans runner
# ---------------------------------------------------------------------------


def run_kmeans(
    matrix: np.ndarray,
    n_clusters: int,
    random_seed: int = 42,
    max_iter: int = 300,
    n_init: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit KMeans on a feature matrix.

    Parameters
    ----------
    matrix:
        float32 array of shape ``[n_samples, n_features]``.
    n_clusters:
        Number of clusters.
    random_seed:
        Random state for reproducibility.
    max_iter:
        Maximum number of KMeans iterations.
    n_init:
        Number of KMeans restarts.

    Returns
    -------
    labels:
        int array of shape ``[n_samples]`` — cluster assignment per row.
    centroids:
        float32 array of shape ``[n_clusters, n_features]`` — cluster centres.

    Raises
    ------
    ValueError
        If the matrix is empty or has fewer rows than n_clusters.
    """
    n_samples, n_features = matrix.shape
    if n_samples == 0 or n_features == 0:
        raise ValueError(f"Feature matrix is empty: shape={matrix.shape}")

    effective_k = min(n_clusters, n_samples)

    km = KMeans(
        n_clusters=effective_k,
        random_state=random_seed,
        max_iter=max_iter,
        n_init=n_init,
    )
    km.fit(matrix)

    labels: np.ndarray = km.labels_.astype(np.int32)
    centroids: np.ndarray = km.cluster_centers_.astype(np.float32)
    return labels, centroids


# ---------------------------------------------------------------------------
# Distance computation
# ---------------------------------------------------------------------------


def compute_distances_to_centroids(
    matrix: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    """Compute per-sample Euclidean distance to assigned cluster centroid.

    Parameters
    ----------
    matrix:
        ``[n_samples, n_features]`` feature matrix.
    labels:
        ``[n_samples]`` cluster assignments.
    centroids:
        ``[n_clusters, n_features]`` cluster centres.

    Returns
    -------
    distances:
        float32 array of shape ``[n_samples]``.
    """
    diffs = matrix - centroids[labels]  # [n_samples, n_features]
    distances = np.sqrt((diffs ** 2).sum(axis=1)).astype(np.float32)
    return distances
