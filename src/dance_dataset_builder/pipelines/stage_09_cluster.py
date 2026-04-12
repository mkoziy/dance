"""Stage 09 — KMeans clustering.

For each DatasetRecord with motion (and optionally audio) features, this stage:

1. Assembles a feature matrix from per-record feature dicts.
2. Fits KMeans with configurable k, seed, and restarts.
3. Assigns each segment a cluster_id and computes its distance to centroid.
4. Writes cluster assignments and a cluster evaluation report.
5. Returns updated DatasetRecord list with ``cluster_id`` populated.

Outputs:
  - ``clusters/assignments.json``         segment_id → cluster_id mapping
  - ``artifacts/09_cluster_report.json``  cluster evaluation statistics
  - ``artifacts/.checkpoints/09_clustered.done``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import orjson
from loguru import logger

from dance_dataset_builder.clustering.kmeans import (
    build_feature_matrix_from_records,
    compute_distances_to_centroids,
    run_kmeans,
)
from dance_dataset_builder.clustering.reporter import build_cluster_report
from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import DatasetRecord

_CHECKPOINT_NAME = "09_clustered.done"
_REPORT_NAME = "09_cluster_report.json"
_ASSIGNMENTS_NAME = "assignments.json"


def _checkpoint_path(output_root: Path) -> Path:
    return output_root / "artifacts" / ".checkpoints" / _CHECKPOINT_NAME


def _report_path(output_root: Path) -> Path:
    return output_root / "artifacts" / _REPORT_NAME


def _assignments_path(output_root: Path) -> Path:
    return output_root / "clusters" / _ASSIGNMENTS_NAME


def run_stage_09(
    config: PipelineConfig,
    records: list[DatasetRecord],
    output_root: Path,
    *,
    force: bool = False,
) -> list[DatasetRecord]:
    """Run stage 09: KMeans clustering.

    Parameters
    ----------
    config:
        Pipeline configuration.
    records:
        DatasetRecord list from stage 08 (with motion_features populated).
    output_root:
        Root directory for all pipeline outputs.
    force:
        If True, rerun even if the checkpoint sentinel exists.

    Returns
    -------
    list[DatasetRecord]
        Records with ``cluster_id`` field populated.
    """
    sentinel = _checkpoint_path(output_root)
    assignments_file = _assignments_path(output_root)

    if sentinel.exists() and not force:
        logger.info("Stage 09 already complete (sentinel exists). Loading cluster assignments.")
        return _load_assignments_into_records(records, assignments_file)

    logger.info(
        "Stage 09 starting — clustering {} record(s) with k={}",
        len(records),
        config.clustering.n_clusters,
    )

    if not records:
        logger.warning("Stage 09: no records to cluster.")
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.touch()
        return records

    # Build feature matrix
    feature_source = config.clustering.feature_source
    matrix, feature_keys, segment_ids = build_feature_matrix_from_records(
        records, feature_source=feature_source
    )

    if matrix.shape[1] == 0:
        logger.warning(
            "Stage 09: feature matrix has 0 columns (source={}) — skipping clustering.",
            feature_source,
        )
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.touch()
        return records

    logger.info(
        "Stage 09 feature matrix shape: {} (source={})",
        matrix.shape,
        feature_source,
    )

    # Run KMeans
    labels, centroids = run_kmeans(
        matrix,
        n_clusters=config.clustering.n_clusters,
        random_seed=config.clustering.random_seed,
        max_iter=config.clustering.max_iter,
        n_init=config.clustering.n_init,
    )

    distances = compute_distances_to_centroids(matrix, labels, centroids)

    n_clusters_actual = int(centroids.shape[0])
    logger.info(
        "Stage 09 KMeans complete — {} actual clusters, labels in [0, {}]",
        n_clusters_actual,
        n_clusters_actual - 1,
    )

    # Build assignment lookup
    assignments: dict[str, int] = {
        seg_id: int(labels[i]) for i, seg_id in enumerate(segment_ids)
    }

    # Update records with cluster_id
    updated_records: list[DatasetRecord] = []
    for record in records:
        cid = assignments.get(record.segment_id)
        if cid is not None:
            updated_records.append(record.model_copy(update={"cluster_id": cid}))
        else:
            updated_records.append(record)

    # Build cluster report
    report: dict[str, Any] = build_cluster_report(
        updated_records,
        feature_keys=feature_keys,
        labels=labels,
        centroids=centroids,
        distances=distances,
    )

    # Write clusters/assignments.json
    assignments_file.parent.mkdir(parents=True, exist_ok=True)
    assignments_file.write_bytes(orjson.dumps(assignments))
    logger.info("Stage 09 assignments written to {}", assignments_file)

    # Write artifacts/09_cluster_report.json
    report_file = _report_path(output_root)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2))
    logger.info("Stage 09 cluster report written to {}", report_file)

    # Write checkpoint
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()

    return updated_records


def _load_assignments_into_records(
    records: list[DatasetRecord],
    assignments_file: Path,
) -> list[DatasetRecord]:
    """Reload cluster_id from the assignments file into records."""
    if not assignments_file.exists():
        return records

    assignments: dict[str, int] = orjson.loads(assignments_file.read_bytes())

    updated: list[DatasetRecord] = []
    for record in records:
        cid = assignments.get(record.segment_id)
        if cid is not None:
            updated.append(record.model_copy(update={"cluster_id": cid}))
        else:
            updated.append(record)
    return updated
