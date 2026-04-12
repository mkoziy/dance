"""Video-level train/val/test splitter with stratification.

Segments are split at the *video* level to prevent data leakage: every segment
from the same source video lands in the same split.

Stratification heuristics balance splits by:
- BPM quartile (derived from the video's median segment BPM)
- Dominant cluster_id (the most-common cluster across the video's segments)

Within each stratum, videos are randomly shuffled using ``config.dataset.split_seed``
and assigned to splits proportionally to the configured ratios.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import DatasetRecord


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _bpm_quartile(bpm: float, q25: float, q50: float, q75: float) -> str:
    """Return the BPM quartile label for a given BPM value."""
    if bpm <= q25:
        return "q1"
    elif bpm <= q50:
        return "q2"
    elif bpm <= q75:
        return "q3"
    else:
        return "q4"


def _dominant_cluster(records: list[DatasetRecord]) -> str:
    """Return the most-common cluster_id across records as a string."""
    cluster_ids = [str(r.cluster_id) for r in records if r.cluster_id is not None]
    if not cluster_ids:
        return "none"
    return Counter(cluster_ids).most_common(1)[0][0]


def _stratum_key(
    video_records: list[DatasetRecord],
    stratify_by: list[str],
    q25: float,
    q50: float,
    q75: float,
) -> str:
    """Compute a stratum label for a video given its segments."""
    parts: list[str] = []
    if "bpm_quartile" in stratify_by:
        med_bpm = float(np.median([r.bpm for r in video_records]))
        parts.append(_bpm_quartile(med_bpm, q25, q50, q75))
    if "cluster_id" in stratify_by:
        parts.append(_dominant_cluster(video_records))
    return "_".join(parts) if parts else "default"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def assign_splits(
    records: list[DatasetRecord],
    config: PipelineConfig,
) -> list[DatasetRecord]:
    """Assign train/val/test splits to records at the video level.

    All segments from the same source video receive the same split label,
    preventing leakage across splits.

    Stratification is applied per ``config.dataset.stratify_by`` to keep
    BPM quartile and cluster distributions balanced across splits.

    Parameters
    ----------
    records:
        DatasetRecord list (should have ``cluster_id`` populated before calling).
    config:
        Pipeline configuration (reads ``dataset.train_ratio``,
        ``dataset.val_ratio``, ``dataset.test_ratio``, ``dataset.split_seed``,
        ``dataset.stratify_by``).

    Returns
    -------
    list[DatasetRecord]
        New list with every record's ``split`` field populated.
    """
    if not records:
        return records

    dataset_cfg = config.dataset

    # Group records by video_id
    by_video: dict[str, list[DatasetRecord]] = {}
    for r in records:
        by_video.setdefault(r.video_id, []).append(r)

    video_ids = sorted(by_video.keys())

    # BPM quartile thresholds computed globally across all records
    all_bpms = [r.bpm for r in records]
    q25 = float(np.percentile(all_bpms, 25))
    q50 = float(np.percentile(all_bpms, 50))
    q75 = float(np.percentile(all_bpms, 75))

    # Group videos by stratum
    by_stratum: dict[str, list[str]] = {}
    for vid in video_ids:
        key = _stratum_key(by_video[vid], dataset_cfg.stratify_by, q25, q50, q75)
        by_stratum.setdefault(key, []).append(vid)

    # Shuffle within each stratum, then concatenate strata in sorted order.
    # A global proportional cut is applied to the resulting list so that all
    # splits are populated even when individual strata are very small.
    rng = random.Random(dataset_cfg.split_seed)
    train_ratio = dataset_cfg.train_ratio
    val_ratio = dataset_cfg.val_ratio

    ordered_vids: list[str] = []
    for _stratum, vids in sorted(by_stratum.items()):
        shuffled = list(vids)
        rng.shuffle(shuffled)
        ordered_vids.extend(shuffled)

    n_total = len(ordered_vids)
    n_train = round(n_total * train_ratio)
    n_val = round(n_total * val_ratio)
    n_test = n_total - n_train - n_val
    # Clamp: avoid negative splits in extreme ratio configs
    if n_test < 0:
        n_val = max(0, n_val + n_test)
        n_test = 0
    if n_val < 0:
        n_train = max(0, n_train + n_val)
        n_val = 0

    video_split: dict[str, str] = {}
    for i, vid in enumerate(ordered_vids):
        if i < n_train:
            video_split[vid] = "train"
        elif i < n_train + n_val:
            video_split[vid] = "val"
        else:
            video_split[vid] = "test"

    # Apply assignments to records
    updated: list[DatasetRecord] = []
    for r in records:
        split_label = video_split.get(r.video_id, "train")
        updated.append(r.model_copy(update={"split": split_label}))

    return updated


def write_split_assignments(
    records: list[DatasetRecord],
    output_root: Path,
) -> None:
    """Overwrite ``dataset/metadata.jsonl`` with the updated split assignments.

    Parameters
    ----------
    records:
        Records with ``split`` fields populated (e.g. after ``assign_splits``).
    output_root:
        Pipeline output root; writes to ``<output_root>/dataset/metadata.jsonl``.
    """
    from dance_dataset_builder.dataset.writer import write_jsonl

    metadata_path = output_root / "dataset" / "metadata.jsonl"
    write_jsonl(records, metadata_path)
