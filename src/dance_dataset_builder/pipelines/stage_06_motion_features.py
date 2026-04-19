"""Stage 06 — Motion feature engineering.

For each segment that survived quality filtering (stage 05), this stage:

1. Loads the per-segment normalised pose array.
2. Computes kinematic primitives and aggregate motion descriptors.
3. Writes per-segment feature vectors to ``features/motion/{segment_id}.npy``.
4. Fits a z-score scaler over all segments and saves scaler artefacts.
5. Writes ``artifacts/motion_features.jsonl`` and the checkpoint sentinel.

Outputs:
  - ``features/motion/{segment_id}.npy``   flat float32 feature vector
  - ``artifacts/motion_features.jsonl``    one JSON line per segment
  - ``artifacts/motion_scaler.json``       fitted scaler parameters
  - ``artifacts/.checkpoints/06_motion_features.done``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import orjson
from loguru import logger

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import Segment
from dance_dataset_builder.features.motion import (
    MotionFeatureScaler,
    build_feature_matrix,
    compute_motion_features,
)

_CHECKPOINT_NAME = "06_motion_features.done"
_INDEX_NAME = "motion_features.jsonl"
_SCALER_NAME = "motion_scaler.json"


def _checkpoint_path(output_root: Path) -> Path:
    return output_root / "artifacts" / ".checkpoints" / _CHECKPOINT_NAME


def _index_path(output_root: Path) -> Path:
    return output_root / "artifacts" / _INDEX_NAME


def _scaler_path(output_root: Path) -> Path:
    return output_root / "artifacts" / _SCALER_NAME


def _feature_path(output_root: Path, segment_id: str) -> Path:
    return output_root / "features" / "motion" / f"{segment_id}.npy"


def run_stage_06(
    config: PipelineConfig,
    segments: list[Segment],
    output_root: Path,
    *,
    force: bool = False,
) -> list[Segment]:
    """Run stage 06: motion feature engineering.

    Parameters
    ----------
    config:
        Pipeline configuration.
    segments:
        Segment list from stage 05 (with pose_norm_path populated).
    output_root:
        Root directory for all pipeline outputs.
    force:
        If True, rerun even if the checkpoint sentinel exists.

    Returns
    -------
    list[Segment]
        Segments with ``motion_features`` field populated.
    """
    sentinel = _checkpoint_path(output_root)
    index_file = _index_path(output_root)

    if sentinel.exists() and not force:
        logger.info("Stage 06 already complete (sentinel exists). Loading motion features.")
        return _load_features_into_segments(segments, index_file)

    logger.info("Stage 06 starting — computing motion features for {} segment(s)", len(segments))

    feature_dir = output_root / "features" / "motion"
    feature_dir.mkdir(parents=True, exist_ok=True)

    updated_segments: list[Segment] = []
    raw_features: list[dict[str, float]] = []
    skipped = 0

    for seg in segments:
        try:
            pose_norm = np.load(seg.pose_norm_path)
        except Exception as exc:
            logger.warning(
                "[{}] Could not load pose_norm for segment {}: {}", seg.video_id, seg.id, exc
            )
            skipped += 1
            updated_segments.append(seg)
            continue

        pose_raw: np.ndarray | None = None
        if seg.pose_raw_path:
            try:
                pose_raw = np.load(seg.pose_raw_path)
            except Exception as exc:
                logger.warning(
                    "[{}] Could not load pose_raw for segment {} (travel features skipped): {}",
                    seg.video_id,
                    seg.id,
                    exc,
                )

        try:
            features = compute_motion_features(pose_norm, pose_raw=pose_raw)
        except Exception as exc:
            logger.warning(
                "[{}] Feature computation failed for segment {}: {}", seg.video_id, seg.id, exc
            )
            skipped += 1
            updated_segments.append(seg)
            continue

        raw_features.append(features)
        updated_seg = seg.model_copy(update={"motion_features": features})
        updated_segments.append(updated_seg)

    # Build feature matrix and fit scaler if we have features
    segments_with_features = [s for s in updated_segments if s.motion_features is not None]
    if segments_with_features and config.features.motion.normalize:
        feature_dicts = [dict(s.motion_features or {}) for s in segments_with_features]
        matrix, keys = build_feature_matrix(feature_dicts)
        scaler = MotionFeatureScaler()
        norm_matrix = scaler.fit_transform(matrix)

        # Save per-segment normalised feature vectors
        for i, seg in enumerate(segments_with_features):
            feat_path = _feature_path(output_root, seg.id)
            np.save(feat_path, norm_matrix[i])

        # Save scaler
        scaler_data: dict[str, Any] = scaler.to_dict()
        scaler_data["feature_keys"] = keys
        scaler_path = _scaler_path(output_root)
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        scaler_path.write_text(json.dumps(scaler_data))
        logger.info("Stage 06 scaler saved to {}", scaler_path)
    elif segments_with_features:
        # No normalization — save raw feature vectors
        feature_dicts = [dict(s.motion_features or {}) for s in segments_with_features]
        matrix, keys = build_feature_matrix(feature_dicts)
        for i, seg in enumerate(segments_with_features):
            feat_path = _feature_path(output_root, seg.id)
            np.save(feat_path, matrix[i])

    logger.info(
        "Stage 06 complete — {} segment(s) with features, {} skipped",
        len(segments_with_features),
        skipped,
    )

    # Write artifacts/motion_features.jsonl
    index_file.parent.mkdir(parents=True, exist_ok=True)
    with index_file.open("wb") as fh:
        for seg in updated_segments:
            if seg.motion_features is not None:
                record = {
                    "segment_id": seg.id,
                    "video_id": seg.video_id,
                    "motion_features": seg.motion_features,
                }
                fh.write(orjson.dumps(record))
                fh.write(b"\n")

    # Write checkpoint sentinel
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()

    return updated_segments


def _load_features_into_segments(
    segments: list[Segment],
    index_file: Path,
) -> list[Segment]:
    """Reload motion_features from the artifact index into segments."""
    if not index_file.exists():
        return segments

    features_by_id: dict[str, dict[str, float]] = {}
    with index_file.open("rb") as fh:
        for line in fh:
            line = line.strip()
            if line:
                record = orjson.loads(line)
                features_by_id[record["segment_id"]] = record["motion_features"]

    updated: list[Segment] = []
    for seg in segments:
        if seg.id in features_by_id:
            updated.append(seg.model_copy(update={"motion_features": features_by_id[seg.id]}))
        else:
            updated.append(seg)
    return updated
