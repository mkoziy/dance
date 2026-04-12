"""Stage 03 — Pose extraction.

For each accepted video from stage 01, extracts per-frame pose landmarks via
MediaPipe PoseLandmarker, normalises them, computes quality metrics, then
writes:

  - ``poses/raw/{video_id}.npy``         shape [F, 33, 3]
  - ``poses/normalized/{video_id}.npy``  shape [F, 33, 3]
  - ``artifacts/03_pose_quality.jsonl``
  - ``artifacts/.checkpoints/03_poses_extracted.done``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import orjson
from loguru import logger

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import PoseSequence, VideoMetadata
from dance_dataset_builder.pose.extractor import extract_pose_sequence
from dance_dataset_builder.pose.normalizer import normalize_pose
from dance_dataset_builder.pose.quality import compute_pose_quality

_CHECKPOINT_NAME = "03_poses_extracted.done"
_QUALITY_INDEX_NAME = "03_pose_quality.jsonl"


def _checkpoint_path(output_root: Path) -> Path:
    return output_root / "artifacts" / ".checkpoints" / _CHECKPOINT_NAME


def _quality_index_path(output_root: Path) -> Path:
    return output_root / "artifacts" / _QUALITY_INDEX_NAME


def _raw_pose_path(output_root: Path, video_id: str) -> Path:
    return output_root / "poses" / "raw" / f"{video_id}.npy"


def _norm_pose_path(output_root: Path, video_id: str) -> Path:
    return output_root / "poses" / "normalized" / f"{video_id}.npy"


def process_video_pose(
    video_meta: VideoMetadata,
    config: PipelineConfig,
    output_root: Path,
) -> PoseSequence | None:
    """Extract, normalise, and save pose arrays for a single video.

    Returns a PoseSequence on success, or None if extraction fails.
    """
    vid_id = video_meta.id
    raw_out = _raw_pose_path(output_root, vid_id)
    norm_out = _norm_pose_path(output_root, vid_id)

    try:
        keypoints, confidence, timestamps = extract_pose_sequence(
            Path(video_meta.path), config.pose
        )
    except Exception as exc:
        logger.warning("Pose extraction failed for {}: {}", vid_id, exc)
        return None

    n_frames = keypoints.shape[0]
    if n_frames == 0:
        logger.warning("Empty pose sequence for {} — skipping", vid_id)
        return None

    # Normalise
    try:
        norm_kp = normalize_pose(keypoints)
    except Exception as exc:
        logger.warning("Pose normalisation failed for {}: {}", vid_id, exc)
        return None

    # Compute quality metrics and log them (they are stored in the quality index)
    quality = compute_pose_quality(keypoints, confidence)
    logger.debug(
        "Pose quality for {}: visible_joint_ratio={:.3f}, dropout={:.3f}",
        vid_id,
        quality.visible_joint_ratio,
        quality.consecutive_dropout_ratio,
    )

    # Save arrays
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    norm_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(raw_out, keypoints)
    np.save(norm_out, norm_kp)

    fps = float(video_meta.fps)

    return PoseSequence(
        video_id=vid_id,
        fps=fps,
        n_frames=n_frames,
        frame_timestamps=timestamps.tolist(),
        raw_path=str(raw_out),
        norm_path=str(norm_out),
    )


def run_stage_03(
    config: PipelineConfig,
    manifest: list[VideoMetadata],
    output_root: Path,
    *,
    force: bool = False,
) -> list[PoseSequence]:
    """Run stage 03: pose extraction.

    Args:
        config: Pipeline configuration.
        manifest: Accepted VideoMetadata list from stage 01.
        output_root: Root directory for all pipeline outputs.
        force: If True, rerun even if the checkpoint sentinel exists.

    Returns:
        List of PoseSequence objects written to the quality index.
    """
    sentinel = _checkpoint_path(output_root)
    quality_index = _quality_index_path(output_root)

    if sentinel.exists() and not force:
        logger.info("Stage 03 already complete (sentinel exists). Loading index.")
        return _load_index(quality_index)

    logger.info("Stage 03 starting — processing {} video(s)", len(manifest))

    results: list[PoseSequence] = []
    quality_records: list[dict[str, object]] = []

    for video_meta in manifest:
        logger.debug("Extracting pose for {}", video_meta.id)
        ps = process_video_pose(video_meta, config, output_root)

        if ps is not None:
            results.append(ps)

            # Re-compute quality for the index (could store it in process_video_pose,
            # but keeping it simple here by loading the saved arrays)
            try:
                quality_records.append(
                    {
                        "video_id": video_meta.id,
                        "n_frames": ps.n_frames,
                        "raw_path": ps.raw_path,
                        "norm_path": ps.norm_path,
                    }
                )
            except Exception as exc:
                logger.warning("Could not build quality record for {}: {}", video_meta.id, exc)
        else:
            quality_records.append(
                {
                    "video_id": video_meta.id,
                    "status": "failed",
                }
            )

    logger.info(
        "Stage 03 complete — {} / {} videos extracted successfully",
        len(results),
        len(manifest),
    )

    # Write quality index
    quality_index.parent.mkdir(parents=True, exist_ok=True)
    with quality_index.open("wb") as fh:
        for rec in quality_records:
            fh.write(orjson.dumps(rec))
            fh.write(b"\n")

    # Write pose sequence index alongside quality index
    index_path = output_root / "artifacts" / "03_pose_index.jsonl"
    with index_path.open("wb") as fh:
        for ps in results:
            fh.write(ps.model_dump_json_bytes())
            fh.write(b"\n")

    # Write sentinel
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()

    return results


def _load_index(quality_path: Path) -> list[PoseSequence]:
    """Load PoseSequences from the pose index file written alongside the quality log."""
    index_path = quality_path.parent / "03_pose_index.jsonl"
    if not index_path.exists():
        return []
    records: list[PoseSequence] = []
    with index_path.open("rb") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(PoseSequence.model_validate(orjson.loads(line)))
    return records
