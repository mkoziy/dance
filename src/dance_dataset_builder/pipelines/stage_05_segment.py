"""Stage 05 — Segmentation.

For each video present in both the audio index (stage 02) and the pose index
(stage 03), this stage:

1. Builds an AlignmentGrid (stage 04 alignment check runs here).
2. Validates pose–audio duration consistency; skips the video on failure.
3. Slices the video into phrase-aligned Segment windows.
4. Applies quality filtering (joint visibility, energy, motion, minimum duration).
5. Writes per-video segment JSON files and the global segment index.

Outputs:
  - ``segments/{video_id}.json``          list of kept Segment records
  - ``artifacts/05_segment_index.jsonl``  one Segment per line (all videos)
  - ``artifacts/.checkpoints/05_segmented.done``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import orjson
from loguru import logger

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import AudioFeatures, PoseSequence, Segment
from dance_dataset_builder.segmentation.filter import filter_segment
from dance_dataset_builder.segmentation.segmenter import (
    build_alignment_grid_for_video,
    segment_video_by_phrases,
)
from dance_dataset_builder.utils.alignment import check_alignment

_CHECKPOINT_NAME = "05_segmented.done"
_INDEX_NAME = "05_segment_index.jsonl"


def _checkpoint_path(output_root: Path) -> Path:
    return output_root / "artifacts" / ".checkpoints" / _CHECKPOINT_NAME


def _index_path(output_root: Path) -> Path:
    return output_root / "artifacts" / _INDEX_NAME


def _segments_path(output_root: Path, video_id: str) -> Path:
    return output_root / "segments" / f"{video_id}.json"


def process_video_segments(
    af: AudioFeatures,
    ps: PoseSequence,
    config: PipelineConfig,
    output_root: Path,
) -> list[Segment]:
    """Segment a single video and return kept segments.

    Returns an empty list if alignment fails or the pose/mel arrays cannot be loaded.
    """
    video_id = af.video_id

    # Build alignment grid
    grid = build_alignment_grid_for_video(
        af, ps, hop_length=config.beat_tracking.hop_length
    )

    # Alignment check (incorporates stage 04 logic)
    pose_duration = float(ps.frame_timestamps[-1]) if ps.frame_timestamps else 0.0
    errors = check_alignment(
        grid,
        audio_duration=af.duration,
        pose_duration=pose_duration,
        tolerance=config.segmentation.alignment_tolerance,
    )
    if errors:
        for err in errors:
            logger.warning("[{}] Alignment error: {}", video_id, err)
        logger.warning("[{}] Skipping — alignment failed", video_id)
        return []

    # Load full-video pose array for filtering
    try:
        pose_raw = np.load(ps.raw_path)
    except Exception as exc:
        logger.warning("[{}] Could not load pose array: {}", video_id, exc)
        return []

    try:
        mel_array = np.load(af.mel_path)
    except Exception as exc:
        logger.warning("[{}] Could not load mel array: {}", video_id, exc)
        return []

    seg_cfg = config.segmentation

    # Generate raw phrase-aligned segments.
    raw_segments = segment_video_by_phrases(
        grid=grid,
        audio_features=af,
        video_id=video_id,
        stride_phrases=seg_cfg.stride_phrases,
    )

    # Quality filter
    kept: list[Segment] = []
    for seg in raw_segments:
        if filter_segment(
            seg,
            grid,
            pose_raw,
            seg_cfg,
            mel_array=mel_array,
            sr=af.sample_rate,
            hop_length=config.beat_tracking.hop_length,
        ):
            kept.append(seg)
        else:
            logger.debug("[{}] Dropped segment {} (quality filter)", video_id, seg.id)

    logger.debug(
        "[{}] {} / {} segments kept after filtering",
        video_id,
        len(kept),
        len(raw_segments),
    )
    return kept


def run_stage_05(
    config: PipelineConfig,
    audio_index: list[AudioFeatures],
    pose_index: list[PoseSequence],
    output_root: Path,
    *,
    force: bool = False,
) -> list[Segment]:
    """Run stage 05: segmentation.

    Parameters
    ----------
    config:
        Pipeline configuration.
    audio_index:
        AudioFeatures list from stage 02.
    pose_index:
        PoseSequence list from stage 03.
    output_root:
        Root directory for all pipeline outputs.
    force:
        If True, rerun even if the checkpoint sentinel exists.

    Returns
    -------
    list[Segment]
        All segments that passed quality filtering across all videos.
    """
    sentinel = _checkpoint_path(output_root)
    index_file = _index_path(output_root)

    if sentinel.exists() and not force:
        logger.info("Stage 05 already complete (sentinel exists). Loading index.")
        return _load_index(index_file)

    audio_by_vid = {af.video_id: af for af in audio_index}
    pose_by_vid = {ps.video_id: ps for ps in pose_index}
    common_ids = sorted(set(audio_by_vid) & set(pose_by_vid))

    logger.info(
        "Stage 05 starting — {} video(s) with both audio and pose",
        len(common_ids),
    )

    all_segments: list[Segment] = []

    segments_dir = output_root / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    for video_id in common_ids:
        logger.debug("Segmenting {}", video_id)
        kept = process_video_segments(
            audio_by_vid[video_id],
            pose_by_vid[video_id],
            config,
            output_root,
        )

        # Write per-video JSON
        vid_seg_path = _segments_path(output_root, video_id)
        with vid_seg_path.open("wb") as fh:
            fh.write(orjson.dumps([seg.model_dump() for seg in kept]))

        all_segments.extend(kept)

    logger.info(
        "Stage 05 complete — {} total segments from {} video(s)",
        len(all_segments),
        len(common_ids),
    )

    # Write global segment index
    index_file.parent.mkdir(parents=True, exist_ok=True)
    with index_file.open("wb") as fh:
        for seg in all_segments:
            fh.write(seg.model_dump_json_bytes())
            fh.write(b"\n")

    # Write checkpoint sentinel
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()

    return all_segments


def _load_index(path: Path) -> list[Segment]:
    """Load Segment list from ``05_segment_index.jsonl``."""
    if not path.exists():
        return []
    records: list[Segment] = []
    with path.open("rb") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(Segment.model_validate(orjson.loads(line)))
    return records
