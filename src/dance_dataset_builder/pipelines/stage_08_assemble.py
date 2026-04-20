"""Stage 08 — Dataset assembly.

For each segment that survived quality filtering (stage 05), this stage:

1. Loads the full-video pose (raw + normalised) and mel spectrogram arrays.
2. Slices per-segment arrays and writes them to disk.
3. Assembles and validates a DatasetRecord for each segment.
4. Writes ``dataset/metadata.jsonl`` with one record per line.

Outputs:
  - ``poses/raw/{segment_id}.npy``
  - ``poses/normalized/{segment_id}.npy``
  - ``features/audio/{segment_id}.npy``
  - ``dataset/metadata.jsonl``
  - ``artifacts/.checkpoints/08_assembled.done``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import orjson
from loguru import logger

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.dataset.assembler import (
    assemble_record,
    save_segment_arrays,
    validate_record,
)
from dance_dataset_builder.dataset.writer import write_jsonl
from dance_dataset_builder.domain.models import (
    AudioFeatures,
    DatasetRecord,
    PoseSequence,
    Segment,
)
from dance_dataset_builder.segmentation.segmenter import build_alignment_grid_for_video

_CHECKPOINT_NAME = "08_assembled.done"
_METADATA_NAME = "metadata.jsonl"


def _checkpoint_path(output_root: Path) -> Path:
    return output_root / "artifacts" / ".checkpoints" / _CHECKPOINT_NAME


def _metadata_path(output_root: Path) -> Path:
    return output_root / "dataset" / _METADATA_NAME


def run_stage_08(
    config: PipelineConfig,
    segments: list[Segment],
    audio_index: list[AudioFeatures],
    pose_index: list[PoseSequence],
    output_root: Path,
    *,
    force: bool = False,
) -> list[DatasetRecord]:
    """Run stage 08: dataset assembly.

    Parameters
    ----------
    config:
        Pipeline configuration.
    segments:
        Segment list from stage 05 (paths empty, populated here).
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
    list[DatasetRecord]
        All successfully assembled and validated records.
    """
    sentinel = _checkpoint_path(output_root)
    metadata_file = _metadata_path(output_root)

    if sentinel.exists() and not force:
        logger.info("Stage 08 already complete (sentinel exists). Loading metadata.")
        return _load_metadata(metadata_file)

    audio_by_vid = {af.video_id: af for af in audio_index}
    pose_by_vid = {ps.video_id: ps for ps in pose_index}

    logger.info(
        "Stage 08 starting — assembling {} segment(s)", len(segments)
    )

    records: list[DatasetRecord] = []
    skipped = 0

    for segment in segments:
        video_id = segment.video_id

        if video_id not in audio_by_vid or video_id not in pose_by_vid:
            logger.warning(
                "[{}] No audio or pose index entry — skipping segment {}",
                video_id,
                segment.id,
            )
            skipped += 1
            continue

        af = audio_by_vid[video_id]
        ps = pose_by_vid[video_id]

        # Load full-video arrays
        try:
            pose_raw = np.load(ps.raw_path)
            pose_norm = np.load(ps.norm_path)
            mel = np.load(af.mel_path)
        except Exception as exc:
            logger.warning(
                "[{}] Could not load arrays for segment {}: {}",
                video_id,
                segment.id,
                exc,
            )
            skipped += 1
            continue

        # Build alignment grid for mel slice computation
        grid = build_alignment_grid_for_video(
            af, ps, hop_length=config.beat_tracking.hop_length
        )

        # Slice and write per-segment arrays; returns segment with paths filled
        try:
            updated_seg = save_segment_arrays(
                segment, grid, pose_raw, pose_norm, mel, output_root, pose_sequence=ps
            )
        except Exception as exc:
            logger.warning(
                "[{}] Could not save arrays for segment {}: {}",
                video_id,
                segment.id,
                exc,
            )
            skipped += 1
            continue

        # Build dataset record
        record = assemble_record(updated_seg, af, ps)

        # Validate
        errors = validate_record(record)
        if errors:
            for err in errors:
                logger.warning(
                    "[{}] Validation error in segment {}: {}",
                    video_id,
                    segment.id,
                    err,
                )

        records.append(record)

    logger.info(
        "Stage 08 complete — {} record(s) assembled, {} skipped",
        len(records),
        skipped,
    )

    # Write dataset/metadata.jsonl
    write_jsonl(records, metadata_file)

    # Write checkpoint sentinel
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()

    return records


def _load_metadata(path: Path) -> list[DatasetRecord]:
    """Load DatasetRecord list from ``dataset/metadata.jsonl``."""
    if not path.exists():
        return []
    records: list[DatasetRecord] = []
    with path.open("rb") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(DatasetRecord.model_validate(orjson.loads(line)))
    return records
