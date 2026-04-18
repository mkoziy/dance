"""Audio clip resolution for segment review playback."""

from __future__ import annotations

from pathlib import Path

from dance_dataset_builder.domain.models import DatasetRecord
from dance_dataset_builder.review.models import AudioClip


def build_audio_clip(record: DatasetRecord, *, output_root: Path) -> AudioClip:
    path = output_root / "audio" / f"{record.video_id}.wav"
    if not path.exists():
        raise FileNotFoundError(f"Missing parent WAV for {record.video_id}: {path}")

    return AudioClip(
        segment_id=record.segment_id,
        video_id=record.video_id,
        path=path,
        time_start=record.time_start,
        time_end=record.time_end,
    )

