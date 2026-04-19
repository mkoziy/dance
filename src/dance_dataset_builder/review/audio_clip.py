"""Audio clip resolution for segment review playback."""

from __future__ import annotations

from pathlib import Path
import wave

from dance_dataset_builder.domain.models import DatasetRecord
from dance_dataset_builder.review.models import AudioClip


def build_audio_clip(record: DatasetRecord, *, output_root: Path) -> AudioClip:
    context_path = output_root / "audio" / f"{record.video_id}.wav"
    if not context_path.exists():
        raise FileNotFoundError(f"Missing parent WAV for {record.video_id}: {context_path}")

    duration = record.time_end - record.time_start
    if duration <= 0:
        raise ValueError(f"Invalid segment duration for {record.segment_id}: {duration}")

    clip_path = output_root / "artifacts" / "review_audio" / f"{record.segment_id}.wav"
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    _materialize_clip(
        context_path=context_path,
        clip_path=clip_path,
        time_start=record.time_start,
        time_end=record.time_end,
    )

    return AudioClip(
        segment_id=record.segment_id,
        video_id=record.video_id,
        path=clip_path,
        context_path=context_path,
        time_start=record.time_start,
        time_end=record.time_end,
        duration=duration,
    )


def _materialize_clip(
    *, context_path: Path, clip_path: Path, time_start: float, time_end: float
) -> None:
    with wave.open(str(context_path), "rb") as source:
        sample_rate = source.getframerate()
        start_frame = max(0, int(round(time_start * sample_rate)))
        end_frame = max(start_frame, int(round(time_end * sample_rate)))
        source.setpos(start_frame)
        frames = source.readframes(end_frame - start_frame)
        params = source.getparams()

    with wave.open(str(clip_path), "wb") as clip_file:
        clip_file.setparams(params)
        clip_file.writeframes(frames)
