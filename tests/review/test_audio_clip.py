from __future__ import annotations

import wave
from pathlib import Path

import pytest

from dance_dataset_builder.domain.models import DatasetRecord
from dance_dataset_builder.review.audio_clip import build_audio_clip


def _write_wav(path: Path, *, sample_rate: int = 8000, duration_seconds: float = 3.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_count = int(sample_rate * duration_seconds)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frame_count)


def _read_wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav_file:
        return wav_file.getnframes() / wav_file.getframerate()


def test_resolve_audio_clip_request_maps_segment_to_parent_wav(tmp_path: Path) -> None:
    record = DatasetRecord(
        segment_id="seg1",
        video_id="vid1",
        time_start=1.25,
        time_end=2.5,
        bpm=120.0,
        beat_timestamps=[1.25, 2.0],
        mel_path="output/features/audio/seg1.npy",
        pose_raw_path="output/poses/raw/seg1.npy",
        pose_norm_path="output/poses/normalized/seg1.npy",
    )
    audio_path = tmp_path / "audio" / "vid1.wav"
    _write_wav(audio_path)

    clip = build_audio_clip(record, output_root=tmp_path)

    assert clip.time_start == record.time_start
    assert clip.time_end == record.time_end
    assert clip.context_path == audio_path
    assert clip.path == tmp_path / "artifacts" / "review_audio" / "seg1.wav"
    assert clip.duration == 1.25
    assert clip.path.exists()
    assert _read_wav_duration_seconds(clip.path) == pytest.approx(1.25)


def test_build_audio_clip_raises_for_missing_parent_wav(tmp_path: Path) -> None:
    record = DatasetRecord(
        segment_id="seg1",
        video_id="missing",
        time_start=0.0,
        time_end=1.0,
        bpm=120.0,
        beat_timestamps=[0.0],
        mel_path="output/features/audio/seg1.npy",
        pose_raw_path="output/poses/raw/seg1.npy",
        pose_norm_path="output/poses/normalized/seg1.npy",
    )

    with pytest.raises(FileNotFoundError, match="Missing parent WAV for missing"):
        build_audio_clip(record, output_root=tmp_path)


def test_build_audio_clip_raises_for_zero_or_negative_duration(tmp_path: Path) -> None:
    audio_path = tmp_path / "audio" / "vid1.wav"
    _write_wav(audio_path)

    zero_duration = DatasetRecord(
        segment_id="seg_zero",
        video_id="vid1",
        time_start=1.0,
        time_end=1.0,
        bpm=120.0,
        beat_timestamps=[1.0],
        mel_path="output/features/audio/seg_zero.npy",
        pose_raw_path="output/poses/raw/seg_zero.npy",
        pose_norm_path="output/poses/normalized/seg_zero.npy",
    )
    negative_duration = DatasetRecord(
        segment_id="seg_negative",
        video_id="vid1",
        time_start=2.0,
        time_end=1.0,
        bpm=120.0,
        beat_timestamps=[1.0],
        mel_path="output/features/audio/seg_negative.npy",
        pose_raw_path="output/poses/raw/seg_negative.npy",
        pose_norm_path="output/poses/normalized/seg_negative.npy",
    )

    with pytest.raises(ValueError, match="Invalid segment duration for seg_zero: 0.0"):
        build_audio_clip(zero_duration, output_root=tmp_path)

    with pytest.raises(ValueError, match="Invalid segment duration for seg_negative: -1.0"):
        build_audio_clip(negative_duration, output_root=tmp_path)
