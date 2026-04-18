from __future__ import annotations

from pathlib import Path

from dance_dataset_builder.domain.models import DatasetRecord
from dance_dataset_builder.review.audio_clip import build_audio_clip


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
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(b"RIFFdemo")

    clip = build_audio_clip(record, output_root=tmp_path)

    assert clip.time_start == record.time_start
    assert clip.time_end == record.time_end
    assert clip.path == audio_path

