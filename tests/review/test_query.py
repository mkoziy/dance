from __future__ import annotations

from dance_dataset_builder.domain.models import DatasetRecord
from dance_dataset_builder.review.query import filter_records


def make_record(
    segment_id: str,
    *,
    video_id: str = "vid1",
    cluster_id: int | None = None,
    split: str | None = None,
    bpm: float = 120.0,
) -> DatasetRecord:
    return DatasetRecord(
        segment_id=segment_id,
        video_id=video_id,
        time_start=0.0,
        time_end=1.0,
        bpm=bpm,
        beat_timestamps=[0.0],
        mel_path=f"output/features/audio/{segment_id}.npy",
        pose_raw_path=f"output/poses/raw/{segment_id}.npy",
        pose_norm_path=f"output/poses/normalized/{segment_id}.npy",
        cluster_id=cluster_id,
        split=split,
    )


def test_filter_records_by_cluster_and_split() -> None:
    records = [
        make_record("seg1", cluster_id=3, split="train"),
        make_record("seg2", cluster_id=3, split="train"),
        make_record("seg3", cluster_id=4, split="train"),
    ]

    filtered = filter_records(records, cluster_id=3, split="train")

    assert [record.segment_id for record in filtered] == ["seg1", "seg2"]


def test_filter_records_by_video_and_bpm_range() -> None:
    records = [
        make_record("seg1", video_id="vid1", bpm=100.0),
        make_record("seg2", video_id="vid2", bpm=120.0),
        make_record("seg3", video_id="vid2", bpm=140.0),
    ]

    filtered = filter_records(records, video_id="vid2", bpm_min=110.0, bpm_max=130.0)

    assert [record.segment_id for record in filtered] == ["seg2"]
