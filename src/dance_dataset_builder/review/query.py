"""Pure filtering helpers for the review queue."""

from __future__ import annotations

from dance_dataset_builder.domain.models import DatasetRecord


def filter_records(
    records: list[DatasetRecord],
    *,
    video_channel: dict[str, str | None] | None = None,
    channel: str | None = None,
    split: str | None = None,
    cluster_id: int | None = None,
    video_id: str | None = None,
    bpm_min: float | None = None,
    bpm_max: float | None = None,
) -> list[DatasetRecord]:
    filtered: list[DatasetRecord] = []

    for record in records:
        if channel is not None and video_channel is not None:
            if video_channel.get(record.video_id) != channel:
                continue
        if split is not None and record.split != split:
            continue
        if cluster_id is not None and record.cluster_id != cluster_id:
            continue
        if video_id is not None and record.video_id != video_id:
            continue
        if bpm_min is not None and record.bpm < bpm_min:
            continue
        if bpm_max is not None and record.bpm > bpm_max:
            continue
        filtered.append(record)

    return filtered
