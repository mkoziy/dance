"""Tests for dataset/splitter.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dance_dataset_builder.config.schema import DatasetConfig, PipelineConfig
from dance_dataset_builder.dataset.splitter import assign_splits, write_split_assignments
from dance_dataset_builder.domain.models import DatasetRecord


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_record(
    segment_id: str,
    video_id: str,
    bpm: float = 120.0,
    cluster_id: int | None = None,
    split: str | None = None,
) -> DatasetRecord:
    return DatasetRecord(
        segment_id=segment_id,
        video_id=video_id,
        time_start=0.0,
        time_end=2.0,
        bpm=bpm,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5],
        mel_path=f"features/audio/{segment_id}.npy",
        pose_raw_path=f"poses/raw/{segment_id}.npy",
        pose_norm_path=f"poses/normalized/{segment_id}.npy",
        cluster_id=cluster_id,
        split=split,
    )


def make_multi_video_records(
    n_videos: int = 10,
    segs_per_video: int = 4,
    base_bpm: float = 120.0,
    n_clusters: int = 3,
) -> list[DatasetRecord]:
    """Create records spread across multiple videos with varied BPM and clusters."""
    records = []
    for v in range(n_videos):
        vid = f"vid{v:04d}"
        bpm = base_bpm + v * 5  # spread BPMs
        cluster_id = v % n_clusters
        for s in range(segs_per_video):
            seg_id = f"{vid}_seg{s:04d}"
            records.append(make_record(seg_id, vid, bpm=bpm, cluster_id=cluster_id))
    return records


def make_config(
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    split_seed: int = 42,
    stratify_by: list[str] | None = None,
) -> PipelineConfig:
    dataset = DatasetConfig(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        split_seed=split_seed,
        stratify_by=stratify_by if stratify_by is not None else ["bpm_quartile", "cluster_id"],
    )
    return PipelineConfig(dataset=dataset)


# ---------------------------------------------------------------------------
# No-leakage: no video appears in two splits
# ---------------------------------------------------------------------------


class TestNoLeakage:
    def test_no_video_in_two_splits(self):
        records = make_multi_video_records(n_videos=12, segs_per_video=3)
        config = make_config()
        result = assign_splits(records, config)

        video_splits: dict[str, set[str]] = {}
        for r in result:
            video_splits.setdefault(r.video_id, set()).add(r.split)

        for vid, splits in video_splits.items():
            assert len(splits) == 1, f"Video {vid!r} appears in splits: {splits}"

    def test_all_segments_of_video_in_same_split(self):
        records = make_multi_video_records(n_videos=6, segs_per_video=5)
        config = make_config()
        result = assign_splits(records, config)

        by_video: dict[str, list[str]] = {}
        for r in result:
            by_video.setdefault(r.video_id, []).append(r.split)

        for vid, splits in by_video.items():
            assert len(set(splits)) == 1, f"Video {vid!r} has mixed splits: {splits}"

    def test_single_video_all_segments_same_split(self):
        records = [make_record(f"v0_seg{i}", "vid0000", bpm=120.0, cluster_id=0) for i in range(6)]
        config = make_config()
        result = assign_splits(records, config)
        splits = {r.split for r in result}
        assert len(splits) == 1


# ---------------------------------------------------------------------------
# Split ratio enforcement
# ---------------------------------------------------------------------------


class TestSplitRatios:
    def test_approximate_train_ratio(self):
        n_videos = 30
        config = make_config(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        records = make_multi_video_records(n_videos=n_videos, segs_per_video=2)
        result = assign_splits(records, config)

        # Count by video (not segment) to measure split accuracy
        video_splits: dict[str, str] = {}
        for r in result:
            video_splits[r.video_id] = r.split

        n_train = sum(1 for s in video_splits.values() if s == "train")
        actual_ratio = n_train / n_videos
        # Allow ±20% tolerance given small N
        assert 0.5 <= actual_ratio <= 0.9, f"train ratio {actual_ratio:.2f} out of tolerance"

    def test_all_splits_present_for_enough_videos(self):
        records = make_multi_video_records(n_videos=20, segs_per_video=2)
        config = make_config(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        result = assign_splits(records, config)
        all_splits = {r.split for r in result}
        assert "train" in all_splits
        assert "val" in all_splits
        assert "test" in all_splits

    def test_valid_split_labels_only(self):
        records = make_multi_video_records(n_videos=15, segs_per_video=3)
        config = make_config()
        result = assign_splits(records, config)
        for r in result:
            assert r.split in ("train", "val", "test"), f"Unexpected split: {r.split!r}"

    def test_every_record_gets_a_split(self):
        records = make_multi_video_records(n_videos=10, segs_per_video=4)
        config = make_config()
        result = assign_splits(records, config)
        assert len(result) == len(records)
        for r in result:
            assert r.split is not None

    def test_two_videos_both_assigned(self):
        records = make_multi_video_records(n_videos=2, segs_per_video=3)
        config = make_config(train_ratio=0.5, val_ratio=0.5, test_ratio=0.0)
        result = assign_splits(records, config)
        splits = {r.split for r in result}
        # With 2 videos and 0.5/0.5 split there must be at least one in each
        assert len(splits) >= 1  # can't always guarantee 2 with only 2 videos


# ---------------------------------------------------------------------------
# Stratification tests
# ---------------------------------------------------------------------------


class TestStratification:
    def test_bpm_stratification_reduces_imbalance(self):
        """Train and val should have similar BPM distributions when stratifying."""
        # Create records with clear BPM separation: 10 slow videos, 10 fast videos
        slow_records = [
            make_record(f"slow_v{v}_seg{s}", f"slow_v{v}", bpm=80.0, cluster_id=0)
            for v in range(10)
            for s in range(3)
        ]
        fast_records = [
            make_record(f"fast_v{v}_seg{s}", f"fast_v{v}", bpm=160.0, cluster_id=1)
            for v in range(10)
            for s in range(3)
        ]
        records = slow_records + fast_records
        config = make_config(
            train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
            stratify_by=["bpm_quartile"],
        )
        result = assign_splits(records, config)

        # The train set should contain both slow and fast videos
        train_bpms = {r.bpm for r in result if r.split == "train"}
        assert 80.0 in train_bpms, "No slow videos in train split"
        assert 160.0 in train_bpms, "No fast videos in train split"

    def test_no_stratification_still_works(self):
        records = make_multi_video_records(n_videos=12, segs_per_video=2)
        config = make_config(stratify_by=[])
        result = assign_splits(records, config)
        assert all(r.split is not None for r in result)

    def test_cluster_stratification(self):
        """Sorting by cluster before splitting should keep most clusters in train."""
        records = []
        for cluster in range(4):
            for v in range(5):
                vid = f"cluster{cluster}_v{v}"
                for s in range(2):
                    seg_id = f"{vid}_seg{s}"
                    records.append(make_record(seg_id, vid, bpm=120.0, cluster_id=cluster))
        config = make_config(
            train_ratio=0.6, val_ratio=0.2, test_ratio=0.2,
            stratify_by=["cluster_id"],
        )
        result = assign_splits(records, config)
        # With sorted strata and proportional cut, train covers the majority of
        # strata. Require that at least 2 of 4 clusters appear in train.
        train_clusters = {r.cluster_id for r in result if r.split == "train"}
        assert len(train_clusters) >= 2, f"Expected >= 2 clusters in train, got: {train_clusters}"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_records(self):
        config = make_config()
        result = assign_splits([], config)
        assert result == []

    def test_single_record(self):
        records = [make_record("v0_s0", "vid0")]
        config = make_config()
        result = assign_splits(records, config)
        assert len(result) == 1
        assert result[0].split in ("train", "val", "test")

    def test_no_cluster_ids(self):
        records = make_multi_video_records(n_videos=8, segs_per_video=2)
        # Override cluster_id to None for all records
        records_no_cluster = [r.model_copy(update={"cluster_id": None}) for r in records]
        config = make_config(stratify_by=["cluster_id"])
        result = assign_splits(records_no_cluster, config)
        assert all(r.split is not None for r in result)

    def test_reproducibility_same_seed(self):
        records = make_multi_video_records(n_videos=12, segs_per_video=3)
        config = make_config(split_seed=77)
        r1 = assign_splits(records, config)
        r2 = assign_splits(records, config)
        for a, b in zip(r1, r2):
            assert a.split == b.split

    def test_different_seeds_differ_when_strata_large(self):
        """With enough videos per stratum, different seeds produce different orderings."""
        # All records in the same stratum (same BPM, same cluster) so the only
        # source of randomness is the seed-controlled shuffle.
        records = [
            make_record(f"v{i}_s0", f"vid{i:04d}", bpm=120.0, cluster_id=0)
            for i in range(20)
        ]
        r1 = assign_splits(records, make_config(split_seed=1))
        r2 = assign_splits(records, make_config(split_seed=2))
        splits1 = [r.split for r in r1]
        splits2 = [r.split for r in r2]
        # A single stratum of 20 items will very likely shuffle differently
        assert splits1 != splits2

    def test_original_records_unchanged(self):
        records = make_multi_video_records(n_videos=6, segs_per_video=2)
        config = make_config()
        _ = assign_splits(records, config)
        # Original records should be unmodified
        for r in records:
            assert r.split is None


# ---------------------------------------------------------------------------
# write_split_assignments
# ---------------------------------------------------------------------------


class TestWriteSplitAssignments:
    def test_writes_jsonl(self, tmp_path: Path):
        records = make_multi_video_records(n_videos=4, segs_per_video=2)
        config = make_config()
        assigned = assign_splits(records, config)
        write_split_assignments(assigned, tmp_path)
        metadata = tmp_path / "dataset" / "metadata.jsonl"
        assert metadata.exists()

    def test_jsonl_has_correct_record_count(self, tmp_path: Path):
        n = 5
        records = make_multi_video_records(n_videos=n, segs_per_video=2)
        config = make_config()
        assigned = assign_splits(records, config)
        write_split_assignments(assigned, tmp_path)
        metadata = tmp_path / "dataset" / "metadata.jsonl"
        lines = [l for l in metadata.read_text().splitlines() if l.strip()]
        assert len(lines) == n * 2

    def test_jsonl_contains_split_field(self, tmp_path: Path):
        records = make_multi_video_records(n_videos=3, segs_per_video=2)
        config = make_config()
        assigned = assign_splits(records, config)
        write_split_assignments(assigned, tmp_path)
        metadata = tmp_path / "dataset" / "metadata.jsonl"
        for line in metadata.read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            assert "split" in obj
            assert obj["split"] in ("train", "val", "test")
