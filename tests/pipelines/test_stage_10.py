"""Tests for pipelines/stage_10_qa.py."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dance_dataset_builder.domain.models import DatasetRecord, QAMetrics
from dance_dataset_builder.pipelines.stage_10_qa import (
    compute_statistics,
    run_stage_10,
    sample_spot_checks,
    validate_record,
    validate_record_files,
    validate_record_values,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_record(
    segment_id: str = "vid0001_seg0000",
    video_id: str = "vid0001",
    time_start: float = 0.0,
    time_end: float = 2.0,
    bpm: float = 120.0,
    mel_path: str = "features/audio/vid0001_seg0000.npy",
    pose_raw_path: str = "poses/raw/vid0001_seg0000.npy",
    pose_norm_path: str = "poses/normalized/vid0001_seg0000.npy",
    motion_features: dict[str, float] | None = None,
    audio_features: dict[str, float] | None = None,
    cluster_id: int | None = None,
    split: str | None = None,
    qa: QAMetrics | None = None,
) -> DatasetRecord:
    return DatasetRecord(
        segment_id=segment_id,
        video_id=video_id,
        time_start=time_start,
        time_end=time_end,
        bpm=bpm,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5],
        mel_path=mel_path,
        pose_raw_path=pose_raw_path,
        pose_norm_path=pose_norm_path,
        motion_features=motion_features,
        audio_features=audio_features,
        cluster_id=cluster_id,
        split=split,
        qa=qa,
    )


def make_records(n: int, base_bpm: float = 120.0) -> list[DatasetRecord]:
    return [
        make_record(
            segment_id=f"vid0001_seg{i:04d}",
            bpm=base_bpm + i * 5,
            cluster_id=i % 3,
            split="train" if i < n * 0.7 else "val",
            motion_features={"total_energy": float(i), "mean_speed": float(i * 0.1)},
            audio_features={"mean_rms_db": float(-40 - i), "onset_density": float(i * 0.5)},
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# validate_record_values
# ---------------------------------------------------------------------------


class TestValidateRecordValues:
    def test_valid_record_has_no_errors(self):
        record = make_record()
        assert validate_record_values(record) == []

    def test_invalid_time_range(self):
        record = make_record(time_start=2.0, time_end=1.0)
        errors = validate_record_values(record)
        assert any("time" in e for e in errors)

    def test_zero_duration(self):
        record = make_record(time_start=1.0, time_end=1.0)
        errors = validate_record_values(record)
        assert any("time" in e for e in errors)

    def test_non_positive_bpm(self):
        record = make_record(bpm=0.0)
        errors = validate_record_values(record)
        assert any("bpm" in e for e in errors)

    def test_negative_bpm(self):
        record = make_record(bpm=-10.0)
        errors = validate_record_values(record)
        assert any("bpm" in e for e in errors)

    def test_nan_in_motion_features(self):
        record = make_record(motion_features={"mean_speed": float("nan")})
        errors = validate_record_values(record)
        assert any("NaN" in e for e in errors)

    def test_nan_in_audio_features(self):
        record = make_record(audio_features={"onset_density": float("nan")})
        errors = validate_record_values(record)
        assert any("NaN" in e for e in errors)

    def test_multiple_nans_detected(self):
        record = make_record(
            motion_features={"a": float("nan"), "b": float("nan"), "c": 1.0}
        )
        errors = validate_record_values(record)
        assert len([e for e in errors if "NaN" in e]) >= 1


# ---------------------------------------------------------------------------
# validate_record_files
# ---------------------------------------------------------------------------


class TestValidateRecordFiles:
    def test_missing_mel_file(self):
        record = make_record(mel_path="/nonexistent/path/mel.npy")
        errors = validate_record_files(record)
        assert any("mel_path" in e for e in errors)

    def test_missing_pose_raw_file(self):
        record = make_record(pose_raw_path="/nonexistent/path/raw.npy")
        errors = validate_record_files(record)
        assert any("pose_raw_path" in e for e in errors)

    def test_missing_pose_norm_file(self):
        record = make_record(pose_norm_path="/nonexistent/path/norm.npy")
        errors = validate_record_files(record)
        assert any("pose_norm_path" in e for e in errors)

    def test_empty_mel_path(self):
        record = make_record(mel_path="")
        errors = validate_record_files(record)
        assert any("mel_path" in e for e in errors)

    def test_real_files_have_no_errors(self, tmp_path: Path):
        mel = np.zeros((10, 16), dtype=np.float32)
        pose = np.zeros((5, 33, 3), dtype=np.float32)
        mel_p = tmp_path / "mel.npy"
        raw_p = tmp_path / "raw.npy"
        norm_p = tmp_path / "norm.npy"
        np.save(mel_p, mel)
        np.save(raw_p, pose)
        np.save(norm_p, pose)

        record = make_record(
            mel_path=str(mel_p),
            pose_raw_path=str(raw_p),
            pose_norm_path=str(norm_p),
        )
        assert validate_record_files(record) == []


# ---------------------------------------------------------------------------
# validate_record (combined)
# ---------------------------------------------------------------------------


class TestValidateRecord:
    def test_nan_detected_without_file_checks(self):
        record = make_record(motion_features={"x": float("nan")})
        errors = validate_record(record, check_files=False)
        assert any("NaN" in e for e in errors)

    def test_broken_path_detected_with_file_checks(self):
        record = make_record(mel_path="/dev/null/missing.npy")
        errors = validate_record(record, check_files=True)
        assert any("mel_path" in e for e in errors)

    def test_valid_record_no_file_checks(self):
        record = make_record()
        assert validate_record(record, check_files=False) == []


# ---------------------------------------------------------------------------
# compute_statistics
# ---------------------------------------------------------------------------


class TestComputeStatistics:
    def test_segment_count(self):
        records = make_records(10)
        stats = compute_statistics(records)
        assert stats["segment_count"] == 10

    def test_video_count(self):
        records = [make_record(segment_id=f"v{vid}_s{i}", video_id=f"vid{vid}") for vid in range(3) for i in range(2)]
        stats = compute_statistics(records)
        assert stats["video_count"] == 3

    def test_split_breakdown_keys(self):
        records = make_records(10)
        stats = compute_statistics(records)
        assert "split_breakdown" in stats
        assert isinstance(stats["split_breakdown"], dict)

    def test_cluster_distribution(self):
        records = make_records(9)  # 3 clusters × 3 records
        stats = compute_statistics(records)
        assert "cluster_distribution" in stats

    def test_duration_histogram_present(self):
        records = make_records(5)
        stats = compute_statistics(records)
        assert "duration_histogram" in stats
        h = stats["duration_histogram"]
        assert "bins" in h and "counts" in h

    def test_bpm_distribution_present(self):
        records = make_records(5)
        stats = compute_statistics(records)
        assert "bpm_distribution" in stats

    def test_feature_counts(self):
        records = make_records(8)
        stats = compute_statistics(records)
        assert stats["motion_features_present"] == 8
        assert stats["audio_features_present"] == 8
        assert stats["cluster_assigned"] == 8

    def test_empty_records(self):
        stats = compute_statistics([])
        assert stats["segment_count"] == 0
        assert stats["video_count"] == 0


# ---------------------------------------------------------------------------
# sample_spot_checks
# ---------------------------------------------------------------------------


class TestSampleSpotChecks:
    def test_returns_dict(self):
        records = make_records(20)
        samples = sample_spot_checks(records, n_per_stratum=2, seed=0)
        assert isinstance(samples, dict)

    def test_low_confidence_stratum_present(self):
        records = make_records(20)
        samples = sample_spot_checks(records, n_per_stratum=2, seed=0)
        assert "low_confidence" in samples

    def test_high_motion_stratum_present(self):
        records = make_records(20)
        samples = sample_spot_checks(records, n_per_stratum=2, seed=0)
        assert "high_motion" in samples

    def test_cluster_strata_cover_all_clusters(self):
        records = make_records(12)  # 3 clusters
        samples = sample_spot_checks(records, n_per_stratum=2, seed=0)
        cluster_strata = [k for k in samples if k.startswith("cluster_")]
        # Should have one stratum per unique cluster_id
        cluster_ids = {r.cluster_id for r in records}
        assert len(cluster_strata) == len(cluster_ids)

    def test_bpm_strata_coverage(self):
        records = [
            make_record(segment_id=f"s{i}", bpm=80.0)  # slow
            for i in range(5)
        ] + [
            make_record(segment_id=f"s{i+5}", bpm=130.0)  # fast
            for i in range(5)
        ]
        samples = sample_spot_checks(records, n_per_stratum=2, seed=0)
        bpm_strata = [k for k in samples if k.startswith("bpm_")]
        assert len(bpm_strata) == 2  # slow and fast

    def test_sampled_ids_are_valid_segment_ids(self):
        records = make_records(15)
        all_ids = {r.segment_id for r in records}
        samples = sample_spot_checks(records, n_per_stratum=3, seed=0)
        for stratum_ids in samples.values():
            for sid in stratum_ids:
                assert sid in all_ids

    def test_n_per_stratum_respected(self):
        records = make_records(30)
        n = 3
        samples = sample_spot_checks(records, n_per_stratum=n, seed=0)
        for key, ids in samples.items():
            assert len(ids) <= n, f"stratum {key!r} has {len(ids)} > {n}"

    def test_empty_records_returns_empty_dict(self):
        samples = sample_spot_checks([], n_per_stratum=3, seed=0)
        assert samples == {}

    def test_reproducible_with_same_seed(self):
        records = make_records(20)
        s1 = sample_spot_checks(records, seed=7)
        s2 = sample_spot_checks(records, seed=7)
        assert s1 == s2

    def test_qa_confidence_used_for_low_confidence_stratum(self):
        """Records with explicit QA metrics should drive the low-confidence stratum."""
        low_conf = make_record(
            segment_id="low",
            qa=QAMetrics(
                visible_joint_ratio=0.3,
                consecutive_dropout_ratio=0.7,
                avg_confidence=0.1,
                feet_visible=False,
                torso_visible=False,
            ),
        )
        high_conf = make_record(
            segment_id="high",
            qa=QAMetrics(
                visible_joint_ratio=0.95,
                consecutive_dropout_ratio=0.05,
                avg_confidence=0.9,
                feet_visible=True,
                torso_visible=True,
            ),
        )
        records = [low_conf, high_conf]
        samples = sample_spot_checks(records, n_per_stratum=1, seed=0)
        assert "low" in samples.get("low_confidence", [])


# ---------------------------------------------------------------------------
# run_stage_10
# ---------------------------------------------------------------------------


class TestRunStage10:
    def _make_config(self):
        from dance_dataset_builder.config.schema import PipelineConfig
        return PipelineConfig()

    def test_report_written(self, tmp_path: Path):
        config = self._make_config()
        records = make_records(10)
        report = run_stage_10(config, records, tmp_path, check_files=False)
        report_file = tmp_path / "artifacts" / "10_qa_report.json"
        assert report_file.exists()

    def test_samples_written(self, tmp_path: Path):
        config = self._make_config()
        records = make_records(10)
        run_stage_10(config, records, tmp_path, check_files=False)
        samples_file = tmp_path / "artifacts" / "10_qa_samples.json"
        assert samples_file.exists()

    def test_sentinel_written(self, tmp_path: Path):
        config = self._make_config()
        records = make_records(5)
        run_stage_10(config, records, tmp_path, check_files=False)
        sentinel = tmp_path / "artifacts" / ".checkpoints" / "10_qa.done"
        assert sentinel.exists()

    def test_report_has_expected_keys(self, tmp_path: Path):
        config = self._make_config()
        records = make_records(8)
        report = run_stage_10(config, records, tmp_path, check_files=False)
        for key in ("n_records", "n_invalid", "n_nan_features", "statistics"):
            assert key in report, f"Key {key!r} missing from report"

    def test_nan_records_counted(self, tmp_path: Path):
        config = self._make_config()
        bad = make_record(
            segment_id="nan_seg",
            motion_features={"energy": float("nan")},
        )
        good = make_records(5)
        report = run_stage_10(config, [bad] + good, tmp_path, check_files=False)
        assert report["n_nan_features"] >= 1
        assert "nan_seg" in report["nan_segment_ids"]

    def test_skips_if_sentinel_exists(self, tmp_path: Path):
        config = self._make_config()
        records = make_records(5)
        # First run
        run_stage_10(config, records, tmp_path, check_files=False)
        # Write a sentinel-tagged report to detect second run
        report_file = tmp_path / "artifacts" / "10_qa_report.json"
        report_file.write_text(json.dumps({"sentinel_test": True}))
        # Second run without force — should load from file
        report = run_stage_10(config, records, tmp_path, check_files=False)
        assert report.get("sentinel_test") is True

    def test_force_reruns(self, tmp_path: Path):
        config = self._make_config()
        records = make_records(5)
        run_stage_10(config, records, tmp_path, check_files=False)
        # Overwrite report to detect rerun
        report_file = tmp_path / "artifacts" / "10_qa_report.json"
        report_file.write_text(json.dumps({"sentinel_test": True}))
        # Force rerun — should not load sentinel content
        report = run_stage_10(config, records, tmp_path, force=True, check_files=False)
        assert "sentinel_test" not in report

    def test_empty_records(self, tmp_path: Path):
        config = self._make_config()
        report = run_stage_10(config, [], tmp_path, check_files=False)
        assert report["n_records"] == 0

    def test_missing_file_flagged(self, tmp_path: Path):
        config = self._make_config()
        bad = make_record(
            segment_id="missing_file_seg",
            mel_path="/absolutely/nonexistent/mel.npy",
        )
        report = run_stage_10(config, [bad], tmp_path, check_files=True)
        assert report["n_missing_files"] >= 1
        assert "missing_file_seg" in report["missing_file_segment_ids"]
