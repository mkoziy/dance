"""Regression coverage for the synthetic full-pipeline fixture."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import orjson
import pytest
import yaml

from dance_dataset_builder import cli
from dance_dataset_builder.audio.features import compute_mel_spectrogram
from dance_dataset_builder.config.loader import load_config
from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import DatasetRecord
from dance_dataset_builder.pipelines.stage_01_ingest import run_stage_01
from dance_dataset_builder.pipelines.stage_03_pose import run_stage_03
from dance_dataset_builder.pipelines.stage_10_qa import run_stage_10

EXPECTED_PATH = Path(__file__).with_name("expected.json")

FIXTURE_DURATION_S = 10.0
FIXTURE_FPS = 30.0
FIXTURE_SR = 22_050
FIXTURE_BPM = 120.0
FIXTURE_BEAT_INTERVAL_S = 60.0 / FIXTURE_BPM


def _write_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "output_root": str(tmp_path / "output"),
                "ingestion": {
                    "min_duration": 1.0,
                    "max_duration": 30.0,
                },
                "segmentation": {
                    "phrase_detection_fallback_bars": 4,
                    "stride_phrases": 1,
                    "min_visible_joint_ratio": 0.1,
                    "min_duration": 1.0,
                    "min_mel_energy_db": -100.0,
                    "min_motion_activity": 0.0,
                },
                "clustering": {
                    "n_clusters": 2,
                    "n_init": 1,
                    "random_seed": 7,
                },
            }
        ),
        encoding="utf-8",
    )
    return config_path


def _synth_audio_beats(duration_s: float) -> list[float]:
    return [
        round(index * FIXTURE_BEAT_INTERVAL_S, 6)
        for index in range(int(duration_s / FIXTURE_BEAT_INTERVAL_S))
    ]


def _write_synthetic_video(video_path: Path, *, with_audio: bool = True) -> None:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s=320x240:r={int(FIXTURE_FPS)}:d={FIXTURE_DURATION_S}",
    ]
    if with_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate={FIXTURE_SR}:duration={FIXTURE_DURATION_S}",
                "-c:a",
                "aac",
            ]
        )
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-shortest",
            str(video_path),
        ]
    )
    subprocess.run(cmd, check=True, capture_output=True)


def _deterministic_beat_features(
    waveform: np.ndarray,
    sr: int = FIXTURE_SR,
    hop_length: int = 512,
    start_bpm: float = FIXTURE_BPM,
) -> dict[str, object]:
    del start_bpm
    duration_s = len(waveform) / sr
    beat_timestamps = _synth_audio_beats(duration_s)
    beat_frames = np.asarray(
        [int(round(timestamp * sr / hop_length)) for timestamp in beat_timestamps],
        dtype=np.int64,
    )
    return {
        "bpm": FIXTURE_BPM,
        "beat_timestamps": beat_timestamps,
        "beat_frames": beat_frames,
    }


def _deterministic_downbeat_features(
    waveform: np.ndarray,
    sr: int = FIXTURE_SR,
) -> dict[str, object]:
    duration_s = len(waveform) / sr
    beat_timestamps = _synth_audio_beats(duration_s)
    downbeat_timestamps = beat_timestamps[::4]
    return {"downbeat_timestamps": downbeat_timestamps}


def _deterministic_phrase_length(
    downbeat_timestamps: list[float],
    waveform: np.ndarray,
    sr: int = FIXTURE_SR,
    fallback_bars: int = 4,
) -> int:
    del downbeat_timestamps, waveform, sr
    return fallback_bars


def _deterministic_pose_sequence(
    video_path: Path,
    config: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    del video_path, config
    n_frames = int(FIXTURE_DURATION_S * FIXTURE_FPS)
    timestamps = np.arange(n_frames, dtype=np.float64) / FIXTURE_FPS
    keypoints = np.zeros((n_frames, 33, 3), dtype=np.float32)
    confidence = np.ones((n_frames, 33), dtype=np.float32)

    for frame_index, timestamp in enumerate(timestamps):
        phase = 2.0 * np.pi * timestamp / FIXTURE_BEAT_INTERVAL_S
        torso_x = 0.15 * np.sin(phase)
        wrist_y = 1.15 + 0.2 * np.sin(phase)
        ankle_lift = 0.1 * np.sin(phase)
        ankle_drop = 0.1 * np.sin(phase + np.pi)

        keypoints[frame_index, 11] = [torso_x + 0.15, 1.0, 0.0]
        keypoints[frame_index, 12] = [torso_x - 0.15, 1.0, 0.0]
        keypoints[frame_index, 13] = [torso_x + 0.25, 0.8, 0.0]
        keypoints[frame_index, 14] = [torso_x - 0.25, 0.8, 0.0]
        keypoints[frame_index, 15] = [torso_x + 0.35, wrist_y, 0.05]
        keypoints[frame_index, 16] = [torso_x - 0.35, wrist_y - 0.1, -0.05]
        keypoints[frame_index, 23] = [torso_x + 0.1, 0.0, 0.0]
        keypoints[frame_index, 24] = [torso_x - 0.1, 0.0, 0.0]
        keypoints[frame_index, 25] = [torso_x + 0.08, -0.55 + 0.05 * np.sin(phase), 0.0]
        keypoints[frame_index, 26] = [torso_x - 0.08, -0.55 + 0.05 * np.sin(phase + np.pi), 0.0]
        keypoints[frame_index, 27] = [torso_x + 0.08, -1.0 + ankle_lift, 0.0]
        keypoints[frame_index, 28] = [torso_x - 0.08, -1.0 + ankle_drop, 0.0]

    return keypoints, confidence, timestamps


def _load_records(path: Path) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    with path.open("rb") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                records.append(DatasetRecord.model_validate(orjson.loads(line)))
    return records


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _segment_snapshot(records: list[DatasetRecord]) -> dict[str, object]:
    first = records[0]
    mel = np.load(first.mel_path)
    pose_raw = np.load(first.pose_raw_path)
    pose_norm = np.load(first.pose_norm_path)
    return {
        "mel_shape": list(mel.shape),
        "pose_raw_shape": list(pose_raw.shape),
        "pose_norm_shape": list(pose_norm.shape),
        "mel_sha256": _sha256(Path(first.mel_path)),
        "pose_raw_sha256": _sha256(Path(first.pose_raw_path)),
        "pose_norm_sha256": _sha256(Path(first.pose_norm_path)),
    }


def _run_pipeline(
    tmp_path: Path,
    video_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    config_path = _write_config(tmp_path)
    output_root = tmp_path / "output"

    monkeypatch.setattr(
        "dance_dataset_builder.pipelines.stage_02_audio.compute_beat_features",
        _deterministic_beat_features,
    )
    monkeypatch.setattr(
        "dance_dataset_builder.pipelines.stage_02_audio.compute_downbeat_features",
        _deterministic_downbeat_features,
    )
    monkeypatch.setattr(
        "dance_dataset_builder.pipelines.stage_02_audio.detect_phrase_length",
        _deterministic_phrase_length,
    )
    monkeypatch.setattr(
        "dance_dataset_builder.pipelines.stage_03_pose.extract_pose_sequence",
        _deterministic_pose_sequence,
    )

    exit_code = cli.main(
        [
            "run-all",
            "--config",
            str(config_path),
            "--video-root",
            str(video_root),
        ]
    )

    assert exit_code == 0
    return config_path, output_root


@pytest.fixture
def synthetic_video_root(tmp_path: Path) -> Path:
    video_root = tmp_path / "videos"
    _write_synthetic_video(video_root / "synthetic_10s.mp4")
    return video_root


@pytest.fixture
def synthetic_multi_video_root(tmp_path: Path) -> Path:
    video_root = tmp_path / "videos"
    for index in range(6):
        _write_synthetic_video(video_root / f"synthetic_{index:02d}.mp4")
    return video_root


class TestFullPipelineRegression:
    def test_run_all_matches_expected_snapshot(
        self,
        tmp_path: Path,
        synthetic_video_root: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
        _, output_root = _run_pipeline(tmp_path, synthetic_video_root, monkeypatch)

        metadata_path = output_root / "dataset" / "metadata.jsonl"
        assert metadata_path.exists()
        records = _load_records(metadata_path)
        assert len(records) == expected["record_count"]
        assert records[0].bpm == pytest.approx(expected["bpm"], abs=0.01)

        snapshot = _segment_snapshot(records)
        assert snapshot == expected["first_segment"]

        qa_report = json.loads((output_root / "artifacts" / "10_qa_report.json").read_text())
        assert qa_report["statistics"]["segment_count"] == expected["record_count"]

    def test_pipeline_writes_expected_feature_shapes(
        self,
        tmp_path: Path,
        synthetic_video_root: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _, output_root = _run_pipeline(tmp_path, synthetic_video_root, monkeypatch)
        records = _load_records(output_root / "dataset" / "metadata.jsonl")
        assert len(records) > 0

        for record in records:
            mel = np.load(record.mel_path)
            pose_raw = np.load(record.pose_raw_path)
            pose_norm = np.load(record.pose_norm_path)
            assert mel.ndim == 2
            assert mel.shape[1] == 128
            assert pose_raw.shape[1:] == (33, 3)
            assert pose_norm.shape[1:] == (33, 3)

    def test_run_all_produces_expected_artifacts_and_record_fields(
        self,
        tmp_path: Path,
        synthetic_video_root: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config_path, output_root = _run_pipeline(tmp_path, synthetic_video_root, monkeypatch)

        expected_paths = [
            output_root / "artifacts" / "01_video_manifest.jsonl",
            output_root / "artifacts" / "02_audio_index.jsonl",
            output_root / "artifacts" / "03_pose_index.jsonl",
            output_root / "artifacts" / "05_segment_index.jsonl",
            output_root / "artifacts" / "motion_features.jsonl",
            output_root / "artifacts" / "audio_segment_features.jsonl",
            output_root / "artifacts" / "09_cluster_report.json",
            output_root / "artifacts" / "10_qa_report.json",
            output_root / "artifacts" / "10_qa_samples.json",
            output_root / "clusters" / "assignments.json",
            output_root / "dataset" / "metadata.jsonl",
            output_root / "artifacts" / ".checkpoints" / "01_video_manifest.done",
            output_root / "artifacts" / ".checkpoints" / "02_audio_extracted.done",
            output_root / "artifacts" / ".checkpoints" / "03_poses_extracted.done",
            output_root / "artifacts" / ".checkpoints" / "05_segmented.done",
            output_root / "artifacts" / ".checkpoints" / "06_motion_features.done",
            output_root / "artifacts" / ".checkpoints" / "07_audio_features.done",
            output_root / "artifacts" / ".checkpoints" / "08_assembled.done",
            output_root / "artifacts" / ".checkpoints" / "09_clustered.done",
            output_root / "artifacts" / ".checkpoints" / "10_qa.done",
        ]
        for path in expected_paths:
            assert path.exists(), f"Missing expected artifact: {path}"

        alignment_issues = cli._run_alignment_checks(load_config(config_path), output_root)
        assert alignment_issues == {}

        metadata_path = output_root / "dataset" / "metadata.jsonl"
        lines = [
            orjson.loads(line) for line in metadata_path.read_bytes().splitlines() if line.strip()
        ]
        assert lines

        for line in lines:
            assert DatasetRecord.model_fields.keys() <= line.keys()

        records = _load_records(metadata_path)
        for record in records:
            assert record.motion_features is not None
            assert record.audio_features is not None
            assert record.cluster_id is not None
            assert record.split is not None
            assert record.segment_text_summary
            assert record.cluster_text_summary

    def test_run_all_assigns_video_level_splits_without_leakage(
        self,
        tmp_path: Path,
        synthetic_multi_video_root: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _, output_root = _run_pipeline(tmp_path, synthetic_multi_video_root, monkeypatch)

        records = _load_records(output_root / "dataset" / "metadata.jsonl")
        assert records

        video_splits: dict[str, set[str]] = {}
        for record in records:
            video_splits.setdefault(record.video_id, set()).add(record.split or "unassigned")

        for video_id, splits in video_splits.items():
            assert len(splits) == 1, f"video {video_id} leaked across splits: {splits}"

    def test_qa_report_flags_corrupted_segment_shapes(
        self,
        tmp_path: Path,
        synthetic_video_root: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _, output_root = _run_pipeline(tmp_path, synthetic_video_root, monkeypatch)

        records = _load_records(output_root / "dataset" / "metadata.jsonl")
        bad_record = records[0]
        np.save(bad_record.pose_norm_path, np.zeros((30, 10, 2), dtype=np.float32))

        report = run_stage_10(PipelineConfig(), records, output_root, force=True)

        assert report["n_invalid"] >= 1
        assert bad_record.segment_id in report["shape_mismatch_segment_ids"]
        assert any(
            item["segment_id"] == bad_record.segment_id
            and any("shape:" in error for error in item["errors"])
            for item in report["invalid_records"]
        )


class TestFailurePaths:
    def test_corrupt_video_is_rejected(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        video_root.mkdir(parents=True, exist_ok=True)
        (video_root / "broken.mp4").write_bytes(b"not-a-real-video")

        output_root = tmp_path / "output"
        manifest = run_stage_01(PipelineConfig(), video_root, output_root)

        assert manifest == []

    def test_video_without_audio_is_rejected(self, tmp_path: Path) -> None:
        video_root = tmp_path / "videos"
        _write_synthetic_video(video_root / "silent.mp4", with_audio=False)

        output_root = tmp_path / "output"
        manifest = run_stage_01(PipelineConfig(), video_root, output_root)

        assert manifest == []

    def test_empty_pose_sequence_skips_video(
        self,
        tmp_path: Path,
        synthetic_video_root: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        output_root = tmp_path / "output"
        manifest = run_stage_01(PipelineConfig(), synthetic_video_root, output_root)
        assert len(manifest) == 1

        def _empty_pose(
            video_path: Path,
            config: object,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            del video_path, config
            return (
                np.zeros((0, 33, 3), dtype=np.float32),
                np.zeros((0, 33), dtype=np.float32),
                np.zeros((0,), dtype=np.float64),
            )

        monkeypatch.setattr(
            "dance_dataset_builder.pipelines.stage_03_pose.extract_pose_sequence",
            _empty_pose,
        )

        pose_index = run_stage_03(PipelineConfig(), manifest, output_root)
        assert pose_index == []

    def test_nan_feature_segment_is_flagged_in_qa(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"

        mel_path = output_root / "features" / "audio" / "seg.npy"
        pose_raw_path = output_root / "poses" / "raw" / "seg.npy"
        pose_norm_path = output_root / "poses" / "normalized" / "seg.npy"
        mel_path.parent.mkdir(parents=True, exist_ok=True)
        pose_raw_path.parent.mkdir(parents=True, exist_ok=True)
        pose_norm_path.parent.mkdir(parents=True, exist_ok=True)

        np.save(mel_path, compute_mel_spectrogram(np.zeros(FIXTURE_SR, dtype=np.float32)))
        np.save(pose_raw_path, np.zeros((30, 33, 3), dtype=np.float32))
        np.save(pose_norm_path, np.zeros((30, 33, 3), dtype=np.float32))

        record = DatasetRecord(
            segment_id="synthetic_10s_seg0000",
            video_id="synthetic_10s",
            time_start=0.0,
            time_end=2.0,
            bpm=120.0,
            beat_timestamps=[0.0, 0.5, 1.0, 1.5],
            mel_path=str(mel_path),
            pose_raw_path=str(pose_raw_path),
            pose_norm_path=str(pose_norm_path),
            motion_features={"mean_speed": float("nan")},
        )

        report = run_stage_10(PipelineConfig(), [record], output_root, force=True)
        assert report["n_invalid"] >= 1
        assert report["n_nan_features"] == 1
        assert any("NaN" in error for item in report["invalid_records"] for error in item["errors"])
