"""Tests for pipelines/stage_03_pose.py — pose extraction stage."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import PoseSequence, VideoMetadata
from dance_dataset_builder.pipelines.stage_03_pose import (
    _checkpoint_path,
    _quality_index_path,
    process_video_pose,
    run_stage_03,
)

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
SAMPLE_VIDEO = FIXTURES_DIR / "sample_10s.mp4"

_DEFAULT_MODEL = Path.home() / ".cache" / "mediapipe" / "pose_landmarker_lite.task"

_N_FRAMES = 10
_N_LANDMARKS = 33


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_video_meta(path: Path, video_id: str = "vid0001") -> VideoMetadata:
    return VideoMetadata(
        id=video_id,
        path=str(path),
        duration=10.0,
        width=640,
        height=480,
        fps=30.0,
        codec="h264",
        has_audio=True,
    )


def _make_pose_sequence(video_id: str = "vid0001", output_root: Path | None = None) -> PoseSequence:
    raw = "/tmp/raw.npy" if output_root is None else str(output_root / f"poses/raw/{video_id}.npy")
    norm = "/tmp/norm.npy" if output_root is None else str(output_root / f"poses/normalized/{video_id}.npy")
    return PoseSequence(
        video_id=video_id,
        fps=30.0,
        n_frames=_N_FRAMES,
        frame_timestamps=[i / 30.0 for i in range(_N_FRAMES)],
        raw_path=raw,
        norm_path=norm,
    )


def _fake_extract(video_path: Path, config: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kp = np.random.randn(_N_FRAMES, _N_LANDMARKS, 3).astype(np.float32)
    # Give hips and shoulders non-zero positions for normalization
    kp[:, 23] = [0.1, 0.0, 0.0]  # left hip
    kp[:, 24] = [-0.1, 0.0, 0.0]  # right hip
    kp[:, 11] = [0.1, 1.0, 0.0]  # left shoulder
    kp[:, 12] = [-0.1, 1.0, 0.0]  # right shoulder
    conf = np.ones((_N_FRAMES, _N_LANDMARKS), dtype=np.float32) * 0.8
    ts = np.linspace(0.0, 1.0, _N_FRAMES)
    return kp, conf, ts


# ---------------------------------------------------------------------------
# Unit tests — checkpoint behaviour
# ---------------------------------------------------------------------------


class TestRunStage03Checkpoints:
    def test_skips_when_checkpoint_exists(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        sentinel = _checkpoint_path(output_root)
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.touch()

        # Write a minimal pose index
        index_path = output_root / "artifacts" / "03_pose_index.jsonl"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        ps = _make_pose_sequence()
        index_path.write_bytes(ps.model_dump_json_bytes() + b"\n")

        with patch(
            "dance_dataset_builder.pipelines.stage_03_pose.process_video_pose"
        ) as mock_proc:
            result = run_stage_03(
                PipelineConfig(),
                [_make_video_meta(tmp_path / "v.mp4")],
                output_root,
            )
            mock_proc.assert_not_called()

        assert len(result) == 1

    def test_force_reruns_despite_checkpoint(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        sentinel = _checkpoint_path(output_root)
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.touch()

        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        with patch(
            "dance_dataset_builder.pipelines.stage_03_pose.process_video_pose",
            return_value=None,
        ) as mock_proc:
            run_stage_03(PipelineConfig(), [meta], output_root, force=True)
            mock_proc.assert_called_once()

    def test_writes_checkpoint_sentinel(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        with patch(
            "dance_dataset_builder.pipelines.stage_03_pose.process_video_pose",
            return_value=None,
        ):
            run_stage_03(PipelineConfig(), [meta], output_root)

        assert _checkpoint_path(output_root).exists()

    def test_writes_quality_index(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        # Fake a successful process_video_pose that writes real npy files
        ps = _make_pose_sequence(output_root=output_root)
        (output_root / "poses" / "raw").mkdir(parents=True, exist_ok=True)
        (output_root / "poses" / "normalized").mkdir(parents=True, exist_ok=True)
        np.save(ps.raw_path, np.zeros((_N_FRAMES, _N_LANDMARKS, 3), dtype=np.float32))
        np.save(ps.norm_path, np.zeros((_N_FRAMES, _N_LANDMARKS, 3), dtype=np.float32))

        with patch(
            "dance_dataset_builder.pipelines.stage_03_pose.process_video_pose",
            return_value=ps,
        ):
            run_stage_03(PipelineConfig(), [meta], output_root)

        assert _quality_index_path(output_root).exists()

    def test_failed_extraction_skipped_not_fatal(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        with patch(
            "dance_dataset_builder.pipelines.stage_03_pose.process_video_pose",
            return_value=None,
        ):
            result = run_stage_03(PipelineConfig(), [meta], output_root)

        assert result == []
        assert _checkpoint_path(output_root).exists()

    def test_empty_manifest_produces_empty_index(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        result = run_stage_03(PipelineConfig(), [], output_root)
        assert result == []
        assert _checkpoint_path(output_root).exists()


# ---------------------------------------------------------------------------
# Unit tests — process_video_pose
# ---------------------------------------------------------------------------


class TestProcessVideoPose:
    def test_writes_npy_files(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        with patch(
            "dance_dataset_builder.pipelines.stage_03_pose.extract_pose_sequence",
            side_effect=_fake_extract,
        ):
            ps = process_video_pose(meta, PipelineConfig(), output_root)

        assert ps is not None
        assert Path(ps.raw_path).exists()
        assert Path(ps.norm_path).exists()

    def test_output_shapes(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        with patch(
            "dance_dataset_builder.pipelines.stage_03_pose.extract_pose_sequence",
            side_effect=_fake_extract,
        ):
            ps = process_video_pose(meta, PipelineConfig(), output_root)

        assert ps is not None
        raw = np.load(ps.raw_path)
        norm = np.load(ps.norm_path)
        assert raw.shape == (_N_FRAMES, _N_LANDMARKS, 3)
        assert norm.shape == (_N_FRAMES, _N_LANDMARKS, 3)

    def test_extraction_failure_returns_none(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        with patch(
            "dance_dataset_builder.pipelines.stage_03_pose.extract_pose_sequence",
            side_effect=RuntimeError("boom"),
        ):
            ps = process_video_pose(meta, PipelineConfig(), output_root)

        assert ps is None

    def test_empty_pose_returns_none(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        def _empty_extract(*_a: object, **_kw: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return (
                np.zeros((0, 33, 3), dtype=np.float32),
                np.zeros((0, 33), dtype=np.float32),
                np.zeros(0, dtype=np.float64),
            )

        with patch(
            "dance_dataset_builder.pipelines.stage_03_pose.extract_pose_sequence",
            side_effect=_empty_extract,
        ):
            ps = process_video_pose(meta, PipelineConfig(), output_root)

        assert ps is None

    def test_pose_sequence_fields(self, tmp_path: Path) -> None:
        output_root = tmp_path / "output"
        vpath = tmp_path / "v.mp4"
        vpath.touch()
        meta = _make_video_meta(vpath)

        with patch(
            "dance_dataset_builder.pipelines.stage_03_pose.extract_pose_sequence",
            side_effect=_fake_extract,
        ):
            ps = process_video_pose(meta, PipelineConfig(), output_root)

        assert ps is not None
        assert ps.video_id == "vid0001"
        assert ps.n_frames == _N_FRAMES
        assert len(ps.frame_timestamps) == _N_FRAMES
        assert ps.fps == 30.0


# ---------------------------------------------------------------------------
# Integration test — real fixture video
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not SAMPLE_VIDEO.exists() or not _DEFAULT_MODEL.exists(),
    reason="fixture video or pose model not present",
)
class TestStage03Integration:
    def test_extracts_pose_from_fixture(self, tmp_path: Path) -> None:
        from dance_dataset_builder.pipelines.stage_01_ingest import run_stage_01

        output_root = tmp_path / "output"
        config = PipelineConfig()

        manifest = run_stage_01(config, SAMPLE_VIDEO.parent, output_root, force=True)
        sample_manifest = [m for m in manifest if m.id == "sample_10s"]
        assert sample_manifest, "sample_10s not found in manifest"

        results = run_stage_03(config, sample_manifest, output_root)

        assert len(results) == 1
        ps = results[0]
        assert ps.video_id == "sample_10s"
        assert ps.n_frames > 0

        raw = np.load(ps.raw_path)
        norm = np.load(ps.norm_path)
        assert raw.ndim == 3
        assert raw.shape[1] == 33
        assert raw.shape[2] == 3
        assert norm.shape == raw.shape

        assert _checkpoint_path(output_root).exists()
        assert _quality_index_path(output_root).exists()
