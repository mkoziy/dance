"""Tests for pipelines/stage_05_segment.py — segmentation stage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dance_dataset_builder.config.schema import PipelineConfig, SegmentationConfig
from dance_dataset_builder.domain.models import AudioFeatures, PoseSequence, Segment
from dance_dataset_builder.pipelines.stage_05_segment import (
    _checkpoint_path,
    _index_path,
    run_stage_05,
)

SR = 22050
N_JOINTS = 33


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_audio_features(
    video_id: str = "vid0001",
    bpm: float = 120.0,
    n_beats: int = 16,
    duration: float = 8.0,
    downbeat_timestamps: list[float] | None = None,
    bars_per_phrase: int = 4,
    mel_path: str = "dummy.npy",
) -> AudioFeatures:
    beat_interval = 60.0 / bpm
    beat_timestamps = [i * beat_interval for i in range(n_beats)]
    return AudioFeatures(
        video_id=video_id,
        sample_rate=SR,
        duration=duration,
        bpm=bpm,
        beat_timestamps=beat_timestamps,
        downbeat_timestamps=downbeat_timestamps or [],
        bars_per_phrase=bars_per_phrase,
        mel_path=mel_path,
    )


def make_pose_sequence(
    video_id: str = "vid0001",
    n_frames: int = 240,
    fps: float = 30.0,
    duration: float = 8.0,
    raw_path: str | None = None,
) -> PoseSequence:
    frame_timestamps = [i / fps for i in range(n_frames)]
    return PoseSequence(
        video_id=video_id,
        fps=fps,
        n_frames=n_frames,
        frame_timestamps=frame_timestamps,
        raw_path=raw_path or f"poses/raw/{video_id}.npy",
        norm_path=f"poses/normalized/{video_id}.npy",
    )


def write_pose_array(path: Path, n_frames: int = 240) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    pose = rng.standard_normal((n_frames, N_JOINTS, 3)).astype(np.float32)
    np.save(path, pose)


def write_mel_array(path: Path, duration: float, value: float = -10.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(np.ceil(duration * SR / 512)) + 1
    mel = np.full((n_frames, 128), value, dtype=np.float32)
    np.save(path, mel)


def make_pipeline_config(output_root: Path, **seg_kwargs) -> PipelineConfig:
    seg = SegmentationConfig(**seg_kwargs) if seg_kwargs else SegmentationConfig()
    return PipelineConfig(
        output_root=output_root,
        segmentation=seg,
    )


# ---------------------------------------------------------------------------
# Checkpoint skip logic
# ---------------------------------------------------------------------------


class TestCheckpointSkip:
    def test_skips_when_sentinel_exists(self, tmp_path: Path):
        sentinel = _checkpoint_path(tmp_path)
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.touch()
        # Create an empty index so _load_index returns []
        _index_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
        _index_path(tmp_path).touch()

        config = make_pipeline_config(tmp_path)
        result = run_stage_05(config, [], [], tmp_path)
        assert result == []

    def test_force_reruns_even_when_sentinel_exists(self, tmp_path: Path):
        sentinel = _checkpoint_path(tmp_path)
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.touch()

        config = make_pipeline_config(tmp_path)
        # No audio/pose data, but force=True should still run (returns 0 segments)
        result = run_stage_05(config, [], [], tmp_path, force=True)
        assert isinstance(result, list)

    def test_sentinel_written_after_run(self, tmp_path: Path):
        config = make_pipeline_config(tmp_path)
        run_stage_05(config, [], [], tmp_path)
        assert _checkpoint_path(tmp_path).exists()

    def test_index_written_after_run(self, tmp_path: Path):
        config = make_pipeline_config(tmp_path)
        run_stage_05(config, [], [], tmp_path)
        assert _index_path(tmp_path).exists()


# ---------------------------------------------------------------------------
# Basic segmentation behaviour
# ---------------------------------------------------------------------------


class TestRunStage05Basic:
    def test_returns_list(self, tmp_path: Path):
        config = make_pipeline_config(tmp_path)
        result = run_stage_05(config, [], [], tmp_path)
        assert isinstance(result, list)

    def test_empty_when_no_common_videos(self, tmp_path: Path):
        af = make_audio_features(video_id="vid0001")
        ps = make_pose_sequence(video_id="vid0002")
        config = make_pipeline_config(tmp_path)
        result = run_stage_05(config, [af], [ps], tmp_path)
        assert result == []

    def test_skips_video_when_pose_file_missing(self, tmp_path: Path):
        af = make_audio_features()
        # raw_path points to a non-existent file
        ps = make_pose_sequence(raw_path=str(tmp_path / "missing.npy"))
        config = make_pipeline_config(tmp_path)
        result = run_stage_05(config, [af], [ps], tmp_path)
        assert result == []

    def test_low_mel_energy_rejects_segments(self, tmp_path: Path):
        mel_path = tmp_path / "audio" / "mel" / "vid0001.npy"
        write_mel_array(mel_path, duration=8.0, value=-60.0)
        af = make_audio_features(
            bpm=120.0,
            n_beats=16,
            duration=8.0,
            downbeat_timestamps=[0.0, 2.0, 4.0, 6.0, 8.0],
            mel_path=str(mel_path),
        )
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(raw_path=str(pose_path))
        config = make_pipeline_config(
            tmp_path,
            min_visible_joint_ratio=0.0,
            min_mel_energy_db=-20.0,
        )

        result = run_stage_05(config, [af], [ps], tmp_path)

        assert result == []

    def test_returns_segments_for_valid_video(self, tmp_path: Path):
        mel_path = tmp_path / "audio" / "mel" / "vid0001.npy"
        write_mel_array(mel_path, duration=8.0)
        af = make_audio_features(
            bpm=120.0,
            n_beats=16,
            duration=8.0,
            downbeat_timestamps=[0.0, 2.0, 4.0, 6.0, 8.0],
            mel_path=str(mel_path),
        )
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(raw_path=str(pose_path))
        config = make_pipeline_config(tmp_path, min_visible_joint_ratio=0.0)
        result = run_stage_05(config, [af], [ps], tmp_path)
        assert len(result) > 0

    def test_uses_configured_alignment_tolerance(self, tmp_path: Path):
        mel_path = tmp_path / "audio" / "mel" / "vid0001.npy"
        write_mel_array(mel_path, duration=8.132)
        af = make_audio_features(
            bpm=120.0,
            n_beats=16,
            duration=8.132,
            downbeat_timestamps=[0.0, 2.0, 4.0, 6.0, 8.0],
            mel_path=str(mel_path),
        )
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(raw_path=str(pose_path), duration=8.0)
        config = make_pipeline_config(
            tmp_path,
            min_visible_joint_ratio=0.0,
            alignment_tolerance=0.2,
        )
        result = run_stage_05(config, [af], [ps], tmp_path)
        assert len(result) > 0

    def test_segment_ids_unique(self, tmp_path: Path):
        af = make_audio_features(bpm=120.0, n_beats=16, duration=8.0)
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(raw_path=str(pose_path))
        config = make_pipeline_config(tmp_path)
        result = run_stage_05(config, [af], [ps], tmp_path)
        ids = [seg.id for seg in result]
        assert len(ids) == len(set(ids))

    def test_segment_video_ids_correct(self, tmp_path: Path):
        af = make_audio_features(video_id="myvid", bpm=120.0, n_beats=16, duration=8.0)
        pose_path = tmp_path / "poses" / "raw" / "myvid.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(video_id="myvid", raw_path=str(pose_path))
        config = make_pipeline_config(tmp_path)
        result = run_stage_05(config, [af], [ps], tmp_path)
        assert all(seg.video_id == "myvid" for seg in result)


# ---------------------------------------------------------------------------
# Segment count and timestamp correctness
# ---------------------------------------------------------------------------


class TestRunStage05SegmentCount:
    def test_non_overlapping_produces_correct_count(self, tmp_path: Path):
        mel_path = tmp_path / "audio" / "mel" / "vid0001.npy"
        write_mel_array(mel_path, duration=8.0)
        af = make_audio_features(
            bpm=120.0,
            n_beats=16,
            duration=8.0,
            downbeat_timestamps=[0.0, 2.0, 4.0, 6.0, 8.0],
            bars_per_phrase=2,
            mel_path=str(mel_path),
        )
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(raw_path=str(pose_path))
        config = make_pipeline_config(tmp_path, stride_phrases=1, min_visible_joint_ratio=0.0)
        result = run_stage_05(config, [af], [ps], tmp_path)
        assert len(result) == 2

    def test_sliding_window_produces_more_segments(self, tmp_path: Path):
        mel_path = tmp_path / "audio" / "mel" / "vid0001.npy"
        write_mel_array(mel_path, duration=8.0)
        af = make_audio_features(
            bpm=120.0,
            n_beats=16,
            duration=8.0,
            downbeat_timestamps=[0.0, 2.0, 4.0, 6.0, 8.0],
            bars_per_phrase=2,
            mel_path=str(mel_path),
        )
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(raw_path=str(pose_path))
        config_no_overlap = make_pipeline_config(
            tmp_path, stride_phrases=1, min_visible_joint_ratio=0.0
        )
        result_no_overlap = run_stage_05(config_no_overlap, [af], [ps], tmp_path)

        # Rerun with force=True and a smaller transitional stride.
        config_sliding = make_pipeline_config(
            tmp_path, stride_phrases=2, min_visible_joint_ratio=0.0
        )
        result_sliding = run_stage_05(config_sliding, [af], [ps], tmp_path, force=True)
        assert len(result_sliding) > len(result_no_overlap)

    def test_phrase_segments_start_on_downbeats(self, tmp_path: Path):
        mel_path = tmp_path / "audio" / "mel" / "vid0001.npy"
        write_mel_array(mel_path, duration=16.0)
        af = make_audio_features(
            bpm=120.0,
            n_beats=32,
            duration=16.0,
            downbeat_timestamps=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
            bars_per_phrase=4,
            mel_path=str(mel_path),
        )
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=480)
        ps = make_pose_sequence(raw_path=str(pose_path), n_frames=480, duration=16.0)
        config = make_pipeline_config(tmp_path, stride_phrases=1, min_visible_joint_ratio=0.0)

        result = run_stage_05(config, [af], [ps], tmp_path)

        assert [seg.time_start for seg in result] == pytest.approx([0.0, 8.0])
        assert [seg.beat_start for seg in result] == [0, 16]

    def test_timestamps_increase_monotonically(self, tmp_path: Path):
        af = make_audio_features(bpm=120.0, n_beats=16, duration=8.0)
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(raw_path=str(pose_path))
        config = make_pipeline_config(tmp_path, stride_phrases=1, min_visible_joint_ratio=0.0)
        result = run_stage_05(config, [af], [ps], tmp_path)
        starts = [seg.time_start for seg in result]
        assert starts == sorted(starts)

    def test_time_end_greater_than_time_start(self, tmp_path: Path):
        af = make_audio_features(bpm=120.0, n_beats=16, duration=8.0)
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(raw_path=str(pose_path))
        config = make_pipeline_config(tmp_path, stride_phrases=1, min_visible_joint_ratio=0.0)
        result = run_stage_05(config, [af], [ps], tmp_path)
        for seg in result:
            assert seg.time_end > seg.time_start


# ---------------------------------------------------------------------------
# Output file integrity
# ---------------------------------------------------------------------------


class TestRunStage05Outputs:
    def test_per_video_json_written(self, tmp_path: Path):
        af = make_audio_features(video_id="vid0001", bpm=120.0, n_beats=16, duration=8.0)
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(video_id="vid0001", raw_path=str(pose_path))
        config = make_pipeline_config(tmp_path, min_visible_joint_ratio=0.0)
        run_stage_05(config, [af], [ps], tmp_path)
        vid_json = tmp_path / "segments" / "vid0001.json"
        assert vid_json.exists()

    def test_per_video_json_contains_segments(self, tmp_path: Path):
        af = make_audio_features(video_id="vid0001", bpm=120.0, n_beats=16, duration=8.0)
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(video_id="vid0001", raw_path=str(pose_path))
        config = make_pipeline_config(tmp_path, stride_phrases=1, min_visible_joint_ratio=0.0)
        result = run_stage_05(config, [af], [ps], tmp_path)
        vid_json = tmp_path / "segments" / "vid0001.json"
        records = json.loads(vid_json.read_bytes())
        assert len(records) == len(result)

    def test_index_jsonl_line_count_matches_segments(self, tmp_path: Path):
        af = make_audio_features(video_id="vid0001", bpm=120.0, n_beats=16, duration=8.0)
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(video_id="vid0001", raw_path=str(pose_path))
        config = make_pipeline_config(tmp_path, stride_phrases=1, min_visible_joint_ratio=0.0)
        result = run_stage_05(config, [af], [ps], tmp_path)
        index = _index_path(tmp_path)
        lines = [line for line in index.read_bytes().splitlines() if line.strip()]
        assert len(lines) == len(result)

    def test_index_jsonl_records_are_valid_segments(self, tmp_path: Path):
        af = make_audio_features(video_id="vid0001", bpm=120.0, n_beats=16, duration=8.0)
        pose_path = tmp_path / "poses" / "raw" / "vid0001.npy"
        write_pose_array(pose_path, n_frames=240)
        ps = make_pose_sequence(video_id="vid0001", raw_path=str(pose_path))
        config = make_pipeline_config(tmp_path, stride_phrases=1, min_visible_joint_ratio=0.0)
        run_stage_05(config, [af], [ps], tmp_path)
        import orjson

        index = _index_path(tmp_path)
        for line in index.read_bytes().splitlines():
            if line.strip():
                seg = Segment.model_validate(orjson.loads(line))
                assert seg.video_id == "vid0001"

    def test_multiple_videos_segments_all_written(self, tmp_path: Path):
        audio_index = []
        pose_index = []
        for vid in ("vid0001", "vid0002"):
            mel_path = tmp_path / "audio" / "mel" / f"{vid}.npy"
            write_mel_array(mel_path, duration=8.0)
            af = make_audio_features(
                video_id=vid,
                bpm=120.0,
                n_beats=16,
                duration=8.0,
                downbeat_timestamps=[0.0, 2.0, 4.0, 6.0, 8.0],
                mel_path=str(mel_path),
            )
            pose_path = tmp_path / "poses" / "raw" / f"{vid}.npy"
            write_pose_array(pose_path, n_frames=240)
            ps = make_pose_sequence(video_id=vid, raw_path=str(pose_path))
            audio_index.append(af)
            pose_index.append(ps)

        config = make_pipeline_config(tmp_path, stride_phrases=1, min_visible_joint_ratio=0.0)
        result = run_stage_05(config, audio_index, pose_index, tmp_path)
        assert (tmp_path / "segments" / "vid0001.json").exists()
        assert (tmp_path / "segments" / "vid0002.json").exists()
        # 2 videos × 1 phrase-aligned segment each = 2
        assert len(result) == 2
