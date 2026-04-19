"""Tests for pipelines/stage_08_assemble.py — dataset assembly stage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import orjson

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import (
    AudioFeatures,
    DatasetRecord,
    PoseSequence,
)
from dance_dataset_builder.pipelines.stage_05_segment import run_stage_05
from dance_dataset_builder.pipelines.stage_08_assemble import (
    _checkpoint_path,
    _metadata_path,
    run_stage_08,
)

SR = 22050
HOP = 512
N_JOINTS = 33
N_MEL_BINS = 128


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_audio_features(
    video_id: str = "vid0001",
    bpm: float = 120.0,
    n_beats: int = 16,
    duration: float = 8.0,
    mel_path: str | None = None,
) -> AudioFeatures:
    beat_interval = 60.0 / bpm
    beat_timestamps = [i * beat_interval for i in range(n_beats)]
    return AudioFeatures(
        video_id=video_id,
        sample_rate=SR,
        duration=duration,
        bpm=bpm,
        beat_timestamps=beat_timestamps,
        mel_path=mel_path or f"audio/{video_id}.npy",
    )


def make_pose_sequence(
    video_id: str = "vid0001",
    n_frames: int = 240,
    fps: float = 30.0,
    duration: float = 8.0,
    raw_path: str | None = None,
    norm_path: str | None = None,
) -> PoseSequence:
    frame_timestamps = [i / fps for i in range(n_frames)]
    return PoseSequence(
        video_id=video_id,
        fps=fps,
        n_frames=n_frames,
        frame_timestamps=frame_timestamps,
        raw_path=raw_path or f"poses/raw/{video_id}.npy",
        norm_path=norm_path or f"poses/normalized/{video_id}.npy",
    )


def write_pose_array(path: Path, n_frames: int = 240) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    pose = rng.standard_normal((n_frames, N_JOINTS, 3)).astype(np.float32)
    np.save(path, pose)


def write_mel_array(path: Path, duration: float = 8.0, hop: int = HOP, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_mel = int(np.ceil(duration / (hop / sr))) + 1
    rng = np.random.default_rng(7)
    mel = rng.standard_normal((n_mel, N_MEL_BINS)).astype(np.float32)
    np.save(path, mel)


def make_pipeline_config(output_root: Path) -> PipelineConfig:
    from dance_dataset_builder.config.schema import SegmentationConfig

    seg = SegmentationConfig(
        phrase_detection_fallback_bars=4,
        stride_phrases=1,
        min_visible_joint_ratio=0.0,
    )
    return PipelineConfig(output_root=output_root, segmentation=seg)


def setup_video_files(
    tmp_path: Path,
    video_id: str = "vid0001",
    n_frames: int = 240,
    duration: float = 8.0,
) -> tuple[AudioFeatures, PoseSequence]:
    """Write pose (raw + norm) and mel arrays; return AudioFeatures and PoseSequence."""
    raw_path = tmp_path / "poses" / "raw" / f"{video_id}.npy"
    norm_path = tmp_path / "poses" / "normalized" / f"{video_id}.npy"
    mel_path = tmp_path / "audio" / f"{video_id}.npy"

    write_pose_array(raw_path, n_frames=n_frames)
    write_pose_array(norm_path, n_frames=n_frames)
    write_mel_array(mel_path, duration=duration)

    af = make_audio_features(
        video_id=video_id,
        duration=duration,
        mel_path=str(mel_path),
    )
    ps = make_pose_sequence(
        video_id=video_id,
        n_frames=n_frames,
        raw_path=str(raw_path),
        norm_path=str(norm_path),
    )
    return af, ps


# ---------------------------------------------------------------------------
# Checkpoint skip logic
# ---------------------------------------------------------------------------


class TestCheckpointSkip:
    def test_skips_when_sentinel_exists(self, tmp_path: Path):
        sentinel = _checkpoint_path(tmp_path)
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.touch()
        metadata = _metadata_path(tmp_path)
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.touch()

        config = make_pipeline_config(tmp_path)
        result = run_stage_08(config, [], [], [], tmp_path)
        assert result == []

    def test_force_reruns_even_when_sentinel_exists(self, tmp_path: Path):
        sentinel = _checkpoint_path(tmp_path)
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.touch()

        config = make_pipeline_config(tmp_path)
        result = run_stage_08(config, [], [], [], tmp_path, force=True)
        assert isinstance(result, list)

    def test_sentinel_written_after_run(self, tmp_path: Path):
        config = make_pipeline_config(tmp_path)
        run_stage_08(config, [], [], [], tmp_path)
        assert _checkpoint_path(tmp_path).exists()

    def test_metadata_written_after_run(self, tmp_path: Path):
        config = make_pipeline_config(tmp_path)
        run_stage_08(config, [], [], [], tmp_path)
        assert _metadata_path(tmp_path).exists()


# ---------------------------------------------------------------------------
# Basic behaviour
# ---------------------------------------------------------------------------


class TestRunStage08Basic:
    def test_returns_list(self, tmp_path: Path):
        config = make_pipeline_config(tmp_path)
        result = run_stage_08(config, [], [], [], tmp_path)
        assert isinstance(result, list)

    def test_empty_when_no_segments(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        config = make_pipeline_config(tmp_path)
        result = run_stage_08(config, [], [af], [ps], tmp_path)
        assert result == []

    def test_skips_segment_when_audio_missing_from_index(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        # Pass pose index but no audio index
        result = run_stage_08(config, segs, [], [ps], tmp_path, force=True)
        assert result == []

    def test_skips_segment_when_mel_file_missing(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        # Point mel_path to non-existent file
        af_bad = af.model_copy(update={"mel_path": str(tmp_path / "missing.npy")})
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        result = run_stage_08(config, segs, [af_bad], [ps], tmp_path, force=True)
        assert result == []

    def test_skips_segment_when_pose_file_missing(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        ps_bad = ps.model_copy(update={"raw_path": str(tmp_path / "missing.npy")})
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        result = run_stage_08(config, segs, [af], [ps_bad], tmp_path, force=True)
        assert result == []


# ---------------------------------------------------------------------------
# Output correctness
# ---------------------------------------------------------------------------


class TestRunStage08Outputs:
    def test_returns_dataset_records(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        result = run_stage_08(config, segs, [af], [ps], tmp_path, force=True)

        assert len(result) > 0
        assert all(isinstance(r, DatasetRecord) for r in result)

    def test_record_count_matches_segment_count(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        result = run_stage_08(config, segs, [af], [ps], tmp_path, force=True)

        assert len(result) == len(segs)

    def test_record_video_ids_correct(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path, video_id="myvid")
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        result = run_stage_08(config, segs, [af], [ps], tmp_path, force=True)

        assert all(r.video_id == "myvid" for r in result)

    def test_metadata_jsonl_line_count_matches(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        result = run_stage_08(config, segs, [af], [ps], tmp_path, force=True)

        meta = _metadata_path(tmp_path)
        lines = [line for line in meta.read_bytes().splitlines() if line.strip()]
        assert len(lines) == len(result)

    def test_metadata_jsonl_records_valid(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        run_stage_08(config, segs, [af], [ps], tmp_path, force=True)

        meta = _metadata_path(tmp_path)
        for line in meta.read_bytes().splitlines():
            if line.strip():
                rec = DatasetRecord.model_validate(orjson.loads(line))
                assert rec.video_id == "vid0001"

    def test_per_segment_pose_raw_files_written(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        result = run_stage_08(config, segs, [af], [ps], tmp_path, force=True)

        for rec in result:
            assert Path(rec.pose_raw_path).exists()

    def test_per_segment_pose_norm_files_written(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        result = run_stage_08(config, segs, [af], [ps], tmp_path, force=True)

        for rec in result:
            assert Path(rec.pose_norm_path).exists()

    def test_per_segment_mel_files_written(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        result = run_stage_08(config, segs, [af], [ps], tmp_path, force=True)

        for rec in result:
            assert Path(rec.mel_path).exists()

    def test_pose_raw_slice_shape(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        result = run_stage_08(config, segs, [af], [ps], tmp_path, force=True)

        for rec, seg in zip(result, segs, strict=False):
            arr = np.load(rec.pose_raw_path)
            expected_frames = seg.frame_end - seg.frame_start
            assert arr.shape == (expected_frames, N_JOINTS, 3)

    def test_mel_slice_has_correct_bins(self, tmp_path: Path):
        af, ps = setup_video_files(tmp_path)
        config = make_pipeline_config(tmp_path)

        segs = run_stage_05(config, [af], [ps], tmp_path)
        result = run_stage_08(config, segs, [af], [ps], tmp_path, force=True)

        for rec in result:
            arr = np.load(rec.mel_path)
            assert arr.ndim == 2
            assert arr.shape[1] == N_MEL_BINS

    def test_multiple_videos_all_assembled(self, tmp_path: Path):
        audio_index = []
        pose_index = []
        for vid in ("vid0001", "vid0002"):
            af, ps = setup_video_files(tmp_path, video_id=vid)
            audio_index.append(af)
            pose_index.append(ps)

        config = make_pipeline_config(tmp_path)
        segs = run_stage_05(config, audio_index, pose_index, tmp_path)
        result = run_stage_08(config, segs, audio_index, pose_index, tmp_path, force=True)

        # Phrase-aligned segmentation yields one kept segment per 8-second synthetic video.
        assert len(result) == 2
        video_ids = {r.video_id for r in result}
        assert video_ids == {"vid0001", "vid0002"}
