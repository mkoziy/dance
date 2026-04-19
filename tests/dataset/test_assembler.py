"""Unit tests for dataset.assembler — save_segment_arrays, assemble_record, validate_record."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dance_dataset_builder.dataset.assembler import (
    assemble_record,
    extract_hip_trajectory,
    save_segment_arrays,
    save_segment_trajectory,
    validate_record,
)
from dance_dataset_builder.domain.models import (
    AbsoluteTrajectory,
    AudioFeatures,
    DatasetRecord,
    PoseSequence,
    Segment,
)
from dance_dataset_builder.segmentation.segmenter import (
    build_alignment_grid_for_video,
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
        mel_path=mel_path,
    )


def make_pose_sequence(
    video_id: str = "vid0001",
    n_frames: int = 240,
    fps: float = 30.0,
    duration: float = 8.0,
) -> PoseSequence:
    frame_timestamps = [i / fps for i in range(n_frames)]
    return PoseSequence(
        video_id=video_id,
        fps=fps,
        n_frames=n_frames,
        frame_timestamps=frame_timestamps,
        raw_path="poses/raw/vid0001.npy",
        norm_path="poses/normalized/vid0001.npy",
    )


def make_segment(
    video_id: str = "vid0001",
    beat_start: int = 0,
    beat_end: int = 8,
    frame_start: int = 0,
    frame_end: int = 60,
    time_start: float = 0.0,
    time_end: float = 4.0,
    bpm: float = 120.0,
    mel_path: str = "",
    pose_raw_path: str = "",
    pose_norm_path: str = "",
) -> Segment:
    beat_interval = 60.0 / bpm
    return Segment(
        id=f"{video_id}_seg0000",
        video_id=video_id,
        beat_start=beat_start,
        beat_end=beat_end,
        time_start=time_start,
        time_end=time_end,
        frame_start=frame_start,
        frame_end=frame_end,
        bpm=bpm,
        beat_timestamps=[i * beat_interval for i in range(beat_start, beat_end)],
        mel_path=mel_path,
        pose_raw_path=pose_raw_path,
        pose_norm_path=pose_norm_path,
    )


def make_full_video_arrays(
    n_frames: int = 240,
    n_mel_frames: int = 346,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    pose_raw = rng.standard_normal((n_frames, N_JOINTS, 3)).astype(np.float32)
    pose_norm = rng.standard_normal((n_frames, N_JOINTS, 3)).astype(np.float32)
    mel = rng.standard_normal((n_mel_frames, N_MEL_BINS)).astype(np.float32)
    return pose_raw, pose_norm, mel


# ---------------------------------------------------------------------------
# save_segment_arrays — shape correctness
# ---------------------------------------------------------------------------


class TestSaveSegmentArrays:
    def test_returns_segment_with_paths_filled(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        seg = make_segment(frame_start=0, frame_end=60, beat_start=0, beat_end=8)
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(seg, grid, pose_raw, pose_norm, mel, tmp_path)

        assert updated.pose_raw_path != ""
        assert updated.pose_norm_path != ""
        assert updated.mel_path != ""

    def test_pose_raw_shape(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        seg = make_segment(frame_start=0, frame_end=60, beat_start=0, beat_end=8)
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(seg, grid, pose_raw, pose_norm, mel, tmp_path)

        saved = np.load(updated.pose_raw_path)
        assert saved.shape == (60, N_JOINTS, 3)

    def test_pose_norm_shape(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        seg = make_segment(frame_start=0, frame_end=60, beat_start=0, beat_end=8)
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(seg, grid, pose_raw, pose_norm, mel, tmp_path)

        saved = np.load(updated.pose_norm_path)
        assert saved.shape == (60, N_JOINTS, 3)

    def test_mel_shape_has_correct_bins(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        seg = make_segment(frame_start=0, frame_end=60, beat_start=0, beat_end=8)
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(seg, grid, pose_raw, pose_norm, mel, tmp_path)

        saved = np.load(updated.mel_path)
        # Mel should have N_MEL_BINS columns
        assert saved.ndim == 2
        assert saved.shape[1] == N_MEL_BINS

    def test_mel_frames_non_zero(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        seg = make_segment(frame_start=0, frame_end=60, beat_start=0, beat_end=8)
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(seg, grid, pose_raw, pose_norm, mel, tmp_path)

        saved = np.load(updated.mel_path)
        assert saved.shape[0] > 0

    def test_pose_raw_values_match_slice(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        frame_start, frame_end = 30, 90
        seg = make_segment(frame_start=frame_start, frame_end=frame_end, beat_start=4, beat_end=8)
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(seg, grid, pose_raw, pose_norm, mel, tmp_path)

        saved = np.load(updated.pose_raw_path)
        np.testing.assert_array_equal(saved, pose_raw[frame_start:frame_end])

    def test_output_files_created(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        seg = make_segment(frame_start=0, frame_end=60, beat_start=0, beat_end=8)
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(seg, grid, pose_raw, pose_norm, mel, tmp_path)

        assert Path(updated.pose_raw_path).exists()
        assert Path(updated.pose_norm_path).exists()
        assert Path(updated.mel_path).exists()

    def test_segment_id_in_paths(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        seg = make_segment(frame_start=0, frame_end=60, beat_start=0, beat_end=8)
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(seg, grid, pose_raw, pose_norm, mel, tmp_path)

        assert seg.id in updated.pose_raw_path
        assert seg.id in updated.pose_norm_path
        assert seg.id in updated.mel_path

    def test_second_segment_different_slice(self, tmp_path: Path):
        # Second 8-beat segment (frames 60..120 at 120 BPM / 30 fps)
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        seg1 = make_segment(frame_start=0, frame_end=60, beat_start=0, beat_end=8)
        seg2 = Segment(
            id="vid0001_seg0001",
            video_id="vid0001",
            beat_start=8,
            beat_end=16,
            time_start=4.0,
            time_end=8.0,
            frame_start=120,
            frame_end=240,
            bpm=120.0,
            beat_timestamps=[4.0 + i * 0.5 for i in range(8)],
            mel_path="",
            pose_raw_path="",
            pose_norm_path="",
        )
        pose_raw, pose_norm, mel = make_full_video_arrays()

        u1 = save_segment_arrays(seg1, grid, pose_raw, pose_norm, mel, tmp_path)
        u2 = save_segment_arrays(seg2, grid, pose_raw, pose_norm, mel, tmp_path)

        p1 = np.load(u1.pose_raw_path)
        p2 = np.load(u2.pose_raw_path)
        # Slices from different frame ranges must differ
        assert not np.array_equal(p1, p2)


# ---------------------------------------------------------------------------
# save_segment_arrays — trajectory integration via pose_sequence
# ---------------------------------------------------------------------------


class TestSaveSegmentArraysTrajectoryIntegration:
    def test_without_pose_sequence_no_trajectory_path(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        seg = make_segment(frame_start=0, frame_end=60, beat_start=0, beat_end=8)
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(seg, grid, pose_raw, pose_norm, mel, tmp_path)

        assert updated.trajectory_path is None

    def test_with_pose_sequence_sets_trajectory_path(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence()
        grid = build_alignment_grid_for_video(af, ps)
        seg = make_segment(frame_start=0, frame_end=60, beat_start=0, beat_end=8)
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(
            seg, grid, pose_raw, pose_norm, mel, tmp_path, pose_sequence=ps
        )

        assert updated.trajectory_path is not None
        assert Path(updated.trajectory_path).exists()

    def test_trajectory_timestamps_aligned_to_segment_frame_range(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence(fps=30.0, n_frames=240)
        grid = build_alignment_grid_for_video(af, ps)
        frame_start, frame_end = 60, 120
        seg = make_segment(
            frame_start=frame_start, frame_end=frame_end, beat_start=4, beat_end=8
        )
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(
            seg, grid, pose_raw, pose_norm, mel, tmp_path, pose_sequence=ps
        )

        traj = AbsoluteTrajectory.model_from_json_bytes(
            Path(updated.trajectory_path).read_bytes()
        )
        expected_ts = ps.frame_timestamps[frame_start:frame_end]
        assert traj.timestamps == pytest.approx(expected_ts, abs=1e-9)
        assert len(traj.hip_midpoints_xyz) == frame_end - frame_start

    def test_trajectory_hip_values_match_raw_pose_slice(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence(fps=30.0, n_frames=240)
        grid = build_alignment_grid_for_video(af, ps)
        frame_start, frame_end = 30, 90
        seg = make_segment(
            frame_start=frame_start, frame_end=frame_end, beat_start=2, beat_end=6
        )
        rng = np.random.default_rng(42)
        pose_raw = rng.standard_normal((240, N_JOINTS, 3)).astype(np.float32)
        pose_norm = rng.standard_normal((240, N_JOINTS, 3)).astype(np.float32)
        mel = rng.standard_normal((346, N_MEL_BINS)).astype(np.float32)

        updated = save_segment_arrays(
            seg, grid, pose_raw, pose_norm, mel, tmp_path, pose_sequence=ps
        )

        traj = AbsoluteTrajectory.model_from_json_bytes(
            Path(updated.trajectory_path).read_bytes()
        )
        slice_ = pose_raw[frame_start:frame_end]
        for i, pt in enumerate(traj.hip_midpoints_xyz):
            expected = 0.5 * (slice_[i, 23, :] + slice_[i, 24, :])
            assert pt == pytest.approx(expected.tolist(), abs=1e-5)

    def test_dropout_frames_all_zeros_produce_zero_trajectory(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence(fps=30.0, n_frames=240)
        grid = build_alignment_grid_for_video(af, ps)
        seg = make_segment(frame_start=0, frame_end=60, beat_start=0, beat_end=8)
        # All-zero pose simulates detector dropout frames
        pose_raw = np.zeros((240, N_JOINTS, 3), dtype=np.float32)
        pose_norm = np.zeros((240, N_JOINTS, 3), dtype=np.float32)
        mel = np.zeros((346, N_MEL_BINS), dtype=np.float32)

        updated = save_segment_arrays(
            seg, grid, pose_raw, pose_norm, mel, tmp_path, pose_sequence=ps
        )

        traj = AbsoluteTrajectory.model_from_json_bytes(
            Path(updated.trajectory_path).read_bytes()
        )
        for pt in traj.hip_midpoints_xyz:
            assert pt == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)

    def test_trajectory_length_matches_frame_range(self, tmp_path: Path):
        af = make_audio_features()
        ps = make_pose_sequence(fps=30.0, n_frames=240)
        grid = build_alignment_grid_for_video(af, ps)
        frame_start, frame_end = 10, 45
        seg = make_segment(frame_start=frame_start, frame_end=frame_end, beat_start=1, beat_end=5)
        pose_raw, pose_norm, mel = make_full_video_arrays()

        updated = save_segment_arrays(
            seg, grid, pose_raw, pose_norm, mel, tmp_path, pose_sequence=ps
        )

        traj = AbsoluteTrajectory.model_from_json_bytes(
            Path(updated.trajectory_path).read_bytes()
        )
        assert len(traj.timestamps) == frame_end - frame_start
        assert len(traj.hip_midpoints_xyz) == frame_end - frame_start


# ---------------------------------------------------------------------------
# extract_hip_trajectory — correctness and edge cases
# ---------------------------------------------------------------------------


class TestExtractHipTrajectory:
    def test_returns_absolute_trajectory(self):
        n = 10
        pose = np.zeros((n, 33, 3), dtype=np.float32)
        ts = [i / 30.0 for i in range(n)]
        traj = extract_hip_trajectory(pose, ts)
        assert isinstance(traj, AbsoluteTrajectory)

    def test_timestamps_preserved(self):
        n = 5
        pose = np.zeros((n, 33, 3), dtype=np.float32)
        ts = [i * 0.05 for i in range(n)]
        traj = extract_hip_trajectory(pose, ts)
        assert traj.timestamps == ts

    def test_hip_midpoint_computed_correctly(self):
        n = 3
        pose = np.zeros((n, 33, 3), dtype=np.float32)
        pose[:, 23, :] = [0.1, 0.2, 0.3]
        pose[:, 24, :] = [0.3, 0.4, 0.5]
        ts = [0.0, 0.033, 0.066]
        traj = extract_hip_trajectory(pose, ts)
        expected = [0.2, 0.3, 0.4]
        assert traj.hip_midpoints_xyz[0] == pytest.approx(expected, abs=1e-5)

    def test_length_matches_frames(self):
        n = 7
        pose = np.random.default_rng(0).standard_normal((n, 33, 3)).astype(np.float32)
        ts = [i / 30.0 for i in range(n)]
        traj = extract_hip_trajectory(pose, ts)
        assert len(traj.timestamps) == n
        assert len(traj.hip_midpoints_xyz) == n

    def test_wrong_pose_shape_raises(self):
        pose = np.zeros((10, 17, 3), dtype=np.float32)
        ts = [i / 30.0 for i in range(10)]
        with pytest.raises(ValueError, match="Expected shape"):
            extract_hip_trajectory(pose, ts)

    def test_timestamp_length_mismatch_raises(self):
        pose = np.zeros((5, 33, 3), dtype=np.float32)
        ts = [0.0, 0.033]  # only 2 timestamps for 5 frames
        with pytest.raises(ValueError, match="frame_timestamps length"):
            extract_hip_trajectory(pose, ts)

    def test_minimal_single_frame(self):
        pose = np.zeros((1, 33, 3), dtype=np.float32)
        pose[0, 23, :] = [0.05, 0.0, 0.0]
        pose[0, 24, :] = [0.15, 0.0, 0.0]
        traj = extract_hip_trajectory(pose, [0.0])
        assert traj.hip_midpoints_xyz[0] == pytest.approx([0.1, 0.0, 0.0], abs=1e-5)

    def test_empty_pose_returns_empty_trajectory(self):
        pose = np.zeros((0, 33, 3), dtype=np.float32)
        traj = extract_hip_trajectory(pose, [])
        assert traj.timestamps == []
        assert traj.hip_midpoints_xyz == []


# ---------------------------------------------------------------------------
# save_segment_trajectory — file persistence
# ---------------------------------------------------------------------------


class TestSaveSegmentTrajectory:
    def _make_pose_and_timestamps(self, n: int = 30) -> tuple[np.ndarray, list[float]]:
        rng = np.random.default_rng(1)
        pose = rng.standard_normal((n, 33, 3)).astype(np.float32)
        ts = [i / 30.0 for i in range(n)]
        return pose, ts

    def test_returns_segment_with_trajectory_path(self, tmp_path: Path):
        seg = make_segment()
        pose, ts = self._make_pose_and_timestamps()
        updated = save_segment_trajectory(seg, pose, ts, tmp_path)
        assert updated.trajectory_path is not None
        assert updated.trajectory_path != ""

    def test_trajectory_file_created(self, tmp_path: Path):
        seg = make_segment()
        pose, ts = self._make_pose_and_timestamps()
        updated = save_segment_trajectory(seg, pose, ts, tmp_path)
        assert Path(updated.trajectory_path).exists()

    def test_trajectory_file_is_valid_json(self, tmp_path: Path):
        seg = make_segment()
        pose, ts = self._make_pose_and_timestamps(n=5)
        updated = save_segment_trajectory(seg, pose, ts, tmp_path)
        traj = AbsoluteTrajectory.model_from_json_bytes(
            Path(updated.trajectory_path).read_bytes()
        )
        assert len(traj.timestamps) == 5
        assert len(traj.hip_midpoints_xyz) == 5

    def test_segment_id_in_trajectory_path(self, tmp_path: Path):
        seg = make_segment()
        pose, ts = self._make_pose_and_timestamps()
        updated = save_segment_trajectory(seg, pose, ts, tmp_path)
        assert seg.id in updated.trajectory_path

    def test_trajectory_values_match_hip_midpoints(self, tmp_path: Path):
        seg = make_segment()
        n = 4
        pose = np.zeros((n, 33, 3), dtype=np.float32)
        pose[:, 23, :] = [0.1, 0.0, 0.0]
        pose[:, 24, :] = [0.3, 0.0, 0.0]
        ts = [i / 30.0 for i in range(n)]
        updated = save_segment_trajectory(seg, pose, ts, tmp_path)
        traj = AbsoluteTrajectory.model_from_json_bytes(
            Path(updated.trajectory_path).read_bytes()
        )
        for pt in traj.hip_midpoints_xyz:
            assert pt == pytest.approx([0.2, 0.0, 0.0], abs=1e-5)

    def test_empty_slice_produces_empty_trajectory(self, tmp_path: Path):
        seg = make_segment()
        pose = np.zeros((0, 33, 3), dtype=np.float32)
        updated = save_segment_trajectory(seg, pose, [], tmp_path)
        traj = AbsoluteTrajectory.model_from_json_bytes(
            Path(updated.trajectory_path).read_bytes()
        )
        assert traj.timestamps == []
        assert traj.hip_midpoints_xyz == []


# ---------------------------------------------------------------------------
# assemble_record — field mapping
# ---------------------------------------------------------------------------


class TestAssembleRecord:
    def _make_full_segment(self) -> Segment:
        return make_segment(
            mel_path="features/audio/seg.npy",
            pose_raw_path="poses/raw/seg.npy",
            pose_norm_path="poses/normalized/seg.npy",
        )

    def test_returns_dataset_record(self):
        seg = self._make_full_segment()
        af = make_audio_features()
        ps = make_pose_sequence()
        record = assemble_record(seg, af, ps)
        assert isinstance(record, DatasetRecord)

    def test_segment_id_mapped(self):
        seg = self._make_full_segment()
        af = make_audio_features()
        ps = make_pose_sequence()
        record = assemble_record(seg, af, ps)
        assert record.segment_id == seg.id

    def test_video_id_mapped(self):
        seg = self._make_full_segment()
        af = make_audio_features(video_id="myvid")
        ps = make_pose_sequence(video_id="myvid")
        seg2 = seg.model_copy(update={"video_id": "myvid"})
        record = assemble_record(seg2, af, ps)
        assert record.video_id == "myvid"

    def test_time_fields_mapped(self):
        seg = self._make_full_segment()
        af = make_audio_features()
        ps = make_pose_sequence()
        record = assemble_record(seg, af, ps)
        assert record.time_start == seg.time_start
        assert record.time_end == seg.time_end

    def test_bpm_mapped(self):
        seg = self._make_full_segment()
        af = make_audio_features(bpm=130.0)
        ps = make_pose_sequence()
        record = assemble_record(seg, af, ps)
        assert record.bpm == pytest.approx(seg.bpm)

    def test_beat_timestamps_mapped(self):
        seg = self._make_full_segment()
        af = make_audio_features()
        ps = make_pose_sequence()
        record = assemble_record(seg, af, ps)
        assert record.beat_timestamps == seg.beat_timestamps

    def test_mel_path_mapped(self):
        seg = self._make_full_segment()
        af = make_audio_features()
        ps = make_pose_sequence()
        record = assemble_record(seg, af, ps)
        assert record.mel_path == seg.mel_path

    def test_pose_paths_mapped(self):
        seg = self._make_full_segment()
        af = make_audio_features()
        ps = make_pose_sequence()
        record = assemble_record(seg, af, ps)
        assert record.pose_raw_path == seg.pose_raw_path
        assert record.pose_norm_path == seg.pose_norm_path

    def test_optional_fields_none_by_default(self):
        seg = self._make_full_segment()
        af = make_audio_features()
        ps = make_pose_sequence()
        record = assemble_record(seg, af, ps)
        assert record.motion_features is None
        assert record.audio_features is None
        assert record.cluster_id is None
        assert record.split is None
        assert record.qa is None
        assert record.trajectory_path is None

    def test_trajectory_path_propagated(self):
        seg = self._make_full_segment().model_copy(
            update={"trajectory_path": "trajectories/seg.json"}
        )
        af = make_audio_features()
        ps = make_pose_sequence()
        record = assemble_record(seg, af, ps)
        assert record.trajectory_path == "trajectories/seg.json"


# ---------------------------------------------------------------------------
# validate_record — failure conditions
# ---------------------------------------------------------------------------


def make_valid_record(**overrides) -> DatasetRecord:
    base = {
        "segment_id": "vid0001_seg0000",
        "video_id": "vid0001",
        "time_start": 0.0,
        "time_end": 4.0,
        "bpm": 120.0,
        "beat_timestamps": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        "mel_path": "features/audio/seg.npy",
        "pose_raw_path": "poses/raw/seg.npy",
        "pose_norm_path": "poses/normalized/seg.npy",
    }
    base.update(overrides)
    return DatasetRecord(**base)


class TestValidateRecord:
    def test_valid_record_returns_no_errors(self):
        record = make_valid_record()
        assert validate_record(record) == []

    def test_empty_mel_path_fails(self):
        record = make_valid_record(mel_path="")
        errors = validate_record(record)
        assert any("mel_path" in e for e in errors)

    def test_empty_pose_raw_path_fails(self):
        record = make_valid_record(pose_raw_path="")
        errors = validate_record(record)
        assert any("pose_raw_path" in e for e in errors)

    def test_empty_pose_norm_path_fails(self):
        record = make_valid_record(pose_norm_path="")
        errors = validate_record(record)
        assert any("pose_norm_path" in e for e in errors)

    def test_time_end_equal_to_start_fails(self):
        record = make_valid_record(time_start=2.0, time_end=2.0)
        errors = validate_record(record)
        assert any("time_end" in e for e in errors)

    def test_time_end_less_than_start_fails(self):
        record = make_valid_record(time_start=5.0, time_end=3.0)
        errors = validate_record(record)
        assert any("time_end" in e for e in errors)

    def test_zero_bpm_fails(self):
        record = make_valid_record(bpm=0.0)
        errors = validate_record(record)
        assert any("bpm" in e for e in errors)

    def test_negative_bpm_fails(self):
        record = make_valid_record(bpm=-120.0)
        errors = validate_record(record)
        assert any("bpm" in e for e in errors)

    def test_empty_beat_timestamps_fails(self):
        record = make_valid_record(beat_timestamps=[])
        errors = validate_record(record)
        assert any("beat_timestamps" in e for e in errors)

    def test_nan_in_motion_features_fails(self):
        record = make_valid_record(motion_features={"speed": float("nan"), "energy": 1.0})
        errors = validate_record(record)
        assert any("motion_features" in e and "NaN" in e for e in errors)

    def test_nan_in_audio_features_fails(self):
        record = make_valid_record(audio_features={"rms": float("nan")})
        errors = validate_record(record)
        assert any("audio_features" in e and "NaN" in e for e in errors)

    def test_non_nan_motion_features_pass(self):
        record = make_valid_record(motion_features={"speed": 1.5, "energy": 0.3})
        assert validate_record(record) == []

    def test_none_features_pass(self):
        record = make_valid_record(motion_features=None, audio_features=None)
        assert validate_record(record) == []
