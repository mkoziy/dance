"""Tests for domain/models.py — construction, validation, serialisation."""

from __future__ import annotations

import orjson
import pytest
from pydantic import ValidationError

from dance_dataset_builder.domain.models import (
    AbsoluteTrajectory,
    AudioFeatures,
    ClusterAssignment,
    DatasetRecord,
    PoseSequence,
    QAMetrics,
    Segment,
    SegmentFeatures,
    VideoMetadata,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_qa() -> QAMetrics:
    return QAMetrics(
        visible_joint_ratio=0.9,
        consecutive_dropout_ratio=0.05,
        avg_confidence=0.85,
        feet_visible=True,
        torso_visible=True,
    )


def make_video_metadata() -> VideoMetadata:
    return VideoMetadata(
        id="vid0001",
        path="/data/videos/vid0001.mp4",
        duration=30.0,
        width=1920,
        height=1080,
        fps=30.0,
        codec="h264",
        has_audio=True,
    )


def make_audio_features() -> AudioFeatures:
    return AudioFeatures(
        video_id="vid0001",
        sample_rate=22050,
        duration=30.0,
        bpm=120.0,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5],
        mel_path="features/audio/vid0001.npy",
    )


def make_pose_sequence() -> PoseSequence:
    return PoseSequence(
        video_id="vid0001",
        fps=30.0,
        n_frames=900,
        frame_timestamps=[i / 30.0 for i in range(900)],
        raw_path="poses/raw/vid0001.npy",
        norm_path="poses/normalized/vid0001.npy",
    )


def make_segment() -> Segment:
    return Segment(
        id="vid0001_seg0000",
        video_id="vid0001",
        beat_start=0,
        beat_end=8,
        time_start=0.0,
        time_end=4.0,
        frame_start=0,
        frame_end=120,
        bpm=120.0,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        mel_path="features/audio/vid0001_seg0000.npy",
        pose_raw_path="poses/raw/vid0001_seg0000.npy",
        pose_norm_path="poses/normalized/vid0001_seg0000.npy",
    )


def make_dataset_record() -> DatasetRecord:
    return DatasetRecord(
        segment_id="vid0001_seg0000",
        video_id="vid0001",
        time_start=0.0,
        time_end=4.0,
        bpm=120.0,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5],
        mel_path="features/audio/vid0001_seg0000.npy",
        pose_raw_path="poses/raw/vid0001_seg0000.npy",
        pose_norm_path="poses/normalized/vid0001_seg0000.npy",
    )


# ---------------------------------------------------------------------------
# Construction tests
# ---------------------------------------------------------------------------


class TestAbsoluteTrajectory:
    def test_construction(self):
        traj = AbsoluteTrajectory(
            timestamps=[0.0, 0.033, 0.066],
            hip_midpoints_xyz=[[0.01, -0.02, 0.0], [0.02, -0.02, 0.0], [0.03, -0.02, 0.0]],
        )
        assert len(traj.timestamps) == 3
        assert traj.hip_midpoints_xyz[0] == [0.01, -0.02, 0.0]

    def test_empty_trajectory(self):
        traj = AbsoluteTrajectory(timestamps=[], hip_midpoints_xyz=[])
        assert traj.timestamps == []
        assert traj.hip_midpoints_xyz == []

    def test_missing_timestamps_raises(self):
        with pytest.raises(ValidationError):
            AbsoluteTrajectory(hip_midpoints_xyz=[[0.0, 0.0, 0.0]])

    def test_missing_hip_midpoints_raises(self):
        with pytest.raises(ValidationError):
            AbsoluteTrajectory(timestamps=[0.0])

    def test_roundtrip(self):
        traj = AbsoluteTrajectory(
            timestamps=[0.0, 0.033],
            hip_midpoints_xyz=[[0.01, -0.02, 0.0], [0.02, -0.02, 0.0]],
        )
        raw = traj.model_dump_json_bytes()
        loaded = AbsoluteTrajectory.model_from_json_bytes(raw)
        assert loaded == traj


class TestQAMetrics:
    def test_construction(self):
        qa = make_qa()
        assert qa.visible_joint_ratio == 0.9
        assert qa.feet_visible is True

    def test_boundary_values(self):
        qa = QAMetrics(
            visible_joint_ratio=0.0,
            consecutive_dropout_ratio=1.0,
            avg_confidence=0.0,
            feet_visible=False,
            torso_visible=False,
        )
        assert qa.visible_joint_ratio == 0.0
        assert qa.consecutive_dropout_ratio == 1.0

    def test_ratio_out_of_range_raises(self):
        with pytest.raises(ValidationError):
            QAMetrics(
                visible_joint_ratio=1.5,
                consecutive_dropout_ratio=0.0,
                avg_confidence=0.5,
                feet_visible=True,
                torso_visible=True,
            )

    def test_negative_ratio_raises(self):
        with pytest.raises(ValidationError):
            QAMetrics(
                visible_joint_ratio=0.5,
                consecutive_dropout_ratio=-0.1,
                avg_confidence=0.5,
                feet_visible=True,
                torso_visible=True,
            )

    def test_missing_required_field_raises(self):
        with pytest.raises(ValidationError):
            QAMetrics(
                visible_joint_ratio=0.9,
                # consecutive_dropout_ratio missing
                avg_confidence=0.5,
                feet_visible=True,
                torso_visible=True,
            )


class TestVideoMetadata:
    def test_construction(self):
        vm = make_video_metadata()
        assert vm.id == "vid0001"
        assert vm.has_audio is True

    def test_missing_field_raises(self):
        with pytest.raises(ValidationError):
            VideoMetadata(
                id="vid0001",
                path="/data/videos/vid0001.mp4",
                # duration missing
                width=1920,
                height=1080,
                fps=30.0,
                codec="h264",
                has_audio=True,
            )

    def test_wrong_type_raises(self):
        with pytest.raises(ValidationError):
            VideoMetadata(
                id="vid0001",
                path="/data/videos/vid0001.mp4",
                duration="not_a_float",
                width=1920,
                height=1080,
                fps=30.0,
                codec="h264",
                has_audio=True,
            )


class TestAudioFeatures:
    def test_construction(self):
        af = make_audio_features()
        assert af.video_id == "vid0001"
        assert af.bpm == 120.0
        assert len(af.beat_timestamps) == 4
        assert af.downbeat_timestamps == []
        assert af.bars_per_phrase == 4

    def test_construction_with_phrase_metadata(self):
        af = make_audio_features().model_copy(
            update={
                "downbeat_timestamps": [0.0, 2.0, 4.0, 6.0],
                "bars_per_phrase": 8,
            }
        )
        assert af.downbeat_timestamps == [0.0, 2.0, 4.0, 6.0]
        assert af.bars_per_phrase == 8

    def test_missing_field_raises(self):
        with pytest.raises(ValidationError):
            AudioFeatures(
                video_id="vid0001",
                sample_rate=22050,
                # duration missing
                bpm=120.0,
                beat_timestamps=[],
                mel_path="features/audio/vid0001.npy",
            )


class TestPoseSequence:
    def test_construction(self):
        ps = make_pose_sequence()
        assert ps.n_frames == 900
        assert len(ps.frame_timestamps) == 900

    def test_missing_field_raises(self):
        with pytest.raises(ValidationError):
            PoseSequence(
                video_id="vid0001",
                fps=30.0,
                # n_frames missing
                frame_timestamps=[0.0],
                raw_path="poses/raw/vid0001.npy",
                norm_path="poses/normalized/vid0001.npy",
            )


class TestSegment:
    def test_construction_minimal(self):
        seg = make_segment()
        assert seg.id == "vid0001_seg0000"
        assert seg.bars_per_phrase is None
        assert seg.cluster_id is None
        assert seg.split is None
        assert seg.qa is None
        assert seg.trajectory_path is None

    def test_trajectory_path_field(self):
        seg = make_segment().model_copy(update={"trajectory_path": "trajectories/seg.json"})
        assert seg.trajectory_path == "trajectories/seg.json"

    def test_construction_full(self):
        seg = make_segment()
        seg2 = seg.model_copy(
            update={
                "cluster_id": 3,
                "split": "train",
                "bars_per_phrase": 4,
                "qa": make_qa(),
                "motion_features": {"speed": 1.2},
                "audio_features": {"bpm": 120.0},
            }
        )
        assert seg2.cluster_id == 3
        assert seg2.split == "train"
        assert seg2.bars_per_phrase == 4
        assert seg2.qa is not None
        assert seg2.motion_features == {"speed": 1.2}

    def test_missing_required_field_raises(self):
        with pytest.raises(ValidationError):
            Segment(
                id="vid0001_seg0000",
                video_id="vid0001",
                beat_start=0,
                beat_end=8,
                time_start=0.0,
                time_end=4.0,
                frame_start=0,
                frame_end=120,
                bpm=120.0,
                beat_timestamps=[],
                # mel_path missing
                pose_raw_path="poses/raw/vid0001_seg0000.npy",
                pose_norm_path="poses/normalized/vid0001_seg0000.npy",
            )


class TestSegmentFeatures:
    def test_construction(self):
        sf = SegmentFeatures(
            segment_id="vid0001_seg0000",
            motion_features={"speed": 1.2, "energy": 0.8},
            audio_features={"onset_density": 4.0},
        )
        assert sf.segment_id == "vid0001_seg0000"
        assert sf.motion_features["speed"] == 1.2

    def test_optional_fields_default_none(self):
        sf = SegmentFeatures(segment_id="vid0001_seg0000")
        assert sf.motion_features is None
        assert sf.audio_features is None


class TestClusterAssignment:
    def test_construction(self):
        ca = ClusterAssignment(
            segment_id="vid0001_seg0000",
            cluster_id=2,
            distance_to_centroid=0.35,
        )
        assert ca.cluster_id == 2

    def test_negative_cluster_id_raises(self):
        with pytest.raises(ValidationError):
            ClusterAssignment(
                segment_id="vid0001_seg0000",
                cluster_id=-1,
                distance_to_centroid=0.35,
            )

    def test_wrong_type_raises(self):
        with pytest.raises(ValidationError):
            ClusterAssignment(
                segment_id="vid0001_seg0000",
                cluster_id="two",
                distance_to_centroid=0.35,
            )


class TestDatasetRecord:
    def test_construction_minimal(self):
        dr = make_dataset_record()
        assert dr.segment_id == "vid0001_seg0000"
        assert dr.cluster_id is None
        assert dr.split is None
        assert dr.trajectory_path is None

    def test_trajectory_path_field(self):
        dr = make_dataset_record().model_copy(update={"trajectory_path": "trajectories/seg.json"})
        assert dr.trajectory_path == "trajectories/seg.json"

    def test_construction_full(self):
        dr = make_dataset_record().model_copy(
            update={
                "cluster_id": 1,
                "split": "val",
                "qa": make_qa(),
                "motion_features": {"energy": 0.7},
                "segment_text_summary": "moderate arm activity",
                "cluster_text_summary": "energetic lateral movement",
            }
        )
        assert dr.split == "val"
        assert dr.segment_text_summary == "moderate arm activity"

    def test_missing_required_field_raises(self):
        with pytest.raises(ValidationError):
            DatasetRecord(
                segment_id="vid0001_seg0000",
                video_id="vid0001",
                time_start=0.0,
                time_end=4.0,
                bpm=120.0,
                beat_timestamps=[],
                # mel_path missing
                pose_raw_path="poses/raw/vid0001_seg0000.npy",
                pose_norm_path="poses/normalized/vid0001_seg0000.npy",
            )


# ---------------------------------------------------------------------------
# Serialisation round-trip tests (orjson)
# ---------------------------------------------------------------------------

class TestOrjsonRoundTrip:
    def _roundtrip(self, model):
        raw = model.model_dump_json_bytes()
        loaded = type(model).model_from_json_bytes(raw)
        assert loaded == model

    def test_qa_metrics_roundtrip(self):
        self._roundtrip(make_qa())

    def test_video_metadata_roundtrip(self):
        self._roundtrip(make_video_metadata())

    def test_audio_features_roundtrip(self):
        self._roundtrip(make_audio_features())

    def test_audio_features_roundtrip_with_phrase_metadata(self):
        af = make_audio_features().model_copy(
            update={
                "downbeat_timestamps": [0.0, 2.0, 4.0],
                "bars_per_phrase": 8,
            }
        )
        self._roundtrip(af)

    def test_pose_sequence_roundtrip(self):
        # PoseSequence has 900 timestamps — just check keys survive
        ps = PoseSequence(
            video_id="vid0001",
            fps=30.0,
            n_frames=3,
            frame_timestamps=[0.0, 0.033, 0.066],
            raw_path="poses/raw/vid0001.npy",
            norm_path="poses/normalized/vid0001.npy",
        )
        self._roundtrip(ps)

    def test_segment_roundtrip(self):
        self._roundtrip(make_segment())

    def test_segment_with_qa_roundtrip(self):
        seg = make_segment().model_copy(update={"qa": make_qa(), "cluster_id": 5, "split": "train"})
        self._roundtrip(seg)

    def test_dataset_record_roundtrip(self):
        self._roundtrip(make_dataset_record())

    def test_cluster_assignment_roundtrip(self):
        ca = ClusterAssignment(
            segment_id="vid0001_seg0000",
            cluster_id=7,
            distance_to_centroid=0.12,
        )
        self._roundtrip(ca)

    def test_raw_orjson_bytes_are_valid_json(self):
        seg = make_segment()
        raw = seg.model_dump_json_bytes()
        parsed = orjson.loads(raw)
        assert parsed["id"] == "vid0001_seg0000"
        assert parsed["beat_timestamps"] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]

    def test_absolute_trajectory_roundtrip(self):
        traj = AbsoluteTrajectory(
            timestamps=[0.0, 0.033, 0.066],
            hip_midpoints_xyz=[[0.01, -0.02, 0.0], [0.02, -0.02, 0.0], [0.03, -0.02, 0.0]],
        )
        self._roundtrip(traj)

    def test_segment_with_trajectory_path_roundtrip(self):
        seg = make_segment().model_copy(update={"trajectory_path": "trajectories/seg.json"})
        self._roundtrip(seg)

    def test_dataset_record_with_trajectory_path_roundtrip(self):
        dr = make_dataset_record().model_copy(update={"trajectory_path": "trajectories/seg.json"})
        self._roundtrip(dr)
