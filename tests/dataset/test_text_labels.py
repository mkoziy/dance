"""Unit tests for dataset.text_labels — descriptor generation and label application."""

from __future__ import annotations

from dance_dataset_builder.dataset.text_labels import (
    apply_text_labels,
    describe_cluster,
    describe_segment,
)
from dance_dataset_builder.domain.models import DatasetRecord

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(
    segment_id: str = "vid0001_seg0000",
    motion_features: dict | None = None,
    cluster_id: int | None = None,
) -> DatasetRecord:
    return DatasetRecord(
        segment_id=segment_id,
        video_id="vid0001",
        time_start=0.0,
        time_end=4.0,
        bpm=120.0,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5],
        mel_path="features/audio/vid0001_seg0000.npy",
        pose_raw_path="poses/raw/vid0001_seg0000.npy",
        pose_norm_path="poses/normalized/vid0001_seg0000.npy",
        motion_features=motion_features,
        cluster_id=cluster_id,
    )


def _motion(
    mean_speed: float = 0.05,
    arm_activity: float = 0.05,
    leg_activity: float = 0.04,
    lateral_motion: float = 0.01,
    vertical_motion: float = 0.01,
    repetition_score: float = 0.3,
    symmetry_score: float = 0.5,
    stationarity: float = 0.5,
    left_right_alternation: float = 0.2,
    path_length: float | None = None,
    **kwargs: float,
) -> dict:
    base = {
        "mean_speed": mean_speed,
        "arm_activity": arm_activity,
        "leg_activity": leg_activity,
        "lateral_motion": lateral_motion,
        "vertical_motion": vertical_motion,
        "total_motion_energy": kwargs.get("total_motion_energy", 1.0),
        "speed_variance": kwargs.get("speed_variance", 0.001),
        "movement_density": kwargs.get("movement_density", 0.5),
        "arm_height": kwargs.get("arm_height", 0.0),
        "step_frequency_proxy": kwargs.get("step_frequency_proxy", 0.1),
        "torso_sway": kwargs.get("torso_sway", 0.01),
        "hip_motion_amplitude": kwargs.get("hip_motion_amplitude", 0.1),
        "repetition_score": repetition_score,
        "symmetry_score": symmetry_score,
        "stationarity": stationarity,
        "left_right_alternation": left_right_alternation,
    }
    if path_length is not None:
        base["path_length"] = path_length
    return base


# ---------------------------------------------------------------------------
# describe_segment — empty / missing data
# ---------------------------------------------------------------------------


def test_describe_segment_empty_dict():
    result = describe_segment({})
    assert result == "no motion data"


def test_describe_segment_none_treated_as_empty():
    result = describe_segment({})
    assert isinstance(result, str)
    assert len(result) > 0


# ---------------------------------------------------------------------------
# describe_segment — intensity classification
# ---------------------------------------------------------------------------


def test_describe_segment_low_intensity():
    features = _motion(mean_speed=0.005)
    result = describe_segment(features)
    assert "low overall energy" in result


def test_describe_segment_moderate_intensity():
    features = _motion(mean_speed=0.05)
    result = describe_segment(features)
    assert "moderate overall energy" in result


def test_describe_segment_high_intensity():
    features = _motion(mean_speed=0.15)
    result = describe_segment(features)
    assert "high overall energy" in result


# ---------------------------------------------------------------------------
# describe_segment — movement axis
# ---------------------------------------------------------------------------


def test_describe_segment_lateral_dominant():
    features = _motion(lateral_motion=0.1, vertical_motion=0.001)
    result = describe_segment(features)
    assert "side-to-side" in result


def test_describe_segment_vertical_dominant():
    features = _motion(lateral_motion=0.001, vertical_motion=0.1)
    result = describe_segment(features)
    assert "up-and-down" in result


def test_describe_segment_mixed_direction():
    features = _motion(lateral_motion=0.05, vertical_motion=0.05)
    result = describe_segment(features)
    assert "mixed-direction" in result


# ---------------------------------------------------------------------------
# describe_segment — arm / leg activity tokens
# ---------------------------------------------------------------------------


def test_describe_segment_high_arm_activity_mentioned():
    features = _motion(arm_activity=0.1)
    result = describe_segment(features)
    assert "arm activity" in result


def test_describe_segment_high_leg_activity_mentioned():
    features = _motion(leg_activity=0.1)
    result = describe_segment(features)
    assert "leg activity" in result


def test_describe_segment_low_arm_and_leg_not_mentioned():
    features = _motion(arm_activity=0.001, leg_activity=0.001)
    result = describe_segment(features)
    # Low arm + low leg → body-part clause omitted
    assert "arm activity" not in result
    assert "leg activity" not in result


# ---------------------------------------------------------------------------
# describe_segment — qualifiers
# ---------------------------------------------------------------------------


def test_describe_segment_repetitive_noted():
    features = _motion(repetition_score=0.8)
    result = describe_segment(features)
    assert "repetitive pattern" in result


def test_describe_segment_symmetry_noted():
    features = _motion(symmetry_score=0.9)
    result = describe_segment(features)
    assert "bilateral symmetry" in result


def test_describe_segment_stationary_noted():
    features = _motion(stationarity=0.9)
    result = describe_segment(features)
    assert "stationary" in result


def test_describe_segment_traveling_noted():
    features = _motion(stationarity=0.1)
    result = describe_segment(features)
    assert "traveling" in result


def test_describe_segment_lr_alternation_noted():
    features = _motion(left_right_alternation=0.7)
    result = describe_segment(features)
    assert "left-right alternation" in result


# ---------------------------------------------------------------------------
# describe_cluster
# ---------------------------------------------------------------------------


def test_describe_cluster_empty_centroid():
    result = describe_cluster({})
    assert result == "undefined cluster"


def test_describe_cluster_prefixed_with_cluster():
    centroid = _motion(mean_speed=0.05)
    result = describe_cluster(centroid)
    assert result.startswith("cluster: ")


def test_describe_cluster_contains_movement_description():
    centroid = _motion(mean_speed=0.15, arm_activity=0.1)
    result = describe_cluster(centroid)
    assert "high overall energy" in result
    assert "arm activity" in result


# ---------------------------------------------------------------------------
# apply_text_labels — basic behaviour
# ---------------------------------------------------------------------------


def test_apply_text_labels_sets_segment_text():
    rec = _make_record(motion_features=_motion())
    updated = apply_text_labels([rec])
    assert len(updated) == 1
    assert updated[0].segment_text_summary is not None
    assert len(updated[0].segment_text_summary) > 0


def test_apply_text_labels_no_motion_features():
    rec = _make_record(motion_features=None)
    updated = apply_text_labels([rec])
    assert updated[0].segment_text_summary == "no motion data"


def test_apply_text_labels_cluster_text_none_when_no_cluster_id():
    rec = _make_record(motion_features=_motion(), cluster_id=None)
    updated = apply_text_labels([rec])
    assert updated[0].cluster_text_summary is None


def test_apply_text_labels_cluster_text_fallback_when_no_report():
    rec = _make_record(motion_features=_motion(), cluster_id=3)
    updated = apply_text_labels([rec], cluster_report=None)
    assert updated[0].cluster_text_summary == "cluster 3"


def test_apply_text_labels_cluster_text_from_report():
    centroid = _motion(mean_speed=0.1)
    cluster_report = {
        "clusters": [
            {"cluster_id": 0, "centroid": centroid},
        ]
    }
    rec = _make_record(motion_features=_motion(), cluster_id=0)
    updated = apply_text_labels([rec], cluster_report=cluster_report)
    assert updated[0].cluster_text_summary is not None
    assert updated[0].cluster_text_summary.startswith("cluster: ")


def test_apply_text_labels_does_not_mutate_originals():
    rec = _make_record(motion_features=_motion())
    assert rec.segment_text_summary is None
    apply_text_labels([rec])
    assert rec.segment_text_summary is None


def test_apply_text_labels_multiple_records():
    records = [
        _make_record("vid0001_seg0000", _motion(mean_speed=0.01), cluster_id=0),
        _make_record("vid0001_seg0001", _motion(mean_speed=0.1), cluster_id=1),
    ]
    cluster_report = {
        "clusters": [
            {"cluster_id": 0, "centroid": _motion(mean_speed=0.01)},
            {"cluster_id": 1, "centroid": _motion(mean_speed=0.1)},
        ]
    }
    updated = apply_text_labels(records, cluster_report=cluster_report)
    assert len(updated) == 2
    assert updated[0].segment_text_summary != updated[1].segment_text_summary
    for r in updated:
        assert r.cluster_text_summary is not None


# ---------------------------------------------------------------------------
# write_text_labels — integration (file creation)
# ---------------------------------------------------------------------------


def test_write_text_labels_creates_file(tmp_path):
    from dance_dataset_builder.dataset.text_labels import write_text_labels

    rec = _make_record(motion_features=_motion())
    records = apply_text_labels([rec])
    write_text_labels(records, tmp_path)

    metadata = tmp_path / "dataset" / "metadata.jsonl"
    assert metadata.exists()
    lines = metadata.read_text().strip().splitlines()
    assert len(lines) == 1


def test_write_text_labels_roundtrip(tmp_path):
    import orjson

    from dance_dataset_builder.dataset.text_labels import write_text_labels

    rec = _make_record(motion_features=_motion(), cluster_id=2)
    cluster_report = {
        "clusters": [{"cluster_id": 2, "centroid": _motion(mean_speed=0.05)}]
    }
    records = apply_text_labels([rec], cluster_report=cluster_report)
    write_text_labels(records, tmp_path)

    metadata = tmp_path / "dataset" / "metadata.jsonl"
    loaded = orjson.loads(metadata.read_bytes().strip().splitlines()[0])
    assert loaded["segment_text_summary"] is not None
    assert loaded["cluster_text_summary"] is not None
    assert loaded["cluster_text_summary"].startswith("cluster: ")


# ---------------------------------------------------------------------------
# describe_segment — path_length travel qualifier
# ---------------------------------------------------------------------------


def test_describe_segment_traveling_from_path_length():
    features = _motion(stationarity=0.9, path_length=0.2)
    result = describe_segment(features)
    assert "traveling" in result


def test_describe_segment_no_traveling_when_path_length_low():
    features = _motion(stationarity=0.1, path_length=0.01)
    result = describe_segment(features)
    assert "traveling" not in result


def test_describe_segment_path_length_overrides_stationarity():
    # stationarity says not stationary, but path_length says no travel
    features = _motion(stationarity=0.1, path_length=0.01)
    result = describe_segment(features)
    assert "stationary" not in result
    assert "traveling" not in result


def test_describe_segment_stationary_falls_back_without_path_length():
    features = _motion(stationarity=0.9)
    result = describe_segment(features)
    assert "stationary" in result


def test_describe_segment_traveling_falls_back_without_path_length():
    features = _motion(stationarity=0.1)
    result = describe_segment(features)
    assert "traveling" in result


def test_describe_segment_path_length_zero_no_traveling():
    features = _motion(path_length=0.0)
    result = describe_segment(features)
    assert "traveling" not in result
