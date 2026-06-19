"""Tests for config loading, validation, and default values."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dance_dataset_builder.config.loader import load_config
from dance_dataset_builder.config.schema import (
    AudioConfig,
    BeatTrackingConfig,
    ClusteringConfig,
    DatasetConfig,
    FeaturesConfig,
    IngestionConfig,
    PipelineConfig,
    PoseConfig,
    ReproducibilityConfig,
    SegmentationConfig,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def write_yaml(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(yaml.dump(data), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Default values
# ---------------------------------------------------------------------------


class TestDefaults:
    def test_pipeline_config_defaults(self) -> None:
        cfg = PipelineConfig()
        assert cfg.output_root == Path("./output")
        assert isinstance(cfg.ingestion, IngestionConfig)
        assert isinstance(cfg.audio, AudioConfig)
        assert isinstance(cfg.beat_tracking, BeatTrackingConfig)
        assert isinstance(cfg.pose, PoseConfig)
        assert isinstance(cfg.segmentation, SegmentationConfig)
        assert isinstance(cfg.features, FeaturesConfig)
        assert isinstance(cfg.clustering, ClusteringConfig)
        assert isinstance(cfg.dataset, DatasetConfig)
        assert isinstance(cfg.reproducibility, ReproducibilityConfig)
        assert cfg.downstream.runtime_target == "react_native"
        assert cfg.downstream.export_format == "onnx"
        assert cfg.downstream.mobile_baseline.model_name == "mobile_audio_pose_v1"
        assert cfg.downstream.training.batch_size == 32
        assert cfg.downstream.training.delta_loss_weight == 0.5

    def test_ingestion_defaults(self) -> None:
        cfg = IngestionConfig()
        assert cfg.min_duration == 5.0
        assert cfg.max_duration == 600.0
        assert cfg.min_fps == 24.0
        assert cfg.max_fps == 120.0
        assert cfg.require_audio is True
        assert ".mp4" in cfg.extensions

    def test_audio_defaults(self) -> None:
        cfg = AudioConfig()
        assert cfg.sample_rate == 22050
        assert cfg.mono is True
        assert cfg.normalize is True

    def test_beat_tracking_defaults(self) -> None:
        cfg = BeatTrackingConfig()
        assert cfg.hop_length == 512
        assert cfg.n_mel_bins == 128
        assert cfg.min_bpm == 60.0
        assert cfg.max_bpm == 200.0

    def test_pose_defaults(self) -> None:
        cfg = PoseConfig()
        assert cfg.model_complexity == 1
        assert cfg.min_detection_confidence == 0.5
        assert cfg.min_tracking_confidence == 0.5
        assert cfg.interpolation_max_gap == 5

    def test_segmentation_defaults(self) -> None:
        cfg = SegmentationConfig()
        assert cfg.phrase_detection_fallback_bars == 4
        assert cfg.stride_phrases == 1
        assert cfg.min_mel_energy_db == -40.0
        assert cfg.min_motion_activity == 0.02
        assert cfg.min_visible_joint_ratio == 0.7
        assert cfg.alignment_tolerance == 0.1

    def test_clustering_defaults(self) -> None:
        cfg = ClusteringConfig()
        assert cfg.n_clusters == 16
        assert cfg.random_seed == 42
        assert cfg.feature_source == "motion"

    def test_dataset_defaults(self) -> None:
        cfg = DatasetConfig()
        assert cfg.train_ratio == 0.8
        assert cfg.val_ratio == 0.1
        assert cfg.test_ratio == 0.1
        assert cfg.split_seed == 42

    def test_reproducibility_defaults(self) -> None:
        cfg = ReproducibilityConfig()
        assert cfg.random_seed == 42
        assert cfg.cluster_seed == 42
        assert cfg.deterministic is True
        assert isinstance(cfg.component_versions, dict)


# ---------------------------------------------------------------------------
# Loading from YAML
# ---------------------------------------------------------------------------


class TestLoadConfig:
    def test_load_full_v1_yaml(self) -> None:
        path = Path(__file__).parent.parent.parent / "configs" / "v1.yaml"
        cfg = load_config(path)
        assert cfg.output_root == Path("./output")
        assert cfg.audio.sample_rate == 22050
        assert cfg.beat_tracking.hop_length == 512
        assert cfg.beat_tracking.n_mel_bins == 128
        assert cfg.segmentation.phrase_detection_fallback_bars == 4
        assert cfg.segmentation.stride_phrases == 1
        assert cfg.segmentation.min_mel_energy_db == -40.0
        assert cfg.segmentation.min_motion_activity == 0.02
        assert cfg.segmentation.alignment_tolerance == 0.2
        assert cfg.clustering.n_clusters == 16
        assert cfg.reproducibility.random_seed == 42
        assert cfg.downstream.model_target == "conditional_transformer"
        assert cfg.downstream.runtime_target == "react_native"
        assert cfg.downstream.export_format == "onnx"
        assert cfg.downstream.mobile_baseline.latent_dim == 128
        assert cfg.downstream.training.learning_rate == 1e-3
        assert cfg.downstream.training.delta_loss_weight == 0.5

    def test_load_partial_yaml(self, tmp_path: Path) -> None:
        data = {"audio": {"sample_rate": 44100}}
        path = write_yaml(tmp_path, data)
        cfg = load_config(path)
        assert cfg.audio.sample_rate == 44100
        # Other groups get defaults
        assert cfg.beat_tracking.hop_length == 512

    def test_load_empty_yaml(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")
        cfg = load_config(path)
        assert isinstance(cfg, PipelineConfig)

    def test_load_output_root_as_string(self, tmp_path: Path) -> None:
        data = {"output_root": "/data/output"}
        path = write_yaml(tmp_path, data)
        cfg = load_config(path)
        assert cfg.output_root == Path("/data/output")

    def test_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nonexistent.yaml")

    def test_load_reproducibility_component_versions(self, tmp_path: Path) -> None:
        data = {
            "reproducibility": {
                "random_seed": 0,
                "cluster_seed": 1,
                "deterministic": False,
                "component_versions": {"mediapipe": "0.10", "librosa": "0.10"},
            }
        }
        path = write_yaml(tmp_path, data)
        cfg = load_config(path)
        assert cfg.reproducibility.component_versions["mediapipe"] == "0.10"
        assert cfg.reproducibility.deterministic is False

    def test_load_segmentation_phrase_fields(self, tmp_path: Path) -> None:
        data = {
            "segmentation": {
                "phrase_detection_fallback_bars": 8,
                "stride_phrases": 2,
                "min_mel_energy_db": -32.5,
                "min_motion_activity": 0.15,
            }
        }
        path = write_yaml(tmp_path, data)
        cfg = load_config(path)
        assert cfg.segmentation.phrase_detection_fallback_bars == 8
        assert cfg.segmentation.stride_phrases == 2
        assert cfg.segmentation.min_mel_energy_db == -32.5
        assert cfg.segmentation.min_motion_activity == 0.15


# ---------------------------------------------------------------------------
# Validation — bad values
# ---------------------------------------------------------------------------


class TestValidation:
    def test_ingestion_min_greater_than_max_duration(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="min_duration"):
            IngestionConfig(min_duration=100.0, max_duration=10.0)

    def test_ingestion_min_fps_greater_than_max_fps(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="min_fps"):
            IngestionConfig(min_fps=120.0, max_fps=24.0)

    def test_audio_negative_sample_rate(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            AudioConfig(sample_rate=-1)

    def test_pose_invalid_model_complexity(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="model_complexity"):
            PoseConfig(model_complexity=3)

    def test_pose_confidence_out_of_range(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            PoseConfig(min_detection_confidence=1.5)

    def test_beat_tracking_bpm_order(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="min_bpm"):
            BeatTrackingConfig(min_bpm=200.0, max_bpm=60.0)

    def test_segmentation_bad_ratio(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SegmentationConfig(min_visible_joint_ratio=1.5)

    def test_segmentation_non_positive_alignment_tolerance(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SegmentationConfig(alignment_tolerance=0.0)

    def test_segmentation_zero_stride_phrases(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SegmentationConfig(stride_phrases=0)

    def test_segmentation_negative_phrase_detection_fallback_bars(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SegmentationConfig(phrase_detection_fallback_bars=-1)

    def test_clustering_bad_feature_source(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="feature_source"):
            ClusteringConfig(feature_source="invalid")

    def test_dataset_ratios_not_summing_to_one(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="1.0"):
            DatasetConfig(train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)

    def test_clustering_zero_clusters(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            ClusteringConfig(n_clusters=0)

    def test_yaml_invalid_audio_sample_rate(self, tmp_path: Path) -> None:
        from pydantic import ValidationError

        data = {"audio": {"sample_rate": 0}}
        path = write_yaml(tmp_path, data)
        with pytest.raises(ValidationError):
            load_config(path)
