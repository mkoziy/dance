"""Pydantic configuration models for the dance dataset builder pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Nested config groups
# ---------------------------------------------------------------------------


class IngestionConfig(_Base):
    extensions: list[str] = [".mp4", ".mov", ".avi", ".mkv"]
    min_duration: float = 5.0
    max_duration: float = 600.0
    min_fps: float = 24.0
    max_fps: float = 120.0
    require_audio: bool = True

    @field_validator("min_duration", "max_duration")
    @classmethod
    def _positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Duration must be positive, got {v}")
        return v

    @model_validator(mode="after")
    def _duration_order(self) -> IngestionConfig:
        if self.min_duration >= self.max_duration:
            raise ValueError("min_duration must be less than max_duration")
        return self

    @model_validator(mode="after")
    def _fps_order(self) -> IngestionConfig:
        if self.min_fps >= self.max_fps:
            raise ValueError("min_fps must be less than max_fps")
        return self


class AudioConfig(_Base):
    sample_rate: int = 22050
    mono: bool = True
    normalize: bool = True

    @field_validator("sample_rate")
    @classmethod
    def _positive_sr(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"sample_rate must be positive, got {v}")
        return v


class BeatTrackingConfig(_Base):
    hop_length: int = 512
    n_mel_bins: int = 128
    min_bpm: float = 60.0
    max_bpm: float = 200.0
    trim_silence: bool = True

    @model_validator(mode="after")
    def _bpm_order(self) -> BeatTrackingConfig:
        if self.min_bpm >= self.max_bpm:
            raise ValueError("min_bpm must be less than max_bpm")
        return self

    @field_validator("hop_length", "n_mel_bins")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Must be positive, got {v}")
        return v


class PoseConfig(_Base):
    model_complexity: int = 1
    model_path: str | None = None
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    interpolation_max_gap: int = 5

    @field_validator("model_complexity")
    @classmethod
    def _valid_complexity(cls, v: int) -> int:
        if v not in (0, 1, 2):
            raise ValueError(f"model_complexity must be 0, 1, or 2, got {v}")
        return v

    @field_validator("min_detection_confidence", "min_tracking_confidence")
    @classmethod
    def _confidence_range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"Confidence must be in [0, 1], got {v}")
        return v


class SegmentationConfig(_Base):
    phrase_detection_fallback_bars: int = 4
    stride_phrases: int = 1
    min_mel_energy_db: float = -40.0
    min_motion_activity: float = 0.02
    min_visible_joint_ratio: float = 0.7
    min_duration: float = 1.0
    min_beat_confidence: float = 0.5
    alignment_tolerance: float = 0.1

    @field_validator("phrase_detection_fallback_bars", "stride_phrases")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Must be positive, got {v}")
        return v

    @field_validator("min_motion_activity")
    @classmethod
    def _non_negative_float(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"Must be non-negative, got {v}")
        return v

    @field_validator("min_visible_joint_ratio", "min_beat_confidence")
    @classmethod
    def _ratio_range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"Ratio must be in [0, 1], got {v}")
        return v

    @field_validator("min_duration", "alignment_tolerance")
    @classmethod
    def _positive_float(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Must be positive, got {v}")
        return v


class MotionFeaturesConfig(_Base):
    joints_of_interest: list[str] = [
        "left_wrist",
        "right_wrist",
        "left_ankle",
        "right_ankle",
        "left_hip",
        "right_hip",
        "left_shoulder",
        "right_shoulder",
    ]
    normalize: bool = True


class AudioFeaturesConfig(_Base):
    spectral_centroid: bool = True
    spectral_flux: bool = True
    rms_energy: bool = True
    onset_density: bool = True
    beat_regularity: bool = True


class FeaturesConfig(_Base):
    motion: MotionFeaturesConfig = MotionFeaturesConfig()
    audio: AudioFeaturesConfig = AudioFeaturesConfig()


class ClusteringConfig(_Base):
    n_clusters: int = 16
    random_seed: int = 42
    max_iter: int = 300
    n_init: int = 10
    feature_source: str = "motion"

    @field_validator("feature_source")
    @classmethod
    def _valid_source(cls, v: str) -> str:
        if v not in ("motion", "audio", "combined"):
            raise ValueError(f"feature_source must be 'motion', 'audio', or 'combined', got {v!r}")
        return v

    @field_validator("n_clusters", "max_iter", "n_init")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Must be positive, got {v}")
        return v


class DatasetConfig(_Base):
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    split_seed: int = 42
    stratify_by: list[str] = ["bpm_quartile", "cluster_id"]

    @model_validator(mode="after")
    def _ratios_sum_to_one(self) -> DatasetConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total}")
        return self


class ReproducibilityConfig(_Base):
    model_config = ConfigDict(extra="allow")

    random_seed: int = 42
    cluster_seed: int = 42
    deterministic: bool = True
    component_versions: dict[str, Any] = {}


class MobileBaselineConfig(_Base):
    model_name: str = "mobile_audio_pose_v1"
    conv_channels: int = 64
    latent_dim: int = 128
    decoder_hidden_dim: int = 128
    dropout: float = 0.1
    use_pose_history: bool = True

    @field_validator("conv_channels", "latent_dim", "decoder_hidden_dim")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Must be positive, got {v}")
        return v

    @field_validator("dropout")
    @classmethod
    def _dropout_range(cls, v: float) -> float:
        if not (0.0 <= v < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {v}")
        return v


class TrainingLoopConfig(_Base):
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    smoothness_weight: float = 0.1
    delta_loss_weight: float = 0.5
    device: str = "cpu"
    output_dir: str = "models/mobile_baseline"

    @field_validator("batch_size", "epochs")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Must be positive, got {v}")
        return v

    @field_validator("learning_rate", "weight_decay", "smoothness_weight", "delta_loss_weight")
    @classmethod
    def _non_negative_float(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"Must be non-negative, got {v}")
        return v


class DownstreamConfig(_Base):
    model_target: str = "conditional_transformer"
    runtime_target: str = "react_native"
    export_format: str = "onnx"
    mobile_baseline: MobileBaselineConfig = MobileBaselineConfig()
    training: TrainingLoopConfig = TrainingLoopConfig()

    @field_validator("runtime_target")
    @classmethod
    def _valid_runtime_target(cls, v: str) -> str:
        if v not in ("react_native",):
            raise ValueError(f"runtime_target must be 'react_native', got {v!r}")
        return v

    @field_validator("export_format")
    @classmethod
    def _valid_export_format(cls, v: str) -> str:
        if v not in ("onnx",):
            raise ValueError(f"export_format must be 'onnx', got {v!r}")
        return v


# ---------------------------------------------------------------------------
# Top-level pipeline config
# ---------------------------------------------------------------------------


class PipelineConfig(_Base):
    model_config = ConfigDict(extra="allow")

    output_root: Path = Path("./output")

    ingestion: IngestionConfig = IngestionConfig()
    audio: AudioConfig = AudioConfig()
    beat_tracking: BeatTrackingConfig = BeatTrackingConfig()
    pose: PoseConfig = PoseConfig()
    segmentation: SegmentationConfig = SegmentationConfig()
    features: FeaturesConfig = FeaturesConfig()
    clustering: ClusteringConfig = ClusteringConfig()
    dataset: DatasetConfig = DatasetConfig()
    reproducibility: ReproducibilityConfig = ReproducibilityConfig()
    downstream: DownstreamConfig = DownstreamConfig()
