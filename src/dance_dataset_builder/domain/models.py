"""Core pydantic data models for the dance dataset builder pipeline.

Tensor shape conventions
------------------------
Array              Shape              Notes
-----------------  -----------------  -----------------------------------------------
audio waveform     [samples]          mono, 22050 Hz
mel spectrogram    [frames, mel_bins] hop_length=512
pose raw           [F, 33, 3]         MediaPipe 33 world landmarks, (x, y, z) metres,
                                      hip-centred as provided by MediaPipe
pose normalized    [F, 33, 3]         hip-midpoint → (0,0,0), torso-length scale=1.0,
                                      all three axes preserved
confidence         [F, 33]            visibility score per joint per frame

Coordinate conventions
----------------------
- Source: pose_world_landmarks (MediaPipe 3D world coords, NOT image-normalised)
- World space: metric (metres), right-handed, y-up; origin = hip midpoint
- Normalised: hip-midpoint translated to (0,0,0), scale = torso length
  (shoulder–hip distance) = 1.0
- Left/right: anatomical (subject's perspective)
- Frame index 0 = first decoded frame; timestamp = PTS from FFmpeg
"""

from __future__ import annotations

from typing import Any, cast

import orjson
from pydantic import BaseModel, ConfigDict, field_validator


def _orjson_dumps(v: Any, *, default: Any = None) -> str:
    payload = cast(bytes, orjson.dumps(v, default=default))
    return payload.decode()


class _Base(BaseModel):
    model_config = ConfigDict(
        json_encoders={},
        populate_by_name=True,
    )

    def model_dump_json_bytes(self) -> bytes:
        """Serialise to JSON bytes via orjson (faster than built-in)."""
        return cast(bytes, orjson.dumps(self.model_dump()))

    @classmethod
    def model_from_json_bytes(cls, data: bytes) -> Any:
        return cls.model_validate(orjson.loads(data))


# ---------------------------------------------------------------------------
# Leaf models
# ---------------------------------------------------------------------------


class AbsoluteTrajectory(_Base):
    """Per-frame hip-midpoint trajectory for a segment in raw world coordinates."""

    timestamps: list[float]
    """Frame timestamps in seconds, one per frame."""

    hip_midpoints_xyz: list[list[float]]
    """Hip midpoint [[x, y, z], ...] in raw world coordinates, one entry per frame."""


class QAMetrics(_Base):
    """Per-segment / per-video quality assessment metrics."""

    visible_joint_ratio: float
    """Fraction of (frame, joint) pairs with visibility > threshold."""

    consecutive_dropout_ratio: float
    """Fraction of frames where detector returned no pose (consecutive gaps)."""

    avg_confidence: float
    """Mean visibility score across all joints and frames."""

    feet_visible: bool
    """True if foot landmarks are visible in the majority of frames."""

    torso_visible: bool
    """True if torso landmarks are visible in the majority of frames."""

    @field_validator("visible_joint_ratio", "consecutive_dropout_ratio", "avg_confidence")
    @classmethod
    def _ratio_range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"Ratio must be in [0, 1], got {v}")
        return v


# ---------------------------------------------------------------------------
# Primary pipeline artefact models
# ---------------------------------------------------------------------------


class VideoMetadata(_Base):
    """Metadata extracted from a source video file via ffprobe."""

    id: str
    """Stable identifier for the source video, unique within the ingested corpus."""

    path: str
    """Absolute or project-relative path to the source file."""

    duration: float
    """Duration in seconds."""

    width: int
    """Frame width in pixels."""

    height: int
    """Frame height in pixels."""

    fps: float
    """Frames per second (may be fractional)."""

    codec: str
    """Video codec name as reported by ffprobe (e.g. 'h264')."""

    has_audio: bool
    """True if the video contains at least one audio stream."""

    channel: str | None = None
    """Source channel name derived from the first subfolder under video_root, or None."""


class AudioFeatures(_Base):
    """Audio-level features extracted for a single video."""

    video_id: str

    sample_rate: int
    """Waveform sample rate in Hz (typically 22050)."""

    duration: float
    """Duration of the extracted audio in seconds."""

    bpm: float
    """Estimated global tempo in beats-per-minute."""

    beat_timestamps: list[float]
    """Timestamps (seconds) of detected beat positions."""

    downbeat_timestamps: list[float] = []
    """Timestamps (seconds) of downbeats (bar starts)."""

    bars_per_phrase: int = 4
    """Detected phrase length in bars for this song."""

    mel_path: str
    """Path to the saved mel spectrogram array (.npy), shape [frames, mel_bins]."""


class PoseSequence(_Base):
    """Full-video pose extraction result."""

    video_id: str

    fps: float
    """Frame rate at which poses were extracted."""

    n_frames: int
    """Total number of decoded frames."""

    frame_timestamps: list[float]
    """PTS timestamp (seconds) for each decoded frame, length == n_frames."""

    raw_path: str
    """Path to raw world-coordinate pose array (.npy), shape [F, 33, 3]."""

    norm_path: str
    """Path to normalised pose array (.npy), shape [F, 33, 3]."""


# ---------------------------------------------------------------------------
# Segment — the central pipeline record
# ---------------------------------------------------------------------------


class Segment(_Base):
    """Beat-aligned dance segment — the central record produced by segmentation."""

    id: str
    """Unique segment identifier, e.g. 'vid0001_seg0042'."""

    video_id: str

    beat_start: int
    """Index of the first beat (inclusive) from the video's beat list."""

    beat_end: int
    """Index of the last beat (exclusive)."""

    time_start: float
    """Segment start time in seconds."""

    time_end: float
    """Segment end time in seconds."""

    frame_start: int
    """Index of the first video frame (inclusive) for this segment."""

    frame_end: int
    """Index of the last video frame (exclusive)."""

    bpm: float
    """Local tempo estimate for this segment."""

    beat_timestamps: list[float]
    """Beat timestamps (seconds) within this segment."""

    bars_per_phrase: int | None = None
    """Phrase length in bars used to generate this segment, when available."""

    mel_path: str
    """Path to the mel spectrogram slice (.npy) for this segment,
    shape [mel_frames, mel_bins]."""

    pose_raw_path: str
    """Path to raw pose slice (.npy), shape [F, 33, 3]."""

    pose_norm_path: str
    """Path to normalised pose slice (.npy), shape [F, 33, 3]."""

    trajectory_path: str | None = None
    """Path to absolute trajectory artifact (.json) for this segment, when available."""

    motion_features: dict[str, Any] | None = None
    """Aggregate motion descriptors (populated by stage 06)."""

    audio_features: dict[str, Any] | None = None
    """Aggregate audio descriptors (populated by stage 07)."""

    cluster_id: int | None = None
    """KMeans cluster assignment (populated by stage 09)."""

    split: str | None = None
    """Dataset split label: 'train', 'val', or 'test' (populated by splitter)."""

    qa: QAMetrics | None = None
    """Quality metrics for this segment (populated by stage 10)."""


# ---------------------------------------------------------------------------
# Downstream / auxiliary models
# ---------------------------------------------------------------------------


class SegmentFeatures(_Base):
    """Combined feature vectors associated with a segment."""

    segment_id: str

    motion_features: dict[str, Any] | None = None
    """Motion feature dict keyed by feature name."""

    audio_features: dict[str, Any] | None = None
    """Audio feature dict keyed by feature name."""


class ClusterAssignment(_Base):
    """KMeans cluster assignment for a single segment."""

    segment_id: str

    cluster_id: int
    """Zero-based cluster index."""

    distance_to_centroid: float
    """Euclidean distance from the segment's feature vector to its cluster centroid."""

    @field_validator("cluster_id")
    @classmethod
    def _non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"cluster_id must be >= 0, got {v}")
        return v


class DatasetRecord(_Base):
    """Full training record merging Segment metadata, features, cluster, and split."""

    # Core identity
    segment_id: str
    video_id: str

    # Timing
    time_start: float
    time_end: float
    bpm: float
    beat_timestamps: list[float]

    # Array paths (consumers load these with np.load)
    mel_path: str
    """Mel spectrogram slice, shape [mel_frames, mel_bins]."""

    pose_raw_path: str
    """Raw world-coordinate pose slice, shape [F, 33, 3]."""

    pose_norm_path: str
    """Normalised pose slice, shape [F, 33, 3]."""

    trajectory_path: str | None = None
    """Path to absolute trajectory artifact (.json), when available."""

    # Features (may be None before the feature stages run)
    motion_features: dict[str, Any] | None = None
    audio_features: dict[str, Any] | None = None

    # Cluster / split labels
    cluster_id: int | None = None
    split: str | None = None

    # Quality
    qa: QAMetrics | None = None

    # Weak text labels (populated by stage 15)
    segment_text_summary: str | None = None
    cluster_text_summary: str | None = None


class TrainingSampleSpec(_Base):
    """Fixed-window sample contract for mobile-oriented model training."""

    audio_context_seconds: float
    """Seconds of mel context provided to the model before prediction starts."""

    audio_frame_count: int
    """Number of mel frames resampled into each audio context tensor."""

    pose_history_seconds: float = 0.0
    """Seconds of pose history exposed as an optional conditioning input."""

    pose_history_frame_count: int = 0
    """Number of frames resampled into the pose-history tensor."""

    pose_target_seconds: float = 1.0
    """Seconds of future motion the model is expected to generate."""

    pose_target_frame_count: int = 20
    """Number of frames in the target pose tensor."""

    sample_stride_seconds: float = 0.5
    """Stride between consecutive training windows within a segment."""

    @field_validator(
        "audio_context_seconds",
        "pose_target_seconds",
        "sample_stride_seconds",
    )
    @classmethod
    def _positive_float(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Value must be positive, got {v}")
        return v

    @field_validator("pose_history_seconds")
    @classmethod
    def _non_negative_float(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"Value must be non-negative, got {v}")
        return v

    @field_validator("audio_frame_count", "pose_target_frame_count")
    @classmethod
    def _positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Value must be positive, got {v}")
        return v

    @field_validator("pose_history_frame_count")
    @classmethod
    def _non_negative_int(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"Value must be non-negative, got {v}")
        return v

    @field_validator("sample_stride_seconds")
    @classmethod
    def _finite_stride(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"sample_stride_seconds must be positive, got {v}")
        return v

    @field_validator("pose_history_frame_count")
    @classmethod
    def _history_requires_seconds(cls, v: int, info: Any) -> int:
        history_seconds = info.data.get("pose_history_seconds")
        if history_seconds == 0.0 and v != 0:
            raise ValueError("pose_history_frame_count must be 0 when pose_history_seconds is 0")
        return v


class TrainingSample(_Base):
    """Materialized fixed-window sample for model training."""

    sample_id: str
    segment_id: str
    video_id: str
    split: str | None = None

    audio_start_time: float
    audio_end_time: float
    target_start_time: float
    target_end_time: float

    bpm: float
    beat_timestamps: list[float]

    audio_context_path: str
    pose_history_path: str | None = None
    pose_target_path: str
