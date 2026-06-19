# Developer Notes

## Architecture

The codebase is a plain Python pipeline with stage-specific modules and a thin
CLI orchestrator.

Top-level packages:

- `config/`: pydantic schema and YAML loader
- `domain/`: canonical data contracts
- `io/`: filesystem scanning and ffprobe metadata extraction
- `audio/`: waveform extraction and full-video audio features
- `pose/`: frame decoding, pose extraction, normalization, QA metrics
- `segmentation/`: phrase-aligned segment generation and filtering
- `features/`: per-segment motion and audio descriptors
- `dataset/`: record assembly, split assignment, weak text labels, JSONL writing
- `training/`: materialized training-sample readers, mobile baseline model, training loop
- `clustering/`: feature-matrix assembly, KMeans, reporting
- `pipelines/`: stage entrypoints and checkpoint handling
- `utils/`: alignment helpers shared across stages

The CLI entrypoint is `src/dance_dataset_builder/cli.py`.

## Core Contracts

Primary models are defined in `src/dance_dataset_builder/domain/models.py`.

`VideoMetadata`
- Source file metadata from ffprobe.
- Fields: `id`, `path`, `duration`, `width`, `height`, `fps`, `codec`,
  `has_audio`.

`AudioFeatures`
- Video-level audio artefact index.
- Fields: `video_id`, `sample_rate`, `duration`, `bpm`, `beat_timestamps`,
  `downbeat_timestamps`, `bars_per_phrase`, `mel_path`.

`PoseSequence`
- Full-video pose artefact index.
- Fields: `video_id`, `fps`, `n_frames`, `frame_timestamps`, `raw_path`,
  `norm_path`.

`Segment`
- Phrase-aligned central record produced by segmentation.
- Includes beat range, time range, frame range, per-segment array paths, and
  optional feature/cluster/QA annotations.
- Beat indices are still preserved for downstream slicing, but stage 05 now
  generates segments from detected phrase boundaries.

`AbsoluteTrajectory`
- Per-segment world-space movement artifact derived from raw pose.
- Fields: `timestamps` (per-frame seconds from segment start),
  `hip_midpoints_xyz` (per-frame [x, y, z] position of the hip midpoint in
  MediaPipe world coordinates).
- Materialized to `output/trajectories/<segment_id>.json` during stage 08.
- Referenced from `DatasetRecord.trajectory_path`; absent when raw pose is
  unavailable.

`DatasetRecord`
- Training-facing merged record written to `dataset/metadata.jsonl`.
- Adds `segment_text_summary` and `cluster_text_summary` on top of the segment,
  feature, split, and QA fields.
- Also carries optional `trajectory_path` pointing to the per-segment
  `AbsoluteTrajectory` JSON artifact.

`QAMetrics`
- `visible_joint_ratio`
- `consecutive_dropout_ratio`
- `avg_confidence`
- `feet_visible`
- `torso_visible`

## Coordinate And Timing Conventions

Pose source:

- MediaPipe `pose_world_landmarks`
- 33 joints
- metric 3D coordinates in metres

Coordinate rules:

- world space is right-handed and `y` is up
- raw poses are stored in MediaPipe world coordinates
- normalized poses are translated so the hip midpoint is at the origin
- normalized poses are scaled so torso length is `1.0`
- all three axes are preserved; this is not a 2D projection

Timing rules:

- frame timestamps come from decoded frame PTS values
- mel frames live on the `hop_length / sample_rate` grid
- beat timestamps come from `librosa.beat.beat_track`
- downbeat timestamps come from madmom downbeat tracking
- segment alignment is phrase-based, with beat indices used as the shared
  slicing reference rather than any resampling step

`AlignmentGrid` in `src/dance_dataset_builder/utils/alignment.py` is the shared
time bridge between:

- pose frames
- mel frames
- beat timestamps

It exposes helpers for beat-to-frame and beat-to-mel slicing plus duration
consistency checks.

## Review Playback Contract

The local review app in `src/dance_dataset_builder/review/` does not free-run
pose playback from browser repaint timing. It uses the dataset segment as the
canonical clock:

- segment time `0.0` maps to `DatasetRecord.time_start`
- segment duration is `DatasetRecord.time_end - DatasetRecord.time_start`
- pose, mel, and audio panels all render from the same segment-local
  `currentTime`

The `GET /api/segments/<segment_id>` payload must provide enough timing data
for the static frontend to render from that shared clock:

- `audio.clip_url`: default truthful review path for the segment-scoped WAV
- `audio.context_url`: optional parent-track WAV for broader listening context
- `audio.duration`: canonical segment duration used to initialize playback
- `audio.time_start` and `audio.time_end`: absolute timing in the source track
- `assets.pose.fps`: derived as `pose_frames / segment_duration`
- `assets.pose.duration`: segment duration reused by the pose panel
- `assets.mel.seconds_per_column`: derived as
  `segment_duration / mel_frame_count`

Degraded behavior is intentionally panel-local. Missing pose or mel arrays
should only disable the affected panel and surface its `error` field; the rest
of the review page stays usable. Missing timing metadata means the frontend can
no longer promise synchronized playback, so any consumer of this payload should
prefer pausing or disabling timeline-driven playback rather than inventing
browser-timing fallbacks.

The pose panel supports two view modes, controlled by a toggle in the UI:

- world-travel view (default): the stick figure moves across the canvas using
  per-frame hip midpoint deltas from `assets.trajectory.hip_midpoints_xyz`.
  Landmark `z` coordinates modulate joint radius to convey depth. Requires
  `assets.world_travel_available == true`.
- body-centered view: normalized pose with hip pinned to canvas center, no
  translation applied.

When trajectory data is absent (`world_travel_available == false`), the UI
falls back to body-centered rendering regardless of the toggle state, and
labels the panel with a degradation warning. The `assets.trajectory` payload
field always exists; `trajectory.available` and `trajectory.error` indicate
its state explicitly.

## Tensor Shapes

- waveform: `[samples]`
- mel spectrogram: `[frames, mel_bins]`
- raw pose: `[F, 33, 3]`
- normalized pose: `[F, 33, 3]`
- confidence: `[F, 33]`

The model-facing arrays stored in metadata are:

- `mel_path`: `[T_mel, 128]` with default config
- `pose_raw_path`: `[T_pose, 33, 3]`
- `pose_norm_path`: `[T_pose, 33, 3]`
- `trajectory_path`: JSON with `timestamps` `[T_pose]` and
  `hip_midpoints_xyz` `[T_pose, 3]`

`T_mel` and `T_pose` may differ for the same segment.

## Training Sample Contract

`DatasetRecord` remains the assembled segment-level artifact. Mobile-oriented
model training should consume `TrainingSample` records materialized from those
segments under `output/training/`.

`TrainingSampleSpec` defines the fixed inference contract:

- `audio_context_seconds` + `audio_frame_count`: prior mel context window
- `pose_history_seconds` + `pose_history_frame_count`: optional prior pose
  context window
- `pose_target_seconds` + `pose_target_frame_count`: future normalized pose
  chunk to predict
- `sample_stride_seconds`: overlap between consecutive windows

Default mobile-v1 assumptions:

- required inputs are mel plus recent normalized pose history
- beat/downbeat features are kept in the source dataset but are not required by the first model
- target is normalized pose, not raw pose
- inference is expected to roll forward chunk-by-chunk on device

`dataset/training.py` builds these samples by sliding a shared time window
across each segment, resampling mel and normalized pose arrays into fixed
length tensors, and writing:

- `training/audio_context/<sample_id>.npy`
- `training/pose_history/<sample_id>.npy` when enabled
- `training/pose_target/<sample_id>.npy`
- `training/metadata.jsonl`

## First Baseline Model

The first mobile-oriented baseline lives under `src/dance_dataset_builder/training/`.

Architecture:

- audio encoder: small Conv1D stack over mel frames
- pose-history encoder: GRU over flattened normalized pose frames
- decoder: GRU seeded from the audio context embedding
- output: `[T_target, 33, 3]` normalized pose chunk

The intent is not state of the art. It is a deployable reference point that:

- consumes exactly the fixed-window training sample contract
- is small enough to export later
- preserves temporal structure better than a single flat MLP baseline

Deployment assumption:

- runtime target: React Native
- first export format: ONNX
- preferred inference runtime: ONNX Runtime Mobile via native React Native bindings

This is why the baseline avoids exotic layers and stays with Conv1D, GRU, and
linear projections.

The current baseline predicts motion as pose deltas relative to the last
`pose_history` frame, then reconstructs absolute future poses with a cumulative
sum. This is intentional: predicting absolute coordinates directly tended to
collapse toward a static mean pose.

`train-baseline` trains this model from `output/training/metadata.jsonl` and
writes checkpoints/metrics under `downstream.training.output_dir`.

`eval-baseline` loads a checkpoint, runs inference on a selected split, and
writes:

- `models/mobile_baseline/eval/<split>/predictions/<sample_id>.npy`
- `models/mobile_baseline/eval/<split>/targets/<sample_id>.npy`
- `models/mobile_baseline/eval/<split>/metrics.json`

The immediate acceptance criterion after retraining is that predictions are not
nearly constant anymore. A healthy checkpoint should show non-trivial
frame-to-frame motion in exported prediction arrays and in the local review
viewer. If the output is still static even on train samples, treat that as a
model/training failure rather than a review UI bug.

Current baseline limitations:

- no ONNX export command yet
- no React Native runtime integration yet
- no batch-level training progress bar yet
- no beat/downbeat conditioning path in the first model
- no autoregressive long-horizon sampler yet

If the baseline clears the acceptance check, the next implementation sequence
should be:

1. add ONNX export for the current architecture
2. prove inference from React Native with ONNX Runtime Mobile
3. benchmark latency/memory on representative devices
4. only then iterate on model quality/features

## Config Surface

The top-level `PipelineConfig` groups configuration into:

- `ingestion`
- `audio`
- `beat_tracking`
- `pose`
- `segmentation`
- `features`
- `clustering`
- `dataset`
- `reproducibility`
- `downstream`

Notable defaults from `configs/v1.yaml`:

- `audio.sample_rate = 22050`
- `beat_tracking.hop_length = 512`
- `beat_tracking.n_mel_bins = 128`
- `segmentation.phrase_detection_fallback_bars = 4`
- `segmentation.stride_phrases = 1`
- `segmentation.min_mel_energy_db = -40.0`
- `segmentation.min_motion_activity = 0.02`
- `clustering.n_clusters = 16`
- `dataset.train_ratio = 0.8`
- `dataset.val_ratio = 0.1`
- `dataset.test_ratio = 0.1`
- `downstream.runtime_target = react_native`
- `downstream.export_format = onnx`
- `downstream.mobile_baseline.model_name = mobile_audio_pose_v1`
- `downstream.training.batch_size = 32`

## Stage Contracts

`stage_01_ingest`
- input: video root
- output: `VideoMetadata[]`, `artifacts/01_video_manifest.jsonl`

`stage_02_audio`
- input: manifest
- output: `AudioFeatures[]`, extracted WAVs, video-level mel arrays,
  beat/downbeat metadata, phrase-length estimates, `artifacts/02_audio_index.jsonl`

`stage_03_pose`
- input: manifest
- output: `PoseSequence[]`, raw and normalized pose arrays,
  `artifacts/03_pose_index.jsonl`, `artifacts/03_pose_quality.jsonl`

`stage_05_segment`
- input: audio index + pose index
- output: `Segment[]`, per-video segment JSON, `artifacts/05_segment_index.jsonl`
- stage 05 builds phrase-aligned windows from the first detected downbeat,
  then drops low-quality candidates using visibility, mel-energy, and motion-activity gates

`stage_08_assemble`
- input: segments + audio index + pose index
- output: per-segment mel/pose arrays, per-segment trajectory JSON under
  `output/trajectories/`, `dataset/metadata.jsonl`

`stage_06_motion_features`
- input: segments with array paths
- output: motion feature dicts attached to segments, `features/motion/`,
  `artifacts/motion_features.jsonl`

`stage_07_audio_features`
- input: segments + audio index
- output: audio feature dicts attached to segments, `features/segment_audio/`,
  `artifacts/audio_segment_features.jsonl`

`stage_09_cluster`
- input: records with features
- output: records with `cluster_id`, `clusters/assignments.json`,
  `artifacts/09_cluster_report.json`

`stage_10_qa`
- input: records
- output: `artifacts/10_qa_report.json`, `artifacts/10_qa_samples.json`

The CLI then applies:

- `assign_splits()` for video-level train/val/test assignment
- `apply_text_labels()` for weak natural-language labels

Additional downstream commands:

- `build-training-dataset`: materialize fixed-window mel/pose samples under `output/training/`
- `train-baseline`: train the first React-Native-targeted audio-to-pose baseline

## Feature Formulas

Motion features in `src/dance_dataset_builder/features/motion.py`:

- velocity: finite differences over normalized pose coordinates
- acceleration: finite differences over velocity
- speed: L2 norm of velocity per joint
- center-of-mass proxy: midpoint of left and right hip joints
- displacement magnitude: mean per-joint frame-to-frame displacement

Aggregate motion descriptors:

- `lateral_motion`: variance of CoM `x`
- `vertical_motion`: variance of CoM `y`
- `total_motion_energy`: sum of squared per-joint speeds
- `mean_speed`: mean framewise average joint speed
- `speed_variance`: variance of framewise average joint speed
- `movement_density`: fraction of frames with displacement above `0.01`

Body-part descriptors:

- `arm_activity`: mean wrist speed
- `arm_height`: mean wrist height relative to shoulder midpoint
- `leg_activity`: mean ankle speed
- `step_frequency_proxy`: zero-crossing rate of left/right ankle height delta
- `torso_sway`: variance of shoulder-midpoint `x`
- `hip_motion_amplitude`: range of hip-midpoint magnitude

Structure descriptors:

- repetition score from autocorrelation
- left/right alternation
- symmetry score
- stationarity versus travel

Raw-pose / world-space travel features (derived from `AbsoluteTrajectory` hip
midpoints, not from normalized pose):

- `travel_displacement_x`: signed x displacement from first to last frame
- `travel_displacement_y`: signed y displacement from first to last frame
- `travel_displacement_z`: signed z displacement from first to last frame
- `travel_path_length`: total cumulative path length (sum of frame-to-frame
  distances)
- `travel_distance_x`: cumulative absolute x travel
- `travel_distance_y`: cumulative absolute y travel
- `travel_distance_z`: cumulative absolute z travel
- `travel_speed_mean`: mean frame-to-frame travel speed
- `travel_speed_max`: peak frame-to-frame travel speed

These features are non-zero even when the dancer remains stationary relative
to their own body (i.e. normalized-pose travel is zeroed by hip-centering).
They are absent when no raw pose is available for the segment.

Audio segment features in `src/dance_dataset_builder/features/audio_segment.py`:

- `mean_rms_db`: mean mel power in dB
- `mean_energy`: mean linear-power energy over mel bins
- `onset_density`: thresholded onset count divided by segment duration
- `beat_regularity`: std of inter-beat intervals
- `tempo_stability`: `1 / (1 + CV(IBI))`
- `spectral_centroid_mean` and `spectral_centroid_std`
- `spectral_flux_mean` and `spectral_flux_std`
- `n_beats`
- `n_mel_frames`
- `duration`

## Split And Label Semantics

Splits are assigned at the video level to prevent leakage. The splitter uses:

- median segment BPM per video, bucketed by quartile
- dominant `cluster_id` per video
- seeded shuffle with configured split ratios

Weak labels are rule-based summaries derived from motion features and cluster
centroids. They are descriptive metadata, not authoritative annotations.

## Validation Expectations

Routine verification commands:

```bash
uv run pytest tests/
uv run ruff check src tests
uv run mypy src
```

For targeted work, prefer the smallest relevant test module before the full
suite.
