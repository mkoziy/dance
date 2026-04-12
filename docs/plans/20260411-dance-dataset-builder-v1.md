# Dance Dataset Builder — V1

## Overview

Build a pipeline that ingests a folder of dance videos and produces training-ready data for a V2 audio-conditioned motion generation model. The pipeline pairs mel spectrogram frames with normalized pose sequences so a downstream model can learn: given a music segment, propose dance movements.

Primary training signal: `(mel_frames, pose_sequence)` per beat-aligned segment.
Secondary signals: aggregate motion/audio features and cluster pseudo-labels for conditioning.

## Context (from discovery)

- **Files/components involved**: new repo, blank slate
- **Related patterns**: MediaPipe Pose, librosa beat tracking, pydantic data models
- **Dependencies**: NumPy, SciPy, librosa, ffmpeg-python, MediaPipe, scikit-learn, pydantic, orjson, tqdm, loguru, pytest

## Development Approach

- **Testing approach**: Regular (code first, then tests per task)
- Complete each task fully before moving to the next
- Make small, focused changes
- **CRITICAL: every task MUST include tests before moving to the next**
- **CRITICAL: all tests must pass before starting next task**
- Run tests after each change

## Testing Strategy

- **Unit tests**: timestamp conversion, segmentation logic, feature computation, schema validation, file naming
- **Integration tests**: run a tiny synthetic fixture video through the full pipeline
- **Regression tests**: freeze expected outputs (record counts, array shapes, stable feature fields) for fixture dataset
- **Failure-path tests**: corrupt video, missing audio, empty pose, NaN features

## Progress Tracking

- Mark completed items with `[x]` immediately when done
- Add newly discovered tasks with ➕ prefix
- Document issues/blockers with ⚠️ prefix

## Solution Overview

Plain Python pipeline with per-stage checkpoint sentinel files. Each stage checks whether its output artifacts exist before running; skips if valid, reruns if missing or `--force` is passed. No scheduler or DAG framework — just Python functions + a CLI orchestrator.

Stages are numbered for sortable ordering:
```
01_video_manifest → 02_audio_extracted → 03_poses_extracted
→ 05_segmented (includes 04_aligned check) → 06_motion_features → 07_audio_features
→ 08_dataset_assembled → 09_clustered → 10_qa
```

Note: Stage 04 (`04_aligned`) is not a standalone artifact-producing stage. The alignment consistency check runs as the first step of stage 05 segmentation. If a video fails alignment, it is flagged and skipped — no `04_aligned.done` sentinel is written. Stage numbers jump from 03 to 05 intentionally so future stages can be inserted without renumbering.

## Technical Details

### Segment data model (central record)

```python
class Segment(BaseModel):
    id: str                      # "vid0001_seg042"
    video_id: str
    beat_start: int
    beat_end: int
    time_start: float
    time_end: float
    frame_start: int
    frame_end: int
    bpm: float
    beat_timestamps: list[float]
    mel_path: str                # features/audio/vid0001_seg042.npy
    pose_raw_path: str           # poses/raw/vid0001_seg042.npy
    pose_norm_path: str          # poses/normalized/vid0001_seg042.npy
    motion_features: dict | None
    audio_features: dict | None
    cluster_id: int | None
    split: str | None            # train/val/test
    qa: QAMetrics | None
```

### Tensor shape conventions

| Array | Shape | Notes |
|---|---|---|
| audio waveform | `[samples]` | mono, 22050 Hz |
| mel spectrogram | `[frames, mel_bins]` | hop_length=512 |
| pose raw | `[frames, 33, 3]` | MediaPipe 33 world landmarks, (x, y, z) in metres, hip-centred |
| pose normalized | `[frames, 33, 3]` | hip-centred, torso-length scale-normalised, (x, y, z) |
| confidence | `[frames, 33]` | visibility per joint |

### Coordinate conventions

- Pose source: `pose_world_landmarks` (MediaPipe 3D world coordinates, NOT normalised image landmarks)
- World space: metric (metres), right-handed, y-up; origin at hip midpoint as provided by MediaPipe
- Normalised pose: hip-midpoint translated to (0, 0, 0), scale = torso length (shoulder–hip distance) = 1.0, all three axes preserved
- Left/right: anatomical (left hand = subject's left)
- Frame index 0 = first decoded frame; timestamp = PTS from FFmpeg decode

### File naming scheme

```
audio/{video_id}.wav
poses/raw/{video_id}.npy           # full video pose sequence
poses/normalized/{video_id}.npy   # full video normalized
poses/raw/{segment_id}.npy        # per-segment slice
poses/normalized/{segment_id}.npy
features/audio/{segment_id}.npy
features/motion/{segment_id}.npy
features/segment_audio/{segment_id}.npy
segments/{video_id}.json
dataset/metadata.jsonl
artifacts/01_video_manifest.jsonl
artifacts/02_audio_index.jsonl
artifacts/03_pose_quality.jsonl
artifacts/05_segment_index.jsonl
artifacts/09_cluster_report.json
artifacts/10_qa_report.json
artifacts/10_qa_samples.json
artifacts/.checkpoints/NN_stage_name.done
clusters/assignments.json
```

### AlignmentGrid

```python
class AlignmentGrid:
    fps: float
    sample_rate: int        # 22050
    hop_length: int         # 512
    frame_timestamps: np.ndarray   # [n_frames] decoded PTS in seconds
    mel_timestamps: np.ndarray     # [n_mel_frames]
    beat_timestamps: np.ndarray    # [n_beats] from librosa

def frames_for_beats(grid, beat_start, beat_end) -> slice
def mel_frames_for_beats(grid, beat_start, beat_end) -> slice
def seconds_to_frame(grid, t: float) -> int
```

Consistency check per video: pose duration vs audio duration within 100ms tolerance. Failures are flagged in `artifacts/03_pose_quality.jsonl` and skipped — never silently corrupted.

## What Goes Where

**Implementation Steps** — tasks achievable in this codebase.
**Post-Completion** — manual testing, downstream changes, deployment.

---

## Implementation Steps

---

### Phase 1 — Make the pipeline real

---

### Task 1: Repo setup

**Files:**
- Create: `pyproject.toml`
- Create: `.pre-commit-config.yaml`
- Create: `src/dance_dataset_builder/__init__.py`
- Create: `src/dance_dataset_builder/config/__init__.py`
- Create: `src/dance_dataset_builder/domain/__init__.py`
- Create: `src/dance_dataset_builder/io/__init__.py`
- Create: `src/dance_dataset_builder/pipelines/__init__.py`
- Create: `src/dance_dataset_builder/audio/__init__.py`
- Create: `src/dance_dataset_builder/pose/__init__.py`
- Create: `src/dance_dataset_builder/segmentation/__init__.py`
- Create: `src/dance_dataset_builder/features/__init__.py`
- Create: `src/dance_dataset_builder/clustering/__init__.py`
- Create: `src/dance_dataset_builder/dataset/__init__.py`
- Create: `src/dance_dataset_builder/utils/__init__.py`
- Create: `tests/__init__.py`
- Create: `configs/v1.yaml` (skeleton)
- Create: `.gitignore`

- [x] create `pyproject.toml` with Python 3.10+, all dependencies, ruff linting, mypy type checking, pytest config
- [x] create `src/dance_dataset_builder/` package tree with empty `__init__.py` files
- [x] create `tests/` directory with `__init__.py`
- [x] create `configs/v1.yaml` skeleton with placeholder config groups
- [x] create `.pre-commit-config.yaml` with ruff + mypy hooks
- [x] create `.gitignore` covering `__pycache__`, `*.pyc`, `.mypy_cache`, `artifacts/`, `data/`, `audio/`, `poses/`, `features/`
- [x] verify `pip install -e ".[dev]"` succeeds
- [x] run `pre-commit run --all-files` — must pass before task 2

---

### Task 2: Core data contracts

**Files:**
- Create: `src/dance_dataset_builder/domain/models.py`
- Create: `tests/domain/test_models.py`

- [x] implement `VideoMetadata` pydantic model (id, path, duration, width, height, fps, codec, has_audio)
- [x] implement `AudioFeatures` pydantic model (video_id, sample_rate, duration, bpm, beat_timestamps, mel_path)
- [x] implement `PoseSequence` pydantic model (video_id, fps, n_frames, frame_timestamps, raw_path, norm_path)
- [x] implement `QAMetrics` pydantic model (visible_joint_ratio, consecutive_dropout_ratio, avg_confidence, feet_visible, torso_visible)
- [x] implement `Segment` pydantic model (all fields from Technical Details above)
- [x] implement `SegmentFeatures` pydantic model (segment_id, motion_features, audio_features)
- [x] implement `ClusterAssignment` pydantic model (segment_id, cluster_id, distance_to_centroid)
- [x] implement `DatasetRecord` pydantic model (full training record merging Segment + features + cluster + split)
- [x] document tensor shape conventions as module-level docstring in `models.py`
- [x] write tests for model construction, validation, and serialization round-trip (orjson)
- [x] write tests for invalid field rejection (wrong types, missing required fields)
- [x] run tests — must pass before task 3

---

### Task 3: Config system

**Files:**
- Create: `src/dance_dataset_builder/config/loader.py`
- Create: `src/dance_dataset_builder/config/schema.py`
- Create: `configs/v1.yaml`
- Create: `tests/config/test_loader.py`

- [x] implement `PipelineConfig` pydantic model with nested groups: ingestion, audio, beat_tracking, pose, segmentation, features, clustering, dataset, reproducibility
- [x] implement `load_config(path: Path) -> PipelineConfig` supporting YAML
- [x] add reproducibility group: random_seed, cluster_seed, deterministic, component_versions dict
- [x] add output_root field used by all stages to resolve artifact paths
- [x] populate `configs/v1.yaml` with sensible defaults (sample_rate=22050, hop_length=512, n_mel_bins=128, beats_per_segment=8, n_clusters=16, etc.); add `downstream.model_target: conditional_transformer` as a documented intent field for V2
- [x] write tests for config loading from YAML
- [x] write tests for config validation (bad values, missing required fields)
- [x] write tests for default values
- [x] run tests — must pass before task 4

---

### Task 4: Video ingestion module

**Files:**
- Create: `src/dance_dataset_builder/io/scanner.py`
- Create: `src/dance_dataset_builder/io/ffprobe.py`
- Create: `src/dance_dataset_builder/pipelines/stage_01_ingest.py`
- Create: `tests/io/test_scanner.py`
- Create: `tests/io/test_ffprobe.py`
- Create: `tests/pipelines/test_stage_01.py`
- Create: `tests/fixtures/` (tiny test video or mock)

- [x] implement `scan_videos(root: Path, extensions: list[str]) -> list[Path]` with recursive glob
- [x] implement `extract_video_metadata(path: Path) -> VideoMetadata` using ffprobe subprocess
- [x] implement validation rules: reject videos with no audio, duration < min_duration, unreadable metadata, fps outside valid range
- [x] implement `run_stage_01(config, output_root) -> list[VideoMetadata]` that writes `artifacts/01_video_manifest.jsonl` and `artifacts/.checkpoints/01_video_manifest.done`
- [x] implement checkpoint check: skip stage if sentinel exists and `--force` not set
- [x] write unit tests for scanner (mock filesystem, extension filtering)
- [x] write unit tests for ffprobe parser (mock subprocess output with real ffprobe JSON fixture)
- [x] write unit tests for validation rules (each rejection condition)
- [x] write integration test: scan a tiny test fixture video, verify manifest written correctly
- [x] run tests — must pass before task 5

---

### Task 5: Audio extraction module

**Files:**
- Create: `src/dance_dataset_builder/audio/extractor.py`
- Create: `src/dance_dataset_builder/audio/features.py`
- Create: `src/dance_dataset_builder/pipelines/stage_02_audio.py`
- Create: `tests/audio/test_extractor.py`
- Create: `tests/audio/test_features.py`
- Create: `tests/pipelines/test_stage_02.py`

- [x] implement `extract_wav(video_path: Path, output_path: Path, sample_rate: int)` using ffmpeg-python (mono, normalized)
- [x] implement `load_waveform(path: Path) -> np.ndarray` with duration check
- [x] implement `compute_mel_spectrogram(waveform, sr, n_mels, hop_length) -> np.ndarray` returning `[frames, mel_bins]`
- [x] implement `compute_onset_features(waveform, sr, hop_length) -> dict` (envelope, peaks, strength stats)
- [x] implement `compute_beat_features(waveform, sr) -> dict` (bpm, beat_timestamps) using librosa.beat.beat_track
- [x] implement `run_stage_02(config, manifest, output_root) -> list[AudioFeatures]` writing WAVs, mel arrays, `artifacts/02_audio_index.jsonl`, checkpoint
- [x] write unit tests for mel computation (shape assertions: `[frames, n_mels]`)
- [x] write unit tests for beat feature extraction (reasonable BPM range 60–200)
- [x] write integration test: extract audio from fixture video, verify WAV + mel array written
- [x] run tests — must pass before task 6

---

### Task 6: Pose extraction module

**Files:**
- Create: `src/dance_dataset_builder/pose/extractor.py`
- Create: `src/dance_dataset_builder/pose/normalizer.py`
- Create: `src/dance_dataset_builder/pose/quality.py`
- Create: `src/dance_dataset_builder/pipelines/stage_03_pose.py`
- Create: `tests/pose/test_extractor.py`
- Create: `tests/pose/test_normalizer.py`
- Create: `tests/pose/test_quality.py`
- Create: `tests/pipelines/test_stage_03.py`

- [x] implement `FrameReader` using cv2/ffmpeg: decode frames, preserve PTS timestamps, support frame subsampling
- [x] implement `extract_pose_sequence(video_path, config) -> tuple[np.ndarray, np.ndarray, np.ndarray]` returning (world keypoints `[F,33,3]` from `pose_world_landmarks`, confidence `[F,33]`, timestamps `[F]`)
- [x] implement missing-frame handling: detector dropout → linear interpolation if gap < threshold, else confidence mask zeros
- [x] implement `normalize_pose(raw: np.ndarray) -> np.ndarray` — hip-midpoint translation to (0,0,0), torso-length scale normalization in all 3 axes, output `[F,33,3]`
- [x] implement `compute_pose_quality(keypoints, confidence) -> QAMetrics`
- [x] implement `run_stage_03(config, manifest, output_root) -> list[PoseSequence]` writing raw/normalized npy files, `artifacts/03_pose_quality.jsonl`, checkpoint
- [x] write unit tests for pose normalization (hip at origin, scale invariance, shape `[F,33,3]`, z-axis preserved)
- [x] write unit tests for quality metrics (visible_joint_ratio, consecutive_dropout)
- [x] write unit tests for missing-frame interpolation
- [x] write integration test: extract pose from fixture video, verify array shapes and normalization
- [x] run tests — must pass before task 7

---

### Task 7: Audio–video alignment layer

**Files:**
- Create: `src/dance_dataset_builder/utils/alignment.py`
- Create: `tests/utils/test_alignment.py`

- [x] implement `AlignmentGrid` dataclass with fps, sample_rate, hop_length, frame_timestamps, mel_timestamps, beat_timestamps
- [x] implement `build_alignment_grid(frame_timestamps, beat_timestamps, sr, hop_length) -> AlignmentGrid`
- [x] implement `frames_for_beats(grid, beat_start, beat_end) -> slice`
- [x] implement `mel_frames_for_beats(grid, beat_start, beat_end) -> slice`
- [x] implement `seconds_to_frame(grid, t) -> int`
- [x] implement `seconds_to_mel_frame(grid, t) -> int`
- [x] implement `check_alignment(grid, audio_duration, pose_duration, tolerance=0.1) -> list[str]` returning list of error strings (empty = ok)
- [x] write unit tests for each helper (known inputs → expected slice indices)
- [x] write unit tests for off-by-one edge cases (last beat, last frame)
- [x] write unit tests for alignment check (duration mismatch detection)
- [x] run tests — must pass before task 8

---

### Task 8: Segmentation module

**Files:**
- Create: `src/dance_dataset_builder/segmentation/segmenter.py`
- Create: `src/dance_dataset_builder/segmentation/filter.py`
- Create: `src/dance_dataset_builder/pipelines/stage_05_segment.py`
- Create: `tests/segmentation/test_segmenter.py`
- Create: `tests/segmentation/test_filter.py`
- Create: `tests/pipelines/test_stage_05.py`

- [x] implement `build_alignment_grid_for_video(audio_features, pose_sequence) -> AlignmentGrid`
- [x] call `check_alignment(grid, ...)` at the start of segmentation — skip video and log warning if errors returned
- [x] implement `segment_video(grid, audio_features, video_metadata, beats_per_segment, stride) -> list[Segment]`
- [x] support overlap modes: no overlap (stride=beats_per_segment), sliding (stride=4), custom stride from config
- [x] assign segment ids as `{video_id}_seg{index:04d}`
- [x] implement `filter_segment(segment, grid, pose_raw, config) -> bool` checking: joint visibility, min duration, beat confidence, dancer visibility
- [x] implement `run_stage_05(config, audio_index, pose_index, output_root) -> list[Segment]` writing per-video segment JSON, `artifacts/05_segment_index.jsonl`, checkpoint
- [x] write unit tests for segmentation logic (correct beat slicing, segment count for known BPM)
- [x] write unit tests for overlap/stride modes
- [x] write unit tests for quality filter (each rejection threshold)
- [x] write integration test: segment fixture video, verify segment count and timestamp correctness
- [x] run tests — must pass before task 9

---

### Task 9: Dataset record writer

**Files:**
- Create: `src/dance_dataset_builder/dataset/assembler.py`
- Create: `src/dance_dataset_builder/dataset/writer.py`
- Create: `src/dance_dataset_builder/pipelines/stage_08_assemble.py`
- Create: `tests/dataset/test_assembler.py`
- Create: `tests/dataset/test_writer.py`
- Create: `tests/pipelines/test_stage_08.py`

- [ ] implement `save_segment_arrays(segment, grid, pose_raw, pose_norm, mel, output_root)` — slice and write `.npy` files, update segment paths; pose stays at video fps, mel stays at its own frame rate — alignment is handled at beat level via `AlignmentGrid`, not by resampling either stream
- [ ] implement `assemble_record(segment, audio_features, pose_sequence) -> DatasetRecord`
- [ ] implement `validate_record(record: DatasetRecord) -> list[str]` — check non-null paths, valid timestamps, non-NaN features
- [ ] implement `write_jsonl(records: list[DatasetRecord], path: Path)` using orjson
- [ ] implement `run_stage_08(config, segments, audio_index, pose_index, output_root)` writing `dataset/metadata.jsonl`, checkpoint
- [ ] write unit tests for array slicing (shape assertions per segment)
- [ ] write unit tests for record validation (each failure condition)
- [ ] write unit tests for JSONL round-trip (write then read, field equality)
- [ ] write integration test: run stages 1–8 on fixture video, verify `dataset/metadata.jsonl` exists with correct record count and shapes
- [ ] run tests — must pass before Phase 2

---

### Phase 2 — Make the dataset useful

---

### Task 10: Motion feature engineering

**Files:**
- Create: `src/dance_dataset_builder/features/motion.py`
- Create: `src/dance_dataset_builder/pipelines/stage_06_motion_features.py`
- Create: `tests/features/test_motion.py`

- [ ] implement kinematic primitives: per-joint velocity, acceleration, CoM proxy, displacement magnitude
- [ ] implement aggregate motion features: lateral motion, vertical motion, total motion energy, mean speed, speed variance, movement density
- [ ] implement body-part features: arm activity, arm height, leg activity, step frequency proxy, torso sway, hip motion amplitude
- [ ] implement structure features: repetition score (autocorrelation), left/right alternation, symmetry score, stationarity vs travel
- [ ] implement feature normalization: z-score + robust scaler, save scaler artifacts to `artifacts/`
- [ ] implement `run_stage_06(config, segments, output_root)` writing `features/motion/`, `artifacts/motion_features.jsonl`, checkpoint
- [ ] write unit tests for kinematic computations (known pose → expected velocity/acceleration)
- [ ] write unit tests for aggregate features (boundary values, all-zero pose)
- [ ] write unit tests for normalization (output range, scaler save/load)
- [ ] run tests — must pass before task 11

---

### Task 11: Audio feature aggregation per segment

**Files:**
- Create: `src/dance_dataset_builder/features/audio_segment.py`
- Create: `src/dance_dataset_builder/pipelines/stage_07_audio_features.py`
- Create: `tests/features/test_audio_segment.py`

- [ ] implement `slice_segment_audio(segment, mel, onset_envelope, beat_timestamps) -> dict` with local mel frames, onset envelope, beat positions
- [ ] implement aggregate audio descriptors: mean RMS/energy, onset density, beat regularity, tempo stability, spectral centroid stats, spectral flux stats
- [ ] implement `run_stage_07(config, segments, audio_index, output_root)` writing `features/segment_audio/`, `artifacts/audio_segment_features.jsonl`, checkpoint
- [ ] write unit tests for segment audio slicing (shape, beat alignment)
- [ ] write unit tests for aggregate descriptors (known signal → expected values)
- [ ] run tests — must pass before task 12

---

### Task 12: Clustering

**Files:**
- Create: `src/dance_dataset_builder/clustering/kmeans.py`
- Create: `src/dance_dataset_builder/clustering/reporter.py`
- Create: `src/dance_dataset_builder/pipelines/stage_09_cluster.py`
- Create: `tests/clustering/test_kmeans.py`

- [ ] implement feature matrix builder: assemble motion features into `[n_segments, n_features]` matrix
- [ ] implement KMeans clustering with configurable k and random seed
- [ ] implement cluster evaluation: count, centroid summary, nearest examples, variance stats per cluster
- [ ] implement `run_stage_09(config, records, output_root)` writing `clusters/assignments.json`, `artifacts/09_cluster_report.json`, updating records with `cluster_id`, checkpoint
- [ ] write unit tests for feature matrix assembly (shape, no NaNs)
- [ ] write unit tests for cluster assignment (every segment assigned, valid cluster_id range)
- [ ] run tests — must pass before task 13

---

### Task 13: QA pipeline

**Files:**
- Create: `src/dance_dataset_builder/pipelines/stage_10_qa.py`
- Create: `tests/pipelines/test_stage_10.py`

- [ ] implement dataset validation: check missing files, broken paths, NaNs, empty segments, bad timestamps, shape mismatches
- [ ] implement statistical QA report: video count, segment count, segment duration histogram, BPM distribution, pose confidence distribution
- [ ] implement spot-check sampler: randomly sample from low confidence, high motion, each cluster, each BPM band
- [ ] implement `run_stage_10(config, records, output_root)` writing `artifacts/10_qa_report.json`, `artifacts/10_qa_samples.json`, checkpoint
- [ ] write unit tests for NaN detection
- [ ] write unit tests for broken path detection
- [ ] write unit tests for sampler (coverage across strata)
- [ ] run tests — must pass before task 13

---

### Task 14: Train/val/test split

**Files:**
- Create: `src/dance_dataset_builder/dataset/splitter.py`
- Create: `tests/dataset/test_splitter.py`

- [ ] implement video-level splitting (not segment-level, to avoid leakage)
- [ ] implement stratification heuristics: balance by BPM quartile, duration bucket, cluster_id distribution (cluster assignments are available at this point)
- [ ] implement `assign_splits(records, config) -> list[DatasetRecord]` updating `split` field
- [ ] write split assignments back to `dataset/metadata.jsonl`
- [ ] write unit tests for no-leakage (no video appears in two splits)
- [ ] write unit tests for stratification (BPM balance within tolerance)
- [ ] write unit tests for split ratio enforcement
- [ ] run tests — must pass before Phase 3

---

### Phase 3 — Make it training-ready

---

### Task 15: Weak text labels

**Files:**
- Create: `src/dance_dataset_builder/dataset/text_labels.py`
- Create: `tests/dataset/test_text_labels.py`

- [ ] implement rule-based segment descriptor from motion features (e.g. "side-to-side movement with moderate arm activity")
- [ ] implement cluster-level descriptor from centroid statistics
- [ ] add `segment_text_summary` and `cluster_text_summary` fields to `DatasetRecord`
- [ ] write updated records to `dataset/metadata.jsonl`
- [ ] write unit tests for descriptor generation (each feature combination → expected text tokens)
- [ ] run tests — must pass before task 16

---

### Task 16: CLI and orchestration

**Files:**
- Create: `src/dance_dataset_builder/cli.py`
- Create: `tests/test_cli.py`

- [ ] implement individual stage CLI commands: `scan-videos`, `extract-audio`, `extract-pose`, `align`, `segment`, `compute-features`, `cluster`, `build-dataset`, `qa`
- [ ] implement `run-all --config configs/v1.yaml` orchestrator that runs all stages in order with checkpoint checks
- [ ] implement `--force` flag to rerun a stage even if checkpoint exists
- [ ] implement `--stage NN` flag to run a specific stage
- [ ] add structured logging per stage: video_id, stage, runtime, warnings, failures using loguru
- [ ] wire all entrypoints in `pyproject.toml` under `[project.scripts]`
- [ ] write unit tests for checkpoint skip logic
- [ ] write unit tests for --force flag behavior
- [ ] write integration test: `run-all` on fixture data produces all expected output files
- [ ] run tests — must pass before task 17

---

### Task 17: Full test suite

**Files:**
- Create: `tests/integration/test_full_pipeline.py`
- Create: `tests/regression/test_fixture_outputs.py`
- Create: `tests/integration/test_failure_paths.py`
- Create: `tests/fixtures/README.md`

- [ ] create a tiny synthetic fixture: 10-second video with audio, known BPM, known pose sequence
- [ ] write regression test: run full pipeline on fixture, assert record count, array shapes, BPM value within tolerance
- [ ] write failure-path tests: corrupt video file, video with no audio track, video producing empty pose sequence, segment with NaN features
- [ ] freeze expected output checksums / shapes for regression fixture in `tests/regression/expected.json`
- [ ] run full test suite — all tests must pass

---

### Task 18: Verify acceptance criteria

**Files:**
- Modify: `dataset/metadata.jsonl` (verify output on real data if available)

- [ ] verify all 10 pipeline stages produce their expected artifacts
- [ ] verify `dataset/metadata.jsonl` records contain all required fields
- [ ] verify `train/val/test` splits have no video-level leakage
- [ ] verify array shapes match documented conventions
- [ ] verify QA report flags bad segments correctly
- [ ] run full test suite: `pytest tests/`
- [ ] run `pre-commit run --all-files` — must pass

---

### Task 19: Documentation

**Files:**
- Create: `README.md`
- Create: `docs/developer.md`
- Create: `docs/runbook.md`

- [ ] write `README.md`: purpose, installation, pipeline stages, output format, example usage
- [ ] write `docs/developer.md`: module contracts, schema definitions, coordinate system, tensor shape conventions, feature formulas
- [ ] write `docs/runbook.md`: how to process new videos, how to rerun one stage, how to inspect failures, how to validate output quality
- [ ] move this plan to `docs/plans/completed/`

---

## Post-Completion

**Manual verification:**
- Run pipeline on a real batch of dance videos (10–50 videos)
- Visually inspect pose stick-figure overlays on sample segments
- Verify BPM detection accuracy on known-tempo music
- Confirm mel arrays load correctly in a minimal PyTorch DataLoader

**V2 integration checklist:**
- Confirm `DatasetRecord.mel_path` arrays are directly consumable as model input (shape `[T_mel, 128]`)
- Confirm `DatasetRecord.pose_norm_path` arrays are directly consumable as training target (shape `[T_pose, 33, 3]`; pose fps and mel fps differ — model DataLoader is responsible for beat-level alignment via segment metadata)
- Confirm `cluster_id` and `split` fields are present in all records
- Confirm no data format changes needed between V1 output and V2 DataLoader
