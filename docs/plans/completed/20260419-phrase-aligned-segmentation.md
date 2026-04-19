# Phrase-Aligned Music Segmentation

## Overview

Replace the current mechanical beat-window segmentation (sliding 8-beat tiles from beat 0) with
phrase-aligned segmentation using madmom downbeat detection and chroma-based phrase length
auto-detection. Segments will align to musical phrase boundaries (теория квадратов), with phrase
length auto-detected per song and tiling starting from the first true downbeat.

Adds two new quality filters (audio energy, motion activity) to ensure every training example
contains both active music and active movement — critical for the generative dance model downstream.

## Context (from discovery)

- **Files involved**: `audio/features.py`, `domain/models.py`, `config/schema.py`,
  `configs/v1.yaml`, `segmentation/segmenter.py`, `segmentation/filter.py`,
  `pipelines/stage_02_audio.py`, `pipelines/stage_05_segment.py`
- **Tests to update**: `tests/audio/test_features.py`, `tests/domain/test_models.py`,
  `tests/config/test_loader.py`, `tests/segmentation/test_segmenter.py`,
  `tests/segmentation/test_filter.py`, `tests/pipelines/test_stage_02.py`,
  `tests/pipelines/test_stage_05.py`
- **New dependency**: madmom (downbeat detection via `DBNDownBeatTrackingProcessor`)
- **numpy compatibility note**: madmom requires numpy < 2.0; pin `numpy>=1.24,<2.0` in pyproject.toml
- **Python 3.10 compatibility**: madmom 0.16.1 uses `collections.Callable` removed in 3.10; install
  from git: `madmom @ git+https://github.com/CPJKU/madmom.git` or add compatibility shim at import

## Development Approach

- **Testing approach**: Regular (code first, then tests)
- Complete each task fully before moving to the next
- Every task must include new/updated tests before moving on
- All tests must pass before starting the next task

## Solution Overview

1. madmom `DBNDownBeatTrackingProcessor` detects downbeat timestamps (beat 1 of each bar)
2. Chroma autocorrelation at bar level detects dominant phrase length in `[2, 4, 8]` bars per song;
   fallback to config default if confidence is low
3. `segment_video_by_phrases()` tiles segments from the first downbeat using phrase-length steps
4. `filter_segment()` gains two new gates: mel energy check (no intros/silence) and motion
   activity check (no static standing frames) — both needed for clean music↔movement training pairs

## Technical Details

**Config changes** (SegmentationConfig):
- Remove: `beats_per_segment`, `stride`
- Add: `phrase_detection_fallback_bars: int = 4`, `stride_phrases: int = 1`,
  `min_mel_energy_db: float = -40.0`, `min_motion_activity: float = 0.02`

**AudioFeatures new fields**:
- `downbeat_timestamps: list[float]` — timestamps of bar-1 beats
- `bars_per_phrase: int` — auto-detected phrase length in bars for this song

**Energy filter**: slice the per-video mel array (already saved, shape `[mel_frames, mel_bins]`)
using `time_start`/`time_end` converted to mel frames via `sr / hop_length` — NOT `frame_start/end`
which are video frames (fps-based, different index space). Mean dB → reject if below `min_mel_energy_db`.

**Motion activity filter**: from `pose_raw` slice, compute mean L2 frame-to-frame displacement
across all joints → reject if below `min_motion_activity`.

## Implementation Steps

### Task 1: Add madmom dependency

**Files:**
- Modify: `pyproject.toml`

- [x] add madmom via git ref to `dependencies` (fixes Python 3.10 `collections.Callable` issue):
  `"madmom @ git+https://github.com/CPJKU/madmom.git"`
- [x] pin `"numpy>=1.24,<2.0"` (madmom incompatible with numpy 2.x)
- [x] add `madmom` to mypy `[[tool.mypy.overrides]]` ignore list in `pyproject.toml`
- [x] run `uv sync` to verify resolution
- [x] run `uv run pytest tests/audio/ -q` — existing tests must still pass

### Task 2: Update SegmentationConfig

**Files:**
- Modify: `src/dance_dataset_builder/config/schema.py`
- Modify: `configs/v1.yaml`
- Modify: `tests/config/test_loader.py`

- [x] in `SegmentationConfig`: remove `beats_per_segment` and `stride` fields and their validators
- [x] add `phrase_detection_fallback_bars: int = 4` with positive-int validator
- [x] add `stride_phrases: int = 1` with positive-int validator
- [x] add `min_mel_energy_db: float = -40.0` (no constraint — dB can be negative)
- [x] add `min_motion_activity: float = 0.02` with non-negative validator
- [x] update `configs/v1.yaml` segmentation section: remove old keys, add new ones
- [x] update `tests/pipelines/test_stage_05.py` fixtures to use new config fields (removes
  forward-breakage — stage_05 tests use `SegmentationConfig`, so must be fixed here)
- [x] write tests: valid config loads correctly with new fields
- [x] write tests: invalid values (zero stride, negative fallback) raise ValidationError
- [x] run `uv run pytest tests/config/ tests/pipelines/test_stage_05.py -q` — must pass

### Task 3: Update AudioFeatures domain model

**Files:**
- Modify: `src/dance_dataset_builder/domain/models.py`
- Modify: `tests/domain/test_models.py`

- [x] add `downbeat_timestamps: list[float] = []` to `AudioFeatures`
- [x] add `bars_per_phrase: int = 4` to `AudioFeatures`
- [x] add `bars_per_phrase: int | None = None` to `Segment` (optional trace metadata)
- [x] verify existing `AudioFeatures` serialisation round-trips still work (new fields have defaults)
- [x] write tests: `AudioFeatures` with and without downbeat fields serialises/deserialises correctly
- [x] run `uv run pytest tests/domain/ -q` — must pass

### Task 4: Add downbeat detection and phrase length functions

**Files:**
- Modify: `src/dance_dataset_builder/audio/features.py`
- Modify: `tests/audio/test_features.py`

- [x] add `compute_downbeat_features(waveform, sr) -> dict` using madmom
  `DBNDownBeatTrackingProcessor`; returns `{"downbeat_timestamps": list[float]}`
- [x] add `detect_phrase_length(downbeat_timestamps, waveform, sr, fallback_bars) -> int`
  using chroma autocorrelation: compute chroma frames, aggregate per bar, autocorrelate,
  find first peak in `[2, 4, 8]`, return fallback if peak confidence < 0.3
- [x] (madmom mypy override already added in Task 1)
- [x] write unit tests for `compute_downbeat_features` with a synthetic 4/4 waveform
- [x] write unit tests for `detect_phrase_length`: 4-bar phrase, 8-bar phrase, fallback case
- [x] run `uv run pytest tests/audio/ -q` — must pass

### Task 5: Update stage_02 to call downbeat detection

**Files:**
- Modify: `src/dance_dataset_builder/pipelines/stage_02_audio.py`
- Modify: `tests/pipelines/test_stage_02.py`

- [x] in `process_video_audio()`: call `compute_downbeat_features(waveform, sr)` after beat features
- [x] call `detect_phrase_length(downbeat_timestamps, waveform, sr, fallback_bars=4)` — use
  hardcoded fallback here (config doesn't reach this function; phrase_detection_fallback_bars
  comes from SegmentationConfig, not BeatTrackingConfig — pass it as parameter)
- [x] populate `downbeat_timestamps` and `bars_per_phrase` on returned `AudioFeatures`
- [x] update stage_02 function signature to accept `seg_config` or just `fallback_bars: int`
  and pass from `PipelineConfig`
- [x] write tests: `process_video_audio` returns `AudioFeatures` with non-empty
  `downbeat_timestamps` and valid `bars_per_phrase`
- [x] write tests: madmom failure (empty audio) falls back gracefully — `downbeat_timestamps=[]`,
  `bars_per_phrase=fallback`
- [x] run `uv run pytest tests/pipelines/test_stage_02.py -q` — must pass

### Task 6: Add phrase-based segmenter

**Files:**
- Modify: `src/dance_dataset_builder/segmentation/segmenter.py`
- Modify: `tests/segmentation/test_segmenter.py`

- [x] add `segment_video_by_phrases(grid, audio_features, video_id, stride_phrases) -> list[Segment]`
- [x] logic: group `downbeat_timestamps` into phrases of `bars_per_phrase` bars each; tile from
  first downbeat with `stride_phrases` phrase step; map phrase boundaries to beat indices via
  `AlignmentGrid`; populate `bars_per_phrase` on each `Segment`
- [x] handle edge case: `downbeat_timestamps` empty → fall back to first beat as start
- [x] keep old `segment_video()` intact (do not delete — tests reference it)
- [x] write tests: phrase-length=4 bars produces segments starting at downbeats
- [x] write tests: stride_phrases=2 produces 50% overlap
- [x] write tests: empty downbeats falls back to beat 0
- [x] run `uv run pytest tests/segmentation/test_segmenter.py -q` — must pass

### Task 7: Add energy and motion quality filters

**Files:**
- Modify: `src/dance_dataset_builder/segmentation/filter.py`
- Modify: `tests/segmentation/test_filter.py`

- [x] extend `filter_segment()` signature:
  `mel_array: np.ndarray | None = None, sr: int = 22050, hop_length: int = 512`
- [x] add mel energy gate: compute mel frame indices from `segment.time_start/time_end` using
  `mel_frame = int(t * sr / hop_length)`, slice `mel_array`, take mean dB, reject if below
  `config.min_mel_energy_db`; skip gate if `mel_array is None`
- [x] add motion activity gate: from `pose_raw` slice, compute frame-to-frame L2 displacement
  averaged over all joints and all frames; reject if below `config.min_motion_activity`
- [x] write tests: segment with low mel energy is rejected
- [x] write tests: segment with high energy but static pose is rejected
- [x] write tests: `mel_array=None` skips energy gate (backward compat)
- [x] run `uv run pytest tests/segmentation/test_filter.py -q` — must pass

### Task 8: Update stage_05 to use phrase segmenter and new filters

**Files:**
- Modify: `src/dance_dataset_builder/pipelines/stage_05_segment.py`
- Modify: `tests/pipelines/test_stage_05.py`

- [x] in `process_video_segments()`: replace `segment_video()` call with
  `segment_video_by_phrases()`
- [x] load mel array from `af.mel_path` (`np.load`) and pass to `filter_segment()` as `mel_array`
- [x] pass `sr=af.sample_rate` and `hop_length=config.beat_tracking.hop_length` to `filter_segment()`
- [x] pass `config.segmentation.stride_phrases` to new segmenter
- [x] update tests to reflect phrase-aligned output (segments start at downbeats)
- [x] run `uv run pytest tests/pipelines/test_stage_05.py -q` — must pass

### Task 9: Verify acceptance criteria

- [x] run full test suite: `uv run pytest`
- [x] run lint: `uv run ruff check src tests`
- [x] run type check: `uv run mypy src`
- [x] manual smoke: run `uv run dance-pipeline --config configs/v1.yaml` on one sample video,
  inspect segment timestamps against song structure (skipped - requires manual listening/inspection)

### Task 10: Update documentation

**Files:**
- Modify: `docs/developer.md` (if segmentation section exists)
- Move: this plan → `docs/plans/completed/`

- [x] update `docs/developer.md` segmentation section if it describes the old beat-window approach
- [x] move this plan to `docs/plans/completed/20260419-phrase-aligned-segmentation.md`

## Post-Completion

**Manual verification**:
- Listen to 2-3 segmented clips and confirm segment boundaries fall on musical phrase starts
- Verify that intro segments (first ~8 bars) are filtered out by the energy/motion gates
- Check `bars_per_phrase` values in `05_segment_index.jsonl` match expected phrase structure for
  known songs

**Downstream note**:
- `Segment.beat_start` / `beat_end` semantics unchanged — still beat indices into the video's
  beat list; now they just happen to align to phrase boundaries
- Review app will automatically show the new, phrase-aligned segments with no changes needed
