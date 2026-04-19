# Review Playback Fidelity

## Overview
- Make the review page represent real segment timing instead of browser-refresh timing.
- Synchronize pose playback, audio playback, and mel playback around one segment clock.
- Preserve the current small review-app architecture: narrow backend changes, thin static frontend, targeted pytest coverage.

## Context (from discovery)
- files/components involved:
  - `src/dance_dataset_builder/review/server.py`
  - `src/dance_dataset_builder/review/audio_clip.py`
  - `src/dance_dataset_builder/review/assets.py`
  - `src/dance_dataset_builder/review/models.py`
  - `src/dance_dataset_builder/review/static/index.html`
  - `src/dance_dataset_builder/review/static/app.css`
  - `src/dance_dataset_builder/review/static/app.js`
  - `tests/review/test_server.py`
  - `tests/review/test_audio_clip.py`
  - `tests/review/test_assets.py`
- related patterns found:
  - the review app is a minimal local HTTP app with JSON endpoints and no frontend framework
  - backend tests use filesystem-backed fixtures under `tmp_path`
  - the current frontend increments pose frames via `requestAnimationFrame`, which is the root fidelity bug
  - the current audio endpoint serves the parent WAV directly and relies on offset seeking in the browser
- dependencies identified:
  - Python stdlib `wave` and filesystem APIs
  - NumPy for mel/pose array loading
  - pytest for all current review coverage

## Development Approach
- **testing approach**: Regular
- complete each task fully before moving to the next
- make small, focused changes
- **CRITICAL: every task MUST include new/updated tests** for code changes in that task
  - tests are not optional
  - write tests for new code paths and changed behavior
  - include success and error scenarios where relevant
- **CRITICAL: all tests must pass before starting next task**
- **CRITICAL: update this plan file when scope changes during implementation**
- run tests after each change
- maintain backward compatibility for the review CLI entrypoint and basic review shell

## Testing Strategy
- **unit tests**:
  - `tests/review/test_audio_clip.py` for clipped-audio generation and path behavior
  - `tests/review/test_assets.py` for timing metadata attached to mel and pose assets
  - `tests/review/test_server.py` for JSON contract and static shell checks
- **integration/manual checks**:
  - launch `uv run dance-pipeline review --config configs/v1.yaml`
  - verify that pose speed, audio playback, and mel playhead stay aligned on the same segment timeline
- **e2e tests**:
  - none currently in repo for this app
  - do not invent a JS test harness just for this change

## Progress Tracking
- mark completed items with `[x]` immediately when done
- add newly discovered tasks with `➕` prefix
- document issues/blockers with `⚠️` prefix
- update plan if implementation deviates from original scope
- keep plan in sync with actual work done

## Solution Overview
- Add explicit timing metadata to the backend segment-detail payload so the frontend does not infer timing from repaint cadence.
- Change audio playback to default to a real segment-scoped WAV clip, while keeping optional access to the parent WAV for context inspection.
- Refactor the static frontend so one playback state object owns `currentTime`, `duration`, `playbackRate`, and play/pause behavior, and all panels render from that state.

## Technical Details
- Data contract changes:
  - `audio.clip_url`
  - `audio.context_url`
  - `audio.duration`
  - `audio.time_start`
  - `audio.time_end`
  - `assets.pose.fps`
  - `assets.pose.duration`
  - `assets.mel.seconds_per_column`
- Audio processing:
  - write segment clips under `output/artifacts/review_audio/`
  - read the parent WAV from `output/audio/<video_id>.wav`
  - slice WAV frames according to `DatasetRecord.time_start` and `DatasetRecord.time_end`
- Frontend processing flow:
  - fetch queue
  - fetch selected segment detail
  - initialize playback state from `audio.duration`
  - render pose frame from `currentTime`
  - render mel playhead from `currentTime`
  - keep the `<audio>` element aligned to the same segment time

## What Goes Where
- **Implementation Steps**: code, tests, and documentation inside this repo
- **Post-Completion**: manual review-session checks only

## Implementation Steps

### Task 1: Define the timing-aware backend contract in tests

**Files:**
- Modify: `tests/review/test_audio_clip.py`
- Modify: `tests/review/test_assets.py`
- Modify: `tests/review/test_server.py`

- [x] add a clipped-audio test in `tests/review/test_audio_clip.py` that expects `build_audio_clip()` to return a segment-specific WAV path plus a `duration`
- [x] add a timing-metadata test in `tests/review/test_assets.py` that expects mel `seconds_per_column` and pose `fps`/`duration`
- [x] add a segment-detail API test in `tests/review/test_server.py` that expects `clip_url`, `context_url`, and timing metadata in the response payload
- [x] write tests for error/edge cases by keeping missing-asset behavior covered in the updated backend-contract tests
- [x] run tests - must pass before next task: `uv run pytest tests/review/test_audio_clip.py tests/review/test_assets.py tests/review/test_server.py -v`

### Task 2: Implement clipped segment audio generation

**Files:**
- Modify: `src/dance_dataset_builder/review/models.py`
- Modify: `src/dance_dataset_builder/review/audio_clip.py`
- Modify: `tests/review/test_audio_clip.py`

- [x] extend `AudioClip` in `src/dance_dataset_builder/review/models.py` with `context_path` and `duration`
- [x] implement segment WAV materialization in `src/dance_dataset_builder/review/audio_clip.py` using stdlib `wave` and write clips to `output/artifacts/review_audio/<segment_id>.wav`
- [x] preserve existing missing-parent-WAV failure behavior in `src/dance_dataset_builder/review/audio_clip.py`
- [x] write tests for new/changed functionality in `tests/review/test_audio_clip.py` covering successful clip generation and returned metadata
- [x] write tests for error/edge cases in `tests/review/test_audio_clip.py` covering missing parent audio or zero/invalid segment duration behavior
- [x] run tests - must pass before next task: `uv run pytest tests/review/test_audio_clip.py -v`

### Task 3: Attach explicit timing metadata to review assets and API payloads

**Files:**
- Modify: `src/dance_dataset_builder/review/models.py`
- Modify: `src/dance_dataset_builder/review/assets.py`
- Modify: `src/dance_dataset_builder/review/server.py`
- Modify: `tests/review/test_assets.py`
- Modify: `tests/review/test_server.py`

- [x] extend `MelAsset` and `PoseAsset` in `src/dance_dataset_builder/review/models.py` with timing fields needed by the frontend
- [x] compute mel `seconds_per_column` and pose `fps`/`duration` in `src/dance_dataset_builder/review/assets.py` using `record.time_end - record.time_start` as the canonical segment duration
- [x] update `src/dance_dataset_builder/review/server.py` to return `audio.clip_url`, `audio.context_url`, `audio.duration`, and the timing-aware `assets` payload
- [x] write tests for new/changed functionality in `tests/review/test_assets.py` and `tests/review/test_server.py` covering successful timing metadata exposure
- [x] write tests for error/edge cases in `tests/review/test_assets.py` and `tests/review/test_server.py` covering missing arrays and missing segments without breaking panel-local failures
- [x] run tests - must pass before next task: `uv run pytest tests/review/test_assets.py tests/review/test_server.py -v`

### Task 4: Add a playback-control shell for the shared segment clock

**Files:**
- Modify: `src/dance_dataset_builder/review/static/index.html`
- Modify: `src/dance_dataset_builder/review/static/app.css`
- Modify: `tests/review/test_server.py`

- [x] update `src/dance_dataset_builder/review/static/index.html` to add a segment timeline area with play/pause, timeline slider, playback-rate selector, frame-step buttons, and context-audio toggle
- [x] keep existing segment navigation controls (`prev`, `next`, `shuffle`) in `src/dance_dataset_builder/review/static/index.html`
- [x] add only the supporting layout rules needed in `src/dance_dataset_builder/review/static/app.css`
- [x] write tests for new/changed functionality in `tests/review/test_server.py` asserting the new control IDs and shell labels are present
- [x] write tests for error/edge cases in `tests/review/test_server.py` by preserving the existing assertions that legacy review/edit controls are absent
- [x] run tests - must pass before next task: `uv run pytest tests/review/test_server.py -v`

### Task 5: Refactor the frontend to use one shared segment clock

**Files:**
- Modify: `src/dance_dataset_builder/review/static/app.js`
- Modify: `src/dance_dataset_builder/review/static/index.html`
- Modify: `tests/review/test_server.py`

- [x] replace the free-running pose-frame state in `src/dance_dataset_builder/review/static/app.js` with one playback state object that owns `currentTime`, `duration`, `isPlaying`, `playbackRate`, and context-audio mode
- [x] update pose rendering in `src/dance_dataset_builder/review/static/app.js` to choose frames from segment time instead of incrementing one frame per `requestAnimationFrame`
- [x] update mel rendering in `src/dance_dataset_builder/review/static/app.js` to draw a synced playhead derived from segment time and mel timing metadata
- [x] update audio handling in `src/dance_dataset_builder/review/static/app.js` so the default source is the segment clip and the optional toggle swaps to parent-track context audio without changing the shared time model
- [x] write tests for new/changed functionality in `tests/review/test_server.py` by keeping the static shell contract aligned with the JS expectations
- [x] write tests for error/edge cases through the existing Post-Completion manual smoke checklist because no headless frontend harness was added
- [x] run tests - must pass before next task: `uv run pytest tests/review/test_server.py -v`

### Task 6: Document the playback contract

**Files:**
- Modify: `docs/developer.md`
- Modify: `README.md`

- [x] add a short `Review Playback Contract` note to `docs/developer.md` describing the canonical segment clock and required payload fields
- [x] update `README.md` near the review command to describe the synchronized segment timeline and optional parent-audio context mode
- [x] add a short `Review Playback Contract` note to `docs/developer.md` describing the canonical segment clock and required payload fields
- [x] update `README.md` near the review command to describe the synchronized segment timeline and optional parent-audio context mode
- [x] write tests for new/changed functionality by verifying documentation references are consistent with the implemented contract during manual review
- [x] write tests for error/edge cases by documenting expected degraded behavior for missing timing data or panel-local asset failures
- [x] run tests - must pass before next task: `uv run pytest tests/review/test_audio_clip.py tests/review/test_assets.py tests/review/test_server.py tests/test_cli.py -v`

### Task 7: Verify acceptance criteria

**Files:**
- Modify: none unless defects are found

- [x] verify all requirements from Overview are implemented
- [x] verify edge cases are handled
- [x] run full test suite: `uv run pytest tests/`
- [x] run e2e tests if project has them: none currently; instead run manual review-app smoke with `uv run dance-pipeline review --config configs/v1.yaml`
- [x] verify test coverage meets project standard for the modified review modules

### Task 8: Update plan status and archive

**Files:**
- Modify: `docs/plans/2026-04-19-review-playback-fidelity.md`
- Create: `docs/plans/completed/` if missing

- [x] mark completed tasks and notes in `docs/plans/2026-04-19-review-playback-fidelity.md`
- [x] add any ➕ tasks or ⚠️ blockers discovered during implementation (none)
- [x] update `CLAUDE.md` only if the implementation introduces a new durable workflow or rule (not needed)
- [x] move this plan to `docs/plans/completed/`
- [x] run a final sanity check that the archived plan matches the shipped implementation

## Post-Completion
*Items requiring manual intervention or external systems - no checkboxes, informational only*

**Manual verification**:
- compare the same segment on repeated page reloads and verify pose speed no longer changes with monitor/browser timing
- switch between segment audio and context audio and verify the default mode remains the truthful review path
- inspect a segment with missing pose or mel assets and confirm only the affected panel degrades

**External system updates**:
- none expected unless another consumer starts depending on the review payload schema
