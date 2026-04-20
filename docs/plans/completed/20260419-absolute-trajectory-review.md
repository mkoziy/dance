# Absolute Trajectory Review And Dataset Plan

## Overview
- Preserve frame-level absolute trajectory as a first-class segment signal alongside the existing normalized pose representation.
- Make the review UI show whole-body travel in `x`, `y`, and `z` by default while retaining a body-centered inspection mode.
- Keep existing normalized-pose motion features for relative/body-shape analysis, and add raw-pose travel features for downstream consumers that need global movement semantics.

## Context (from discovery)
- files/components involved: `src/dance_dataset_builder/domain/models.py`, `src/dance_dataset_builder/dataset/assembler.py`, `src/dance_dataset_builder/features/motion.py`, `src/dance_dataset_builder/review/assets.py`, `src/dance_dataset_builder/review/models.py`, `src/dance_dataset_builder/review/server.py`, `src/dance_dataset_builder/review/static/app.js`
- related patterns found: segment records already store both `pose_raw_path` and `pose_norm_path`; the review API currently loads normalized pose by default and only falls back to raw pose if normalized is unavailable
- dependencies identified: segment metadata assembly, motion feature generation, review API payloads, browser rendering logic, review/backend tests
- repo state note: the review app files already have local uncommitted changes, so implementation must integrate with the current playback-fidelity work rather than overwrite it

## Development Approach
- **testing approach**: Regular
- complete each task fully before moving to the next
- make small, focused changes
- **CRITICAL: every task MUST include new/updated tests** for code changes in that task
  - tests are not optional - they are a required part of the checklist
  - write unit tests for new functions/methods
  - write unit tests for modified functions/methods
  - add new test cases for new code paths
  - update existing test cases if behavior changes
  - tests cover both success and error scenarios
- **CRITICAL: all tests must pass before starting next task** - no exceptions
- **CRITICAL: update this plan file when scope changes during implementation**
- run tests after each change
- maintain backward compatibility for existing dataset consumers where feasible by extending payloads rather than replacing fields

## Testing Strategy
- **unit tests**: required for every task
- verify segment metadata and review payloads expose both raw and normalized pose data paths/fields correctly
- verify absolute trajectory samples match raw hip-midpoint positions frame by frame
- verify travel features are derived from raw pose and remain non-zero when normalized-pose travel is zeroed by hip-centering
- verify the review UI payload and rendering helpers distinguish world-travel view from body-centered view
- **e2e tests**: none currently identified in the repo; rely on targeted review/backend/frontend unit coverage plus manual browser verification

## Progress Tracking
- mark completed items with `[x]` immediately when done
- add newly discovered tasks with ➕ prefix
- document issues/blockers with ⚠️ prefix
- update plan if implementation deviates from original scope
- keep plan in sync with actual work done

## Solution Overview
- Introduce an explicit frame-level `absolute_trajectory` artifact derived from raw pose for each segment, using the hip midpoint in world coordinates plus frame timestamps.
- Preserve `pose_norm` as the body-relative representation and continue using it for existing motion-style features.
- Extend segment/review contracts so the UI can access both world-space travel and body-centered pose views without reconstructing trajectory client-side from all landmarks on every render.
- Update review rendering so world-travel view is the default and depth (`z`) is visually represented, while a toggle allows body-centered inspection.

## Technical Details
- Add a trajectory data structure containing per-frame timestamps and `hip_midpoints_xyz`; optionally include convenience fields such as per-frame displacements and total path length if they reduce duplication in consumers.
- Extend per-segment persistence so trajectory data is materialized next to pose slices and referenced from metadata.
- Split motion feature extraction responsibilities:
  - normalized pose -> relative motion / body activity features
  - raw pose / absolute trajectory -> signed displacement, path length, axis-specific travel, and travel speed metrics
- Update review API responses to return:
  - normalized pose asset
  - raw pose asset or trajectory-backed world-view metadata
  - explicit indication when world-travel rendering is unavailable
- Update browser rendering to project trajectory movement in screen space and use `z` to affect visual depth rather than discarding it.

## What Goes Where
- **Implementation Steps** (`[ ]` checkboxes): code changes, tests, and docs within this repo
- **Post-Completion** (no checkboxes): manual browser validation and any downstream consumer adoption work

## Implementation Steps

### Task 1: Add explicit absolute trajectory models and segment metadata plumbing

**Files:**
- Modify: `src/dance_dataset_builder/domain/models.py`
- Modify: `src/dance_dataset_builder/dataset/assembler.py`
- Modify: `tests/dataset/test_assembler.py`
- Modify: `tests/domain/test_models.py`

- [x] extend segment/domain models with explicit absolute-trajectory fields or artifact references without breaking existing record serialization
- [x] update segment assembly to derive per-segment trajectory data from raw pose slices and persist the metadata needed by downstream consumers
- [x] write tests for model serialization/round-trip with trajectory fields (success cases)
- [x] write tests for segment assembly edge cases such as empty or minimal pose slices
- [x] run tests - must pass before next task

### Task 2: Materialize frame-level absolute trajectory artifacts from raw pose

**Files:**
- Modify: `src/dance_dataset_builder/dataset/assembler.py`
- Modify: `src/dance_dataset_builder/domain/models.py`
- Modify: `tests/dataset/test_assembler.py`

- [x] implement trajectory extraction from raw pose using per-frame hip midpoint world coordinates and aligned frame timestamps
- [x] store trajectory output in a stable per-segment artifact or inline metadata shape that the review API and training consumers can read directly
- [x] write tests for trajectory extraction against deterministic raw-pose fixtures (success cases)
- [x] write tests for error/edge cases such as timestamp length mismatch or missing raw pose data
- [x] run tests - must pass before next task

### Task 3: Add raw-pose travel features alongside normalized-pose motion features

**Files:**
- Modify: `src/dance_dataset_builder/features/motion.py`
- Modify: `tests/features/test_motion.py`
- Modify: `src/dance_dataset_builder/dataset/text_labels.py`
- Modify: `tests/dataset/test_text_labels.py`

- [x] add raw/world-space travel feature computation for signed axis displacement, total path length, axis-specific travel distance, and travel-speed statistics
- [x] integrate travel features into segment motion metadata without regressing existing normalized-pose feature behavior
- [x] update text labeling or other downstream feature consumers to use explicit travel metrics where appropriate
- [x] write tests for new travel features using raw-pose fixtures where normalized pose would incorrectly appear stationary
- [x] write tests for edge/error cases such as too-few frames and all-zero dropout sequences
- [x] run tests - must pass before next task

### Task 4: Extend review asset loading and API contracts for world-travel playback

**Files:**
- Modify: `src/dance_dataset_builder/review/models.py`
- Modify: `src/dance_dataset_builder/review/assets.py`
- Modify: `src/dance_dataset_builder/review/server.py`
- Modify: `tests/review/test_assets.py`
- Modify: `tests/review/test_server.py`

- [x] extend review asset models to expose normalized pose, raw/world-space trajectory metadata, and availability flags explicitly
- [x] update asset loading so the review payload serves both body-centered and world-travel data instead of defaulting silently to one representation
- [x] update the segment detail API response to return the data required for trajectory-aware rendering and depth cues
- [x] write tests for review asset payload success cases with both pose representations available
- [x] write tests for error/edge cases where trajectory/raw pose is missing and the API must degrade explicitly
- [x] run tests - must pass before next task

### Task 5: Render world-space travel and depth in the review UI

**Files:**
- Modify: `src/dance_dataset_builder/review/static/app.js`
- Modify: `src/dance_dataset_builder/review/static/app.css`
- Modify: `src/dance_dataset_builder/review/static/index.html`

- [x] update playback/rendering state to support explicit `world travel view` and `body-centered view`
- [x] implement trajectory-aware pose projection so the stick figure visibly travels across the canvas in `x` and `y`
- [x] incorporate `z` into rendering through depth-sensitive projection/scale cues while keeping playback timing synchronized with the existing shared clock
- [x] add UI controls and labels that make the active view mode and any travel-data degradation explicit
- [x] write tests for new/changed frontend logic (success cases)
- [x] write tests for error/edge cases such as missing trajectory data and body-centered fallback mode
- [x] run tests - must pass before next task

### Task 6: Verify acceptance criteria
- [x] verify all requirements from Overview are implemented
- [x] verify edge cases are handled
- [x] run focused test suite: `uv run pytest tests/domain/test_models.py tests/dataset/test_assembler.py tests/features/test_motion.py tests/dataset/test_text_labels.py tests/review/test_assets.py tests/review/test_server.py`
- [x] run full test suite: `uv run pytest tests/`
- [x] verify test coverage meets project standard

### Task 7: [Final] Update documentation
- [x] update `README.md` if dataset/review contracts changed materially
- [x] update `docs/developer.md` with absolute trajectory and travel-feature semantics
- [x] move this plan to `docs/plans/completed/`

## Post-Completion
*Items requiring manual intervention or external systems - no checkboxes, informational only*

**Manual verification** (if applicable):
- verify in the browser that a segment with obvious left/right travel visibly moves across the canvas
- verify a forward/back example shows meaningful depth change rather than flat playback
- verify the body-centered toggle removes translation while preserving limb motion inspection

**External system updates** (if applicable):
- downstream training or dataset-consuming projects may need to opt into the new trajectory fields/artifacts
- any clustering or labeling analyses outside this repo should be checked for assumptions that motion features are purely normalized-pose based
