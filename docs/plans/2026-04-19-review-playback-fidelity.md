# Review Playback Fidelity Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make the review page faithfully represent real segment timing by default, with synchronized pose, audio, and mel playback plus lightweight inspection controls.

**Architecture:** Extend the review backend to expose timing-aware segment detail payloads and a true clipped-audio default asset. Refactor the frontend so one shared segment clock drives pose frame selection, mel playhead position, and audio synchronization, while optional inspection toggles add slow playback, frame stepping, and parent-track context without replacing the default path.

**Tech Stack:** Python 3.10+, NumPy, stdlib wave/io helpers or equivalent Python audio clipping utilities already available in-project, existing review HTTP server, plain HTML/CSS/JavaScript, pytest.

---

### Task 1: Add failing backend tests for timing-aware review payloads

**Files:**
- Modify: `tests/review/test_server.py`
- Modify: `tests/review/test_audio_clip.py`
- Modify: `tests/review/test_assets.py`

**Step 1: Write the failing tests**

```python
def test_segment_detail_endpoint_includes_timing_metadata(tmp_path: Path) -> None:
    response = client.get("/api/segments/seg1")
    payload = response.json()
    assert payload["audio"]["duration"] == 1.0
    assert payload["audio"]["clip_url"] == "/api/audio/seg1"
    assert payload["audio"]["context_url"] == "/api/audio/vid1/context"
    assert payload["assets"]["pose"]["fps"] == 2.0
    assert payload["assets"]["mel"]["seconds_per_column"] > 0
```

```python
def test_build_audio_clip_creates_segment_scoped_clip(tmp_path: Path) -> None:
    clip = build_audio_clip(record, output_root=tmp_path)
    assert clip.duration == 1.25
    assert clip.path.name == "seg1.wav"
```

```python
def test_load_segment_assets_includes_pose_and_mel_timing_metadata(tmp_path: Path) -> None:
    result = load_segment_assets(record, output_root=tmp_path)
    assert result.pose.fps == 2.0
    assert result.mel.seconds_per_column > 0
```

**Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/review/test_server.py tests/review/test_audio_clip.py tests/review/test_assets.py -v`
Expected: FAIL because timing metadata and clipped audio behavior are not implemented.

**Step 3: Write minimal implementation**

Add test cases that prove the backend contract needed by the shared frontend clock:
- clipped segment audio is distinct from the parent WAV
- pose payload includes explicit timing metadata
- mel payload includes explicit time resolution

**Step 4: Run tests to verify the new failures are the expected ones**

Run: `uv run pytest tests/review/test_server.py tests/review/test_audio_clip.py tests/review/test_assets.py -v`
Expected: FAIL only on the newly added expectations.

**Step 5: Commit**

```bash
git add tests/review/test_server.py tests/review/test_audio_clip.py tests/review/test_assets.py
git commit -m "test: add review playback fidelity coverage"
```

### Task 2: Implement timing metadata and clipped segment audio in the backend

**Files:**
- Modify: `src/dance_dataset_builder/review/models.py`
- Modify: `src/dance_dataset_builder/review/assets.py`
- Modify: `src/dance_dataset_builder/review/audio_clip.py`
- Modify: `src/dance_dataset_builder/review/server.py`
- Test: `tests/review/test_server.py`
- Test: `tests/review/test_audio_clip.py`
- Test: `tests/review/test_assets.py`

**Step 1: Write the failing implementation-facing test**

```python
def test_audio_endpoint_serves_segment_clip_not_parent_wav(tmp_path: Path) -> None:
    response = client.get("/api/audio/seg1")
    assert response.status_code == 200
    assert response.body != parent_wav_bytes
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/review/test_audio_clip.py::test_build_audio_clip_creates_segment_scoped_clip tests/review/test_server.py::test_audio_endpoint_serves_segment_clip_not_parent_wav -v`
Expected: FAIL because the endpoint still serves the full parent WAV.

**Step 3: Write minimal implementation**

Implement backend support for:
- clipped segment WAV generation or materialization under a review-safe artifact path
- audio payload fields for `clip_url`, `context_url`, `time_start`, `time_end`, and `duration`
- pose payload timing metadata such as `fps`
- mel payload timing metadata such as `seconds_per_column`

Keep panel-level errors explicit if any timing data cannot be derived safely.

**Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/review/test_server.py tests/review/test_audio_clip.py tests/review/test_assets.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/dance_dataset_builder/review/models.py src/dance_dataset_builder/review/assets.py src/dance_dataset_builder/review/audio_clip.py src/dance_dataset_builder/review/server.py tests/review/test_server.py tests/review/test_audio_clip.py tests/review/test_assets.py
git commit -m "feat: add timing-aware review payloads"
```

### Task 3: Add failing UI tests or fixture assertions for synchronized controls

**Files:**
- Modify: `tests/review/test_server.py`
- Modify: `src/dance_dataset_builder/review/static/index.html`

**Step 1: Write the failing test**

```python
def test_root_serves_sync_controls_and_inspection_toggles(tmp_path: Path) -> None:
    response = client.get("/")
    assert 'id="play-button"' in response.text
    assert 'id="rate-select"' in response.text
    assert 'id="step-forward-button"' in response.text
    assert 'id="audio-context-toggle"' in response.text
    assert 'id="mel-technical-toggle"' in response.text
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/review/test_server.py::test_root_serves_sync_controls_and_inspection_toggles -v`
Expected: FAIL because the current page only has previous/next/random controls.

**Step 3: Write minimal implementation**

Update the expected HTML contract for the new playback controls before changing JavaScript behavior.

**Step 4: Run test to verify the failure is specific**

Run: `uv run pytest tests/review/test_server.py::test_root_serves_sync_controls_and_inspection_toggles -v`
Expected: FAIL only on missing control IDs.

**Step 5: Commit**

```bash
git add tests/review/test_server.py
git commit -m "test: define synced review control shell"
```

### Task 4: Refactor the review page to use a shared segment clock

**Files:**
- Modify: `src/dance_dataset_builder/review/static/index.html`
- Modify: `src/dance_dataset_builder/review/static/app.css`
- Modify: `src/dance_dataset_builder/review/static/app.js`
- Test: `tests/review/test_server.py`

**Step 1: Write the failing regression-oriented test**

```python
def test_root_shell_mentions_segment_timeline_not_view_only(tmp_path: Path) -> None:
    response = client.get("/")
    assert "Segment Timeline" in response.text
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/review/test_server.py::test_root_shell_mentions_segment_timeline_not_view_only -v`
Expected: FAIL because the current shell has no shared playback timeline.

**Step 3: Write minimal implementation**

Refactor the frontend so:
- one state object owns `currentTime`, `duration`, `isPlaying`, `playbackRate`, and `loop`
- pose rendering selects frames by time instead of incrementing by repaint
- audio playback updates and follows the shared timeline
- mel renders a synced playhead and uses a more stable default intensity mapping
- inspection controls expose slow playback, frame stepping, context audio, and technical mel mode

Keep navigation controls for segment-to-segment review intact.

**Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/review/test_server.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/dance_dataset_builder/review/static/index.html src/dance_dataset_builder/review/static/app.css src/dance_dataset_builder/review/static/app.js tests/review/test_server.py
git commit -m "feat: sync review playback to segment timeline"
```

### Task 5: Add regression coverage for the current fast-pose failure mode

**Files:**
- Modify: `src/dance_dataset_builder/review/static/app.js`
- Modify: `tests/review/test_server.py`
- Create or Modify: `docs/developer.md`

**Step 1: Write the failing regression test**

```python
def test_segment_detail_payload_supports_time_based_pose_selection(tmp_path: Path) -> None:
    payload = client.get("/api/segments/seg1").json()
    assert payload["assets"]["pose"]["fps"] is not None
```

Add a developer note expectation if appropriate:

```python
assert "shared segment clock" in Path("docs/developer.md").read_text(encoding="utf-8")
```

**Step 2: Run tests to verify they fail where expected**

Run: `uv run pytest tests/review/test_server.py -v`
Expected: Any remaining failures point to missing or incomplete time-based playback assumptions.

**Step 3: Write minimal implementation**

Tighten the frontend timing logic and add a short developer note describing:
- why `requestAnimationFrame` cannot be the source of pose timing
- which payload fields are required for synchronized review playback

**Step 4: Run targeted tests to verify they pass**

Run: `uv run pytest tests/review/test_server.py tests/review/test_audio_clip.py tests/review/test_assets.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/dance_dataset_builder/review/static/app.js tests/review/test_server.py tests/review/test_audio_clip.py tests/review/test_assets.py docs/developer.md
git commit -m "test: lock in review playback timing behavior"
```

### Task 6: Run final verification for the review stack

**Files:**
- Modify: none unless verification exposes defects
- Test: `tests/review/test_server.py`
- Test: `tests/review/test_audio_clip.py`
- Test: `tests/review/test_assets.py`

**Step 1: Run focused review tests**

Run: `uv run pytest tests/review/test_server.py tests/review/test_audio_clip.py tests/review/test_assets.py -v`
Expected: PASS

**Step 2: Run broader regression tests around review entrypoints**

Run: `uv run pytest tests/review -v`
Expected: PASS

**Step 3: Smoke the CLI review path if present**

Run: `uv run pytest tests/test_cli.py -v`
Expected: PASS or clear unrelated existing failures only.

**Step 4: Document any remaining risks**

Capture open questions such as:
- exact pose FPS derivation if source frame timestamps are unavailable
- whether clipped WAV generation should be cached or recomputed
- whether mel scaling should eventually support cross-segment comparability

**Step 5: Commit**

```bash
git add docs/developer.md
git commit -m "chore: verify review playback fidelity changes"
```
