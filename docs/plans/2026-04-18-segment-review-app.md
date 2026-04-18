# Segment Review App Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a local post-pipeline web app that loads generated dataset segments from `output/`, lets a user inspect audio, pose, mel, and metadata for one segment at a time, and saves review annotations separately.

**Architecture:** Add a small Python HTTP backend inside the existing package to read `output/dataset/metadata.jsonl`, derive segment-scoped asset payloads, and persist annotations under `output/artifacts/`. Add a lightweight single-page frontend served by that backend for keyboard-first segment review and filtering.

**Tech Stack:** Python 3.10+, stdlib HTTP or existing Python server code, NumPy, orjson, existing Pydantic models, plain HTML/CSS/JS unless an existing frontend stack is introduced deliberately.

---

### Task 1: Define review annotation schema and storage helpers

**Files:**
- Create: `src/dance_dataset_builder/review/__init__.py`
- Create: `src/dance_dataset_builder/review/models.py`
- Create: `src/dance_dataset_builder/review/store.py`
- Test: `tests/review/test_store.py`

**Step 1: Write the failing test**

```python
def test_load_annotations_returns_empty_when_file_missing(tmp_path):
    store = ReviewStore(tmp_path / "review_annotations.jsonl")
    assert store.load() == {}
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/review/test_store.py::test_load_annotations_returns_empty_when_file_missing -v`
Expected: FAIL because `dance_dataset_builder.review.store` does not exist.

**Step 3: Write minimal implementation**

Create a small annotation model and store helper that:
- returns `{}` when the file is absent
- reads JSONL keyed by `segment_id`
- writes updated annotations back deterministically

**Step 4: Run test to verify it passes**

Run: `pytest tests/review/test_store.py::test_load_annotations_returns_empty_when_file_missing -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tests/review/test_store.py src/dance_dataset_builder/review/__init__.py src/dance_dataset_builder/review/models.py src/dance_dataset_builder/review/store.py
git commit -m "feat: add review annotation storage"
```

### Task 2: Add manifest loader for review records

**Files:**
- Create: `src/dance_dataset_builder/review/manifest.py`
- Test: `tests/review/test_manifest.py`

**Step 1: Write the failing test**

```python
def test_load_manifest_reads_dataset_records(tmp_path):
    path = tmp_path / "metadata.jsonl"
    path.write_text('{"segment_id":"seg1","video_id":"vid1","time_start":0.0,"time_end":1.0,"bpm":120.0,"beat_timestamps":[0.0],"mel_path":"output/features/audio/seg1.npy","pose_raw_path":"output/poses/raw/seg1.npy","pose_norm_path":"output/poses/normalized/seg1.npy"}\n')
    records = load_manifest(path)
    assert records[0].segment_id == "seg1"
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/review/test_manifest.py::test_load_manifest_reads_dataset_records -v`
Expected: FAIL because `load_manifest` does not exist.

**Step 3: Write minimal implementation**

Implement manifest loading that parses `DatasetRecord` JSONL and returns ordered records for the reviewer.

**Step 4: Run test to verify it passes**

Run: `pytest tests/review/test_manifest.py::test_load_manifest_reads_dataset_records -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tests/review/test_manifest.py src/dance_dataset_builder/review/manifest.py
git commit -m "feat: load dataset manifest for review app"
```

### Task 3: Add filter and navigation logic for review queues

**Files:**
- Create: `src/dance_dataset_builder/review/query.py`
- Test: `tests/review/test_query.py`

**Step 1: Write the failing test**

```python
def test_filter_records_can_limit_to_unreviewed_cluster_and_split():
    filtered = filter_records(records, annotations, cluster_id=3, split="train", unreviewed_only=True)
    assert [r.segment_id for r in filtered] == ["seg2"]
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/review/test_query.py::test_filter_records_can_limit_to_unreviewed_cluster_and_split -v`
Expected: FAIL because `filter_records` does not exist.

**Step 3: Write minimal implementation**

Implement pure filtering and queue-order helpers for:
- split
- cluster
- video
- BPM min and max
- review status
- unreviewed only

**Step 4: Run test to verify it passes**

Run: `pytest tests/review/test_query.py::test_filter_records_can_limit_to_unreviewed_cluster_and_split -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tests/review/test_query.py src/dance_dataset_builder/review/query.py
git commit -m "feat: add review queue filtering"
```

### Task 4: Add asset resolution and panel-safe loading helpers

**Files:**
- Create: `src/dance_dataset_builder/review/assets.py`
- Test: `tests/review/test_assets.py`

**Step 1: Write the failing test**

```python
def test_load_segment_assets_reports_missing_pose_without_crashing(tmp_path):
    result = load_segment_assets(record, output_root=tmp_path)
    assert result.pose.error is not None
    assert result.mel.error is None
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/review/test_assets.py::test_load_segment_assets_reports_missing_pose_without_crashing -v`
Expected: FAIL because `load_segment_assets` does not exist.

**Step 3: Write minimal implementation**

Implement helpers that:
- resolve artifact paths under `output_root`
- load mel and pose arrays when present
- return structured per-panel error states when files are missing or invalid

**Step 4: Run test to verify it passes**

Run: `pytest tests/review/test_assets.py::test_load_segment_assets_reports_missing_pose_without_crashing -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tests/review/test_assets.py src/dance_dataset_builder/review/assets.py
git commit -m "feat: add review asset loading helpers"
```

### Task 5: Add segment audio clipping endpoint helper

**Files:**
- Create: `src/dance_dataset_builder/review/audio_clip.py`
- Test: `tests/review/test_audio_clip.py`

**Step 1: Write the failing test**

```python
def test_resolve_audio_clip_request_maps_segment_to_parent_wav(tmp_path):
    clip = build_audio_clip(record, output_root=tmp_path)
    assert clip.time_start == record.time_start
    assert clip.time_end == record.time_end
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/review/test_audio_clip.py::test_resolve_audio_clip_request_maps_segment_to_parent_wav -v`
Expected: FAIL because `build_audio_clip` does not exist.

**Step 3: Write minimal implementation**

Implement logic that locates the parent WAV from `video_id` and returns clip metadata suitable for an HTTP audio response.

**Step 4: Run test to verify it passes**

Run: `pytest tests/review/test_audio_clip.py::test_resolve_audio_clip_request_maps_segment_to_parent_wav -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tests/review/test_audio_clip.py src/dance_dataset_builder/review/audio_clip.py
git commit -m "feat: add segment audio clip helper"
```

### Task 6: Add backend HTTP app for review APIs

**Files:**
- Create: `src/dance_dataset_builder/review/server.py`
- Modify: `src/dance_dataset_builder/cli.py`
- Test: `tests/review/test_server.py`

**Step 1: Write the failing test**

```python
def test_segment_detail_endpoint_returns_record_and_asset_panel_states():
    response = client.get("/api/segments/seg1")
    assert response.status_code == 200
    assert response.json()["record"]["segment_id"] == "seg1"
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/review/test_server.py::test_segment_detail_endpoint_returns_record_and_asset_panel_states -v`
Expected: FAIL because the review server endpoint does not exist.

**Step 3: Write minimal implementation**

Add a small local HTTP app and CLI entrypoint that exposes:
- `GET /api/segments`
- `GET /api/segments/{segment_id}`
- `GET /api/audio/{segment_id}`
- `POST /api/reviews/{segment_id}`
- static frontend assets

**Step 4: Run test to verify it passes**

Run: `pytest tests/review/test_server.py::test_segment_detail_endpoint_returns_record_and_asset_panel_states -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tests/review/test_server.py src/dance_dataset_builder/review/server.py src/dance_dataset_builder/cli.py
git commit -m "feat: add review app backend"
```

### Task 7: Build the minimal single-page review UI

**Files:**
- Create: `src/dance_dataset_builder/review/static/index.html`
- Create: `src/dance_dataset_builder/review/static/app.css`
- Create: `src/dance_dataset_builder/review/static/app.js`
- Test: `tests/review/test_server.py`

**Step 1: Write the failing test**

```python
def test_root_serves_review_app_shell():
    response = client.get("/")
    assert response.status_code == 200
    assert "Segment Review" in response.text
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/review/test_server.py::test_root_serves_review_app_shell -v`
Expected: FAIL because no frontend shell is served.

**Step 3: Write minimal implementation**

Build a thin frontend that:
- loads the queue
- renders one segment
- shows mel, pose, metadata, and audio
- posts review decisions
- supports next, previous, random, and basic filters

**Step 4: Run test to verify it passes**

Run: `pytest tests/review/test_server.py::test_root_serves_review_app_shell -v`
Expected: PASS

**Step 5: Commit**

```bash
git add src/dance_dataset_builder/review/static/index.html src/dance_dataset_builder/review/static/app.css src/dance_dataset_builder/review/static/app.js tests/review/test_server.py
git commit -m "feat: add review app frontend"
```

### Task 8: Add end-to-end fixture coverage for review annotations

**Files:**
- Modify: `tests/review/test_server.py`
- Create: `tests/review/fixtures/metadata.jsonl`
- Create: `tests/review/fixtures/review_annotations.jsonl`
- Create: `tests/review/fixtures/output/`

**Step 1: Write the failing test**

```python
def test_post_review_persists_annotation_and_survives_reload():
    save_response = client.post("/api/reviews/seg1", json={"status": "approved", "note": "looks good"})
    assert save_response.status_code == 200
    refreshed = client.get("/api/segments/seg1")
    assert refreshed.json()["review"]["status"] == "approved"
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/review/test_server.py::test_post_review_persists_annotation_and_survives_reload -v`
Expected: FAIL because review persistence is incomplete.

**Step 3: Write minimal implementation**

Complete annotation persistence and fixture-backed reload coverage.

**Step 4: Run test to verify it passes**

Run: `pytest tests/review/test_server.py::test_post_review_persists_annotation_and_survives_reload -v`
Expected: PASS

**Step 5: Commit**

```bash
git add tests/review/test_server.py tests/review/fixtures/metadata.jsonl tests/review/fixtures/review_annotations.jsonl tests/review/fixtures/output
git commit -m "test: cover review annotation persistence"
```

### Task 9: Document how to launch the review app

**Files:**
- Modify: `README.md`
- Modify: `docs/runbook.md`
- Test: none

**Step 1: Write the failing test**

No automated test. Confirm docs are currently missing a review-app workflow.

**Step 2: Run test to verify it fails**

No command. Manually confirm the docs do not describe launching the reviewer.

**Step 3: Write minimal implementation**

Document:
- the new CLI command
- required output artifacts
- where annotations are stored
- how the app behaves with missing assets

**Step 4: Run test to verify it passes**

Manually read the updated sections for correctness and brevity.

**Step 5: Commit**

```bash
git add README.md docs/runbook.md
git commit -m "docs: add segment review app usage"
```

### Task 10: Run verification and smoke test the app

**Files:**
- Modify: none
- Test: `tests/review/test_store.py`
- Test: `tests/review/test_manifest.py`
- Test: `tests/review/test_query.py`
- Test: `tests/review/test_assets.py`
- Test: `tests/review/test_audio_clip.py`
- Test: `tests/review/test_server.py`

**Step 1: Write the failing test**

No new test. This task verifies the completed implementation.

**Step 2: Run test to verify it fails**

No command.

**Step 3: Write minimal implementation**

No code. Start the app against the current `output/` tree and confirm one segment can be loaded, played, and annotated.

**Step 4: Run test to verify it passes**

Run: `pytest tests/review -v`
Expected: PASS

Run: `python -m dance_dataset_builder.cli review --output-root output`
Expected: local server starts and serves the review app without crashing.

**Step 5: Commit**

```bash
git add .
git commit -m "feat: add post-pipeline segment review app"
```
