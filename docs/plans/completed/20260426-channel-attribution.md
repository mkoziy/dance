# Channel Attribution for Subfolder Video Detection

## Overview

Videos downloaded via `channel_download` land in `.videos/<channel>/` subfolders, but the
pipeline currently discards that structure — `VideoMetadata` has no channel field, and the review
UI cannot filter by source channel.

This plan adds `channel: str | None` to `VideoMetadata` only (no changes to `Segment` or
`DatasetRecord`). The review server builds a `video_id → channel` lookup at load time, which
drives a new channel filter in the review UI.

The scanner already uses `rglob` so subfolder detection works today — this change is purely about
attribution and filtering.

## Context

- `src/dance_dataset_builder/domain/models.py` — `VideoMetadata`, `Segment`, `DatasetRecord`
- `src/dance_dataset_builder/pipelines/stage_01_ingest.py` — ingest stage, calls `scan_videos` then `extract_video_metadata`
- `src/dance_dataset_builder/io/scanner.py` — already `rglob`, no change needed
- `src/dance_dataset_builder/review/query.py` — `filter_records`, no channel param yet
- `src/dance_dataset_builder/review/server.py` — `ReviewApp`, manifest load, API routing
- `src/dance_dataset_builder/review/static/index.html` — controls nav, metadata dl
- `src/dance_dataset_builder/review/static/app.js` — segment fetch, metadata rendering
- `tests/pipelines/test_stage_01.py` — existing ingest tests
- `tests/review/test_query.py` — existing filter_records tests
- `tests/review/test_server.py` — existing server tests

## Development Approach

- **Testing approach**: Regular (code first, then tests)
- Complete each task fully before moving to the next
- All tests must pass before starting next task

## Solution Overview

1. `VideoMetadata` gains `channel: str | None = None` — derived from the path's first component
   relative to `video_root` when depth > 1, else `None`
2. Stage 01 applies channel via `model_copy` after `extract_video_metadata` returns
3. `filter_records` gains `channel` and `video_channel` params — pure lookup, no model change
4. Server builds `video_channel: dict[str, str | None]` once at manifest load; adds
   `GET /api/channels` endpoint; passes `?channel=` query param through to `filter_records`
5. UI fetches `/api/channels` on load; renders toggle buttons in the controls nav (hidden when
   ≤1 channel); shows channel in the metadata `<dl>` when non-null

## Technical Details

Channel derivation rule:
```python
def _channel_from_path(video_path: Path, video_root: Path) -> str | None:
    rel = video_path.relative_to(video_root)
    return rel.parts[0] if len(rel.parts) > 1 else None
```

- `.videos/antonperekin/foo.mp4` → `"antonperekin"`
- `.videos/foo.mp4` → `None`
- Existing manifests without the field deserialize fine (optional, default `None`)

`/api/channels` response: `{"channels": ["antonperekin", ...]}` — sorted, non-None values only.

`/api/segments` response augmented with `video_channels` map so the UI can display channel per
record without adding the field to `DatasetRecord`:
```json
{"records": [...], "total": N, "video_channels": {"vid1": "antonperekin", "vid2": null}}
```
UI reads `state.videoChannels[record.video_id]` for the metadata dl channel row.

`filter_records` signature change:
```python
def filter_records(
    records: list[DatasetRecord],
    *,
    video_channel: dict[str, str | None] | None = None,
    channel: str | None = None,
    split: str | None = None,
    ...
) -> list[DatasetRecord]:
```

## Implementation Steps

### Task 1: Add `channel` field to `VideoMetadata` and derive it in stage 01

**Files:**
- Modify: `src/dance_dataset_builder/domain/models.py`
- Modify: `src/dance_dataset_builder/pipelines/stage_01_ingest.py`
- Modify: `tests/pipelines/test_stage_01.py`

- [x] add `channel: str | None = None` to `VideoMetadata` in `domain/models.py`
- [x] add `_channel_from_path(video_path: Path, video_root: Path) -> str | None` to `stage_01_ingest.py`
- [x] after `extract_video_metadata(vpath)` call, apply channel via `meta.model_copy(update={"channel": ...})`
- [x] write tests for `_channel_from_path`: subfolder → name, top-level → None, nested subfolders → first component
- [x] write test verifying `run_stage_01` sets channel on returned `VideoMetadata` for a subfolder video
- [x] run `uv run pytest tests/pipelines/test_stage_01.py tests/domain/ -v --tb=short` — must pass

### Task 2: Add channel filter to `filter_records`

**Files:**
- Modify: `src/dance_dataset_builder/review/query.py`
- Modify: `tests/review/test_query.py`

- [x] add `video_channel: dict[str, str | None] | None = None` and `channel: str | None = None` params to `filter_records`
- [x] implement filter: skip record when `channel` is set and `video_channel.get(record.video_id) != channel`
- [x] when `video_channel` is None and `channel` is set, skip filter (graceful no-op)
- [x] write tests: filter by channel returns only matching records; `None` channel is a no-op; missing video_id in lookup is treated as `None`
- [x] run `uv run pytest tests/review/test_query.py -v --tb=short` — must pass

### Task 3: Server — `video_channel` lookup, `/api/channels`, and `?channel=` query param

**Files:**
- Modify: `src/dance_dataset_builder/review/server.py`
- Modify: `tests/review/test_server.py`

- [x] load `output_root / "artifacts" / "01_video_manifest.jsonl"` at manifest load time to build `self._video_channel: dict[str, str | None]`; if file missing, default to `{}`
- [x] add `GET /api/channels` route: returns `{"channels": sorted(non-None values)}`; returns `{"channels": []}` when `_video_channel` is empty or all channels are None
- [x] in `_list_segments`, extract `channel` from query params, pass `video_channel=self._video_channel, channel=channel` to `filter_records`, and include `"video_channels": {vid: ch}` map in the JSON response alongside `records` and `total`
- [x] write test for `/api/channels` with a manifest containing two channels plus one None-channel video
- [x] write test that `?channel=antonperekin` filters segments correctly end-to-end through the server
- [x] write test that `/api/channels` returns `[]` when all videos have `channel=None`
- [x] run `uv run pytest tests/review/test_server.py -v --tb=short` — must pass

### Task 4: Review UI — channel filter strip and metadata label

**Files:**
- Modify: `src/dance_dataset_builder/review/static/index.html`
- Modify: `src/dance_dataset_builder/review/static/app.js`

- [x] in `index.html`, add `<div id="channel-filter" class="channel-filter" hidden></div>` inside `.controls` nav, after the existing buttons
- [x] in `app.js`, on load fetch `/api/channels`; if `channels.length <= 1`, leave the strip hidden
- [x] if 2+ channels, populate strip with an "All" button plus one `btn btn--ghost` per channel; remove `hidden`
- [x] clicking a channel button sets `state.channelFilter`, re-fetches `/api/segments?channel=...`, resets to index 0
- [x] clicking the active channel (or "All") clears the filter and re-fetches without param
- [x] store `payload.video_channels` from `/api/segments` response into `state.videoChannels`
- [x] in metadata `<dl>` rendering, add a "channel" row using `state.videoChannels[record.video_id]` when non-null
- [x] run `uv run pytest tests/review/ -v --tb=short` — must pass

### Task 5: Verify acceptance criteria

- [x] run full test suite: `uv run pytest -v --tb=short`
- [x] run type check: `uv run mypy src`
- [x] run lint: `uv run ruff check src tests`
- [x] verify `.videos/antonperekin/*.mp4` + `.videos/loose.mp4` → correct channel values in manifest (manual test - skipped)
- [x] verify review app channel filter appears with 2+ channels, hidden with 1 (manual test - skipped)

### Task 6: Cleanup

- [x] move this plan to `docs/plans/completed/`

## Post-Completion

**Manual verification:**
- Start review server (`uv run review`) with a manifest containing both `antonperekin` and a second channel
- Confirm filter strip appears and clicking a channel constrains the segment queue
- Confirm metadata dl shows channel name for subfolder videos and omits it for loose files
