# Segment Review App Design

**Date:** 2026-04-18

**Goal:** Build a post-pipeline interactive local app for reviewing generated dataset segments by seeing, listening to, and confirming each segment without mutating pipeline outputs.

## Summary

The first version should be a segment-first reviewer that opens after the dataset pipeline has already completed. It should treat `output/dataset/metadata.jsonl` as the source of truth, read generated arrays and audio artifacts from `output/`, and store human review decisions separately under `output/artifacts/`.

This keeps the review workflow aligned with the real training unit while avoiding complexity from live pipeline integration or full-video timeline editing.

## Scope

### In Scope

- Local interactive web app
- Post-pipeline usage only
- Segment-first review workflow
- Audio playback for the segment time window
- Pose playback for a segment using saved pose arrays
- Mel spectrogram view for a segment using saved mel arrays
- Segment metadata display
- Filtering and navigation for fast review
- Review annotations stored separately from generated dataset files

### Out of Scope

- Live visualization during pipeline execution
- Full-video review as the primary workflow
- Editing segmentation boundaries
- Rewriting `dataset/metadata.jsonl`
- Training integration
- Multi-user support or remote deployment

## User Workflow

1. Open the local reviewer app after the pipeline finishes.
2. Load segments from `output/dataset/metadata.jsonl`.
3. Filter to a subset such as unreviewed segments, a cluster, or a split.
4. Review one segment at a time:
   - listen to the segment audio
   - watch the pose playback
   - inspect the mel image
   - read timing, cluster, split, BPM, and text summaries
5. Mark the segment as `approved`, `rejected`, or `needs_attention`.
6. Optionally add a short review note.
7. Move quickly through the queue with next/previous and random navigation.

## Architecture

### Recommended Approach

Use a single-page local web app backed by a small Python service. The backend owns disk access, manifest parsing, filtering, clipped audio generation, and annotation persistence. The frontend remains thin and focused on browsing and review actions.

This approach fits the existing Python codebase, keeps artifact access simple, and provides a better long-term UX than notebooks or a desktop GUI.

### Data Sources

- `output/dataset/metadata.jsonl`
- `output/audio/*.wav`
- `output/features/audio/*.npy`
- `output/poses/raw/*.npy`
- `output/poses/normalized/*.npy`

### Review Storage

Store human review decisions in a separate file:

- `output/artifacts/review_annotations.jsonl`

Each record should be keyed by `segment_id` and include:

- `segment_id`
- `status`
- `note`
- `updated_at`

This preserves immutability of generated dataset records and makes reruns easier to reason about.

## Interaction Model

### Primary Screen

The main screen should present a single segment review surface with:

- audio player for the segment
- pose animation panel
- mel panel
- metadata panel
- review action controls

### Filters

Support these filters in the first cut:

- split
- cluster
- video
- BPM range
- review status
- unreviewed only

### Navigation

Support:

- next
- previous
- random in current filter

Keyboard-first interaction is preferred for rapid review.

## Backend Responsibilities

- load and index `metadata.jsonl`
- merge in optional review annotations
- filter and paginate segments
- serve a segment detail payload
- resolve file paths safely under the configured output root
- provide segment-scoped audio playback derived from the parent WAV and segment timing
- read mel and pose arrays and convert them into frontend-friendly payloads
- persist review annotations

## Frontend Responsibilities

- display filter controls and a review queue
- render segment metadata
- play clipped audio
- animate pose frames
- render mel data
- capture review actions and notes
- reflect missing-asset errors at the panel level without crashing the whole page

## Error Handling

- Missing asset paths should mark only the affected panel as unavailable.
- Invalid or unreadable mel or pose arrays should show a clear panel error.
- If `review_annotations.jsonl` does not exist, the app should behave as if no segments are reviewed yet.
- If old annotations reference unknown `segment_id` values after a pipeline rerun, they should be ignored.

## Testing Strategy

### Backend

- manifest loading
- filter application
- annotation read/write
- missing file behavior
- segment detail response shape
- audio clipping path resolution

### Integration

- serve a fixture manifest and annotations file
- verify one segment detail request returns metadata plus asset payloads or clear panel errors

### Frontend

Keep frontend logic thin so most behavior is covered by backend tests. Add targeted UI tests only for critical review actions if needed.

## Rationale

Segment-first review is the best initial cut because the segment is the actual training unit, the artifacts already exist in `output/`, and the workflow directly supports the human confirmation loop: see, listen, and confirm.
