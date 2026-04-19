# Review Playback Fidelity Design

**Date:** 2026-04-19

**Goal:** Fix the segment review page so pose, audio, and mel views reflect real segment timing by default, while still supporting slower inspection and source-context debugging.

## Summary

The current review page misrepresents segment timing because each panel behaves independently. Pose playback advances one frame per browser repaint, audio seeks within the full parent WAV instead of behaving like a segment clip, and the mel spectrogram uses unstable per-segment scaling that makes it hard to interpret. The result is a review surface that can make valid segments look suspicious even when the underlying pipeline artifacts are correct.

The next version should treat segment time as the source of truth. One shared playback controller should drive pose frame selection, mel playhead position, and default audio playback. Exact timing should be the default review mode. Inspection tools such as slow playback, frame stepping, and parent-track context should be available as explicit secondary controls rather than becoming the main playback path.

## User Intent

The review page is a QA tool, not a presentation layer. Its primary job is to help a human answer:

- does the motion shown by the pose data match the real clip timing?
- does the audio clip correspond to the same segment window?
- does the mel view provide useful evidence about rhythmic or energetic structure?

When the viewer is wrong, trust in the review process collapses. Fidelity therefore matters more than surface polish.

## Problems In The Current Viewer

### Pose

- Playback is driven by `requestAnimationFrame`.
- One pose frame is shown per display refresh instead of per real segment time.
- Higher-refresh displays make the same segment appear even faster.
- Motion trails further exaggerate the feeling of speed.

### Audio

- The default player uses the full parent WAV.
- The UI scrubber reflects the parent file timeline rather than the segment itself.
- Seeking into the parent WAV creates unclear playback state and fragile sync behavior.

### Mel Spectrogram

- The view is painted directly from the segment matrix without a shared time model.
- Intensity is normalized against each segment's local max value.
- Segments with very different absolute energy can look similarly bright.
- The result is technical but not especially useful for fast human review.

## Design Principles

- Real segment time is the canonical playback clock.
- Default review mode must be trustworthy before it is convenient.
- Inspection tools should be additive, not alternate implementations.
- Missing or degraded assets should fail locally at the panel level.
- Backend changes should stay narrow and serve viewer accuracy directly.

## Architecture

### Recommended Approach

Use a shared segment timeline controller in the frontend and provide just enough backend metadata to support accurate time mapping. This keeps the existing review app architecture intact while fixing the real defect: unsynchronized interpretation of segment artifacts.

### Shared Timeline Controller

The frontend should maintain one canonical segment playback state:

- `currentTime`
- `duration`
- `isPlaying`
- `playbackRate`
- `loop`

All media panels derive their state from this controller.

### Panel Synchronization

- Pose panel selects the displayed frame from `currentTime` and pose timing metadata.
- Mel panel draws a playhead based on `currentTime` and mel time resolution.
- Audio defaults to a true clipped segment asset whose timeline runs from `0` to `duration`.
- Parent-audio context mode is secondary and explicitly labeled as context, not the default sync source.

## Panel Behavior

### Audio

Default behavior:

- play a clipped segment audio asset
- show a clean `0 -> segment duration` scrubber
- remain aligned with the shared segment clock

Context behavior:

- optionally expose the parent WAV
- show the segment window within the parent track
- support checking cut quality before or after the segment

### Pose

Default behavior:

- render frames using time-based selection
- no dependence on monitor refresh rate
- prioritize faithful playback over visual effects

Inspection behavior:

- playback rate controls such as `0.25x`, `0.5x`, `1x`
- step forward and backward by frame
- show frame index and/or segment time
- optional trail overlay if it helps debugging, but off by default

### Mel Spectrogram

Default behavior:

- stable intensity mapping suitable for human review
- clear left-to-right time interpretation
- synced playhead tied to the shared clock

Technical behavior:

- optional raw or more diagnostic rendering mode
- optional metadata such as array shape or range for debugging

## Backend Responsibilities

The backend should remain a small Python service, but it must provide timing-aware payloads.

Required additions:

- clipped segment audio artifact or endpoint for default playback
- parent audio reference plus segment offsets for context mode
- pose timing metadata, ideally segment pose FPS or explicit timestamps
- mel timing metadata such as hop length and sample rate or seconds per column

The backend should not guess on behalf of the frontend. If accurate timing data is unavailable, it should say so clearly.

## Data Contract

The segment detail response should include:

- record metadata
- pose frames
- pose shape
- pose timing metadata
- mel values
- mel shape
- mel timing metadata
- default audio clip URL and duration
- parent audio URL plus segment start and end offsets for context mode

This keeps the frontend thin while making synchronization explicit.

## Error Handling

- If clipped audio generation fails, the audio panel should show a local error while pose and mel continue to work.
- If pose timing metadata is missing, the pose panel should not fall back to browser repaint speed.
- If mel timing metadata is incomplete, the mel panel may render a degraded fallback view but should disclose reduced accuracy.
- Missing assets should affect only the relevant panel.

## Testing Strategy

### Backend

- verify clipped audio generation or response behavior
- verify segment detail payload includes required timing metadata
- verify missing asset failures stay panel-local

### Frontend / Integration

- verify pose frame selection is derived from `currentTime`
- verify pose does not advance one frame per repaint
- verify mel playhead position maps correctly to segment time
- verify playback-rate and step controls do not desynchronize panels
- verify context-audio mode does not replace the default segment-clock model

## Scope

### In Scope

- shared playback clock
- time-based pose rendering
- clipped segment audio as the default player
- parent-track context mode
- synced mel playhead
- more readable default mel scaling
- inspection controls for slower playback and frame stepping

### Out of Scope

- pose video rendering pipeline
- segment boundary editing
- large backend caching systems
- advanced annotation workflow changes
- separate comparison workspace

## Recommendation

Implement the smallest set of changes that makes the review page truthful:

1. replace free-running pose animation with time-based rendering
2. switch default audio to a real segment clip
3. introduce one shared segment clock
4. make mel readable and synchronized
5. add explicit inspection toggles only where they directly support debugging

This addresses the root cause without expanding the product surface unnecessarily.
