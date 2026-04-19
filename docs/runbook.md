# Runbook

## Process A New Batch

1. Create or update a config file based on `configs/v1.yaml`.
2. Ensure `ffmpeg` and `ffprobe` are available.
3. Place input videos under a single root directory.
4. Run the full pipeline:

```bash
uv run dance-pipeline run-all --config configs/v1.yaml --video-root ./videos
```

Outputs are written under the configured `output_root`.

## Run One Stage

Run a single stage via the orchestrator:

```bash
uv run dance-pipeline run-all --config configs/v1.yaml --video-root ./videos --stage 05
```

Supported stage identifiers:

- `01` ingest
- `02` audio extraction
- `03` pose extraction
- `05` segmentation
- `06` motion features
- `07` audio features
- `08` dataset assembly
- `09` clustering
- `10` QA

The standalone commands are equivalent when you want a narrower entrypoint:

- `scan-videos`
- `extract-audio`
- `extract-pose`
- `align`
- `segment`
- `build-dataset`
- `compute-features`
- `cluster`
- `qa`

## Force A Rerun

If a checkpoint exists, the stage is skipped. Override that with `--force`.

Examples:

```bash
uv run dance-pipeline run-all --config configs/v1.yaml --video-root ./videos --force
```

```bash
uv run dance-pipeline run-all --config configs/v1.yaml --video-root ./videos --stage 07 --force
```

## Inspect Failures

Common failure points:

- stage 01: unreadable videos, missing audio tracks, FPS or duration outside
  configured limits
- stage 03: pose extractor returns low-confidence or sparse detections
- stage 05: alignment mismatch between audio and pose durations, missing or weak
  downbeat detection, or segments rejected by mel-energy / motion-activity gates
- stage 08+: missing per-segment arrays or invalid metadata paths
- stage 10: NaNs, empty arrays, broken paths, or shape mismatches

Useful artefacts to inspect:

- `artifacts/01_video_manifest.jsonl`
- `artifacts/02_audio_index.jsonl`
- `artifacts/03_pose_index.jsonl`
- `artifacts/03_pose_quality.jsonl`
- `artifacts/05_segment_index.jsonl`
- `artifacts/motion_features.jsonl`
- `artifacts/audio_segment_features.jsonl`
- `artifacts/09_cluster_report.json`
- `artifacts/10_qa_report.json`
- `artifacts/10_qa_samples.json`

If the pipeline stops unexpectedly, re-run the relevant stage with `--force`
after fixing the root cause.

## Validate Output Quality

Minimum automated checks:

```bash
uv run pytest tests/
uv run ruff check src tests
uv run mypy src
```

Recommended dataset checks:

1. Confirm `dataset/metadata.jsonl` exists and each line parses as a
   `DatasetRecord`.
2. Confirm every record has `mel_path`, `pose_raw_path`, and `pose_norm_path`
   pointing to real `.npy` files.
3. Sample-load arrays with `numpy.load` and verify shapes:
   - mel: `[T_mel, 128]`
   - pose: `[T_pose, 33, 3]`
4. Confirm `split` is populated and that a given `video_id` appears in exactly
   one split.
5. Inspect `artifacts/10_qa_report.json` for bad segments, NaNs, and shape
   errors.
6. Inspect `artifacts/10_qa_samples.json` for representative samples across
   low-confidence, high-motion, cluster, and BPM strata.

Recommended manual checks:

1. Run on a small real-world batch before scaling up.
2. Visually inspect pose overlays or pose trajectories for a few segments.
3. Listen to a few stage 05 segments and confirm boundaries land on musical
   phrase starts rather than arbitrary beat windows.
4. Verify obvious intro / silence segments are filtered out by the mel-energy
   gate and static standing clips are filtered out by the motion-activity gate.
5. Check `artifacts/05_segment_index.jsonl` for expected `bars_per_phrase`
   values on known songs.
6. Load `dataset/metadata.jsonl` in the downstream training code and confirm
   beat-level alignment assumptions still hold inside each phrase-aligned segment.
