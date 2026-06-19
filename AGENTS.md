# Dance Dataset Builder — Agent Instructions

## Purpose

This repository builds an aligned dance dataset from source videos and now also
contains the first mobile-oriented training path for an audio-to-dance model.

The downstream product target is a React Native app that listens to music and
generates dance motion. Current repo work should support that target directly.

## Commands

- Install base deps: `uv sync --extra dev`
- Install training deps: `uv sync --extra train --extra dev`
- Run full pipeline: `uv run dance-pipeline run-all --config configs/v1.yaml --video-root ./videos`
- Review dataset segments: `uv run dance-pipeline review --config configs/v1.yaml`
- Build training samples: `uv run dance-pipeline build-training-dataset --config configs/v1.yaml`
- Train baseline: `uv run dance-pipeline train-baseline --config configs/v1.yaml`
- Test: `uv run pytest tests/`
- Lint: `uv run ruff check src tests`
- Type check: `uv run mypy src`

## Architecture

- `src/dance_dataset_builder/audio/`: waveform extraction and mel/beat/downbeat features
- `src/dance_dataset_builder/pose/`: MediaPipe pose extraction and normalization
- `src/dance_dataset_builder/segmentation/`: phrase-aligned segment generation
- `src/dance_dataset_builder/dataset/`: assembled records and fixed-window training samples
- `src/dance_dataset_builder/review/`: local QA/review app
- `src/dance_dataset_builder/training/`: training dataset reader, mobile baseline model, training loop
- `src/dance_dataset_builder/config/`: typed config schema
- `src/dance_dataset_builder/domain/`: core pydantic models
- `mobile/`: React Native app (bare workflow) for on-device pose generation and visualization
  - `mobile/src/domain/`: shared types (ModelSpec, PoseSequence, skeleton connections)
  - `mobile/src/inference/`: adapter pattern (mock + ONNX stub)
  - `mobile/src/audio/`: audio feature extraction interface
  - `mobile/src/playback/`: SVG pose renderer and animation hook
  - `mobile/src/screens/`: HomeScreen and PlayerScreen

## Product Constraints

- Runtime target is React Native
- Preferred first inference format is ONNX
- Preferred first runtime is ONNX Runtime Mobile through React Native bindings
- Keep baseline architectures small and export-friendly
- Prefer Conv1D, GRU, linear layers, simple activations, and straightforward tensor reshapes
- Avoid introducing exotic ops or dependencies that make ONNX export harder

## Data Contracts

- Source training corpus: `output/dataset/metadata.jsonl`
- Model-ready sample corpus: `output/training/metadata.jsonl`
- Default mobile-v1 input: mel only
- Default mobile-v1 also conditions on recent normalized pose history
- Optional future input: beat/downbeat features
- Default mobile-v1 target: normalized pose chunk, not raw pose
- Current mobile-v1 decoder predicts pose deltas from the last `pose_history` frame

Default shapes:

- `audio_context`: `[86, 128]`
- `pose_history`: `[20, 33, 3]`
- `pose_target`: `[20, 33, 3]`

## Guidance For Changes

- Preserve the distinction between source dataset records and model-ready training samples
- Keep PyTorch imports lazy so the data pipeline still works without the `train` extra
- When adding training features, prefer features reproducible on phone
- Do not make the first baseline depend critically on offline-only beat/downbeat quality
- If adding export logic, optimize for ONNX first, not Core ML or TFLite first
- If adding mobile-facing model complexity, justify it against React Native latency and portability

## Current Limitations

- No ONNX export command yet
- No React Native runtime integration in this repo yet
- No batch-level progress bar in `train-baseline`
- Training now uses pose, velocity, and delta losses; `downstream.training.delta_loss_weight` defaults to `0.5`
- `build-training-dataset` is deterministic but does not clean stale files from old specs
- After retraining, first verify that `eval-baseline` predictions move across frames; static output on train samples means the model is still collapsed

## Next Priority

- If baseline motion looks healthy, next sequence is: ONNX export, React Native inference spike, then on-device latency/memory measurement

## Documentation

- Human overview: `README.md`
- Developer details: `docs/developer.md`
- Operational steps: `docs/runbook.md`
- Claude-specific repo context: `CLAUDE.md`
