# Dance Dataset Builder — Claude Context

## Project

- Runtime: `uv run`
- Tests: `uv run pytest`
- Lint: `uv run ruff check src tests`
- Type check: `uv run mypy src`
- Review server: `uv run dance-pipeline review --config configs/v1.yaml`
- Full pipeline: `uv run dance-pipeline run-all --config configs/v1.yaml --video-root ./videos`
- Build training samples: `uv run dance-pipeline build-training-dataset --config configs/v1.yaml`
- Train baseline: `uv run dance-pipeline train-baseline --config configs/v1.yaml`
- Install training deps: `uv sync --extra train --extra dev`

## Architecture

- `src/dance_dataset_builder/pipelines/` — pipeline stages and checkpointed orchestration
- `src/dance_dataset_builder/review/` — web review app (FastAPI + vanilla JS/CSS, no framework)
- `src/dance_dataset_builder/config/` — Pydantic config schema, loaded from `configs/v1.yaml`
- `src/dance_dataset_builder/domain/` — shared domain models
- `src/dance_dataset_builder/dataset/` — segment assembly and fixed-window training sample materialization
- `src/dance_dataset_builder/training/` — training sample reader, mobile baseline model, training loop
- `src/dance_dataset_builder/{audio,pose,segmentation,features,clustering}/` — domain modules
- `tests/` — mirrors src structure; pytest with `-v --tb=short`

## Code conventions

- Python 3.10+, strict mypy, ruff lint
- Line length: 100 (ruff), E501 ignored
- No comments unless WHY is non-obvious
- Keep new code ASCII unless the file already requires Unicode

## Product Direction

- Primary downstream target is a React Native app
- First deployment path is `React Native -> ONNX Runtime Mobile`
- First model is a small mel-to-pose baseline, not a research-scale architecture
- Prefer export-friendly operators: Conv1D, GRU, linear layers, simple reshapes
- Avoid adding dependencies on heavy or brittle on-device preprocessing unless necessary
- V1 baseline should assume mel is guaranteed on device; beat/downbeat conditioning is optional future work

## Training Contract

- Source corpus: `output/dataset/metadata.jsonl`
- Model-ready samples: `output/training/metadata.jsonl`
- Default mobile-v1 input: `audio_context [86, 128]`
- Default mobile-v1 auxiliary input: `pose_history [20, 33, 3]`
- Default mobile-v1 target: `pose_target [20, 33, 3]`
- `pose_history` is part of the default v1 baseline contract
- Current baseline predicts per-frame deltas from the last `pose_history` frame, not absolute poses directly

## Operational Notes

- `build-training-dataset` shows segment-level progress and is deterministic for the same spec
- it currently does not remove stale sample files from previous specs
- `train-baseline` currently shows epoch-level progress only
- Training includes pose, velocity, and delta losses; `downstream.training.delta_loss_weight` defaults to `0.5`
- PyTorch is optional and should be imported lazily so non-training commands still work without the `train` extra
- After retraining, validate that exported predictions actually move across frames; if they stay static even on train samples, assume model collapse before blaming the viewer

## Mobile App

- React Native app lives in `mobile/` directory
- Uses adapter pattern: `InferenceAdapter` interface with `MockInferenceAdapter` (working) and `OnnxInferenceAdapter` (stub)
- Demo mode bundles one training sample's pose data in `mobile/assets/demo_sample.json`
- Pose renderer uses `react-native-svg` with MediaPipe 33-landmark skeleton connections
- See `mobile/README.md` for full setup and architecture details

## Current Gaps

- No ONNX export command yet
- React Native app has mock inference only; ONNX adapter is a stub ready for wiring
- No batch-level training progress bar yet
- No long-horizon autoregressive sampler yet
- No on-device mel spectrogram extraction yet (interface defined in `mobile/src/audio/`)
- If the baseline looks healthy, next priority is `ONNX export -> wire OnnxInferenceAdapter -> on-device latency check`

## Design Context

Design rules for the review app live in `.claude/rules/frontend-design.md` (auto-loaded when editing review files).
