# Dance Dataset Builder — Claude Context

## Project

- Runtime: `uv run`
- Tests: `uv run pytest`
- Lint: `uv run ruff check src tests`
- Type check: `uv run mypy src`
- Review server: `uv run review`
- Full pipeline: `uv run dance-pipeline --config configs/v1.yaml`

## Architecture

- `src/dance_dataset_builder/pipelines/` — pipeline stages (01–05): scan, extract-audio, extract-pose, align, segment
- `src/dance_dataset_builder/review/` — web review app (FastAPI + vanilla JS/CSS, no framework)
- `src/dance_dataset_builder/config/` — Pydantic config schema, loaded from `configs/v1.yaml`
- `src/dance_dataset_builder/domain/` — shared domain models
- `src/dance_dataset_builder/{audio,pose,segmentation,features,clustering,dataset}/` — domain modules
- `tests/` — mirrors src structure; pytest with `-v --tb=short`

## Code conventions

- Python 3.10+, strict mypy, ruff lint
- Line length: 100 (ruff), E501 ignored
- No comments unless WHY is non-obvious

## Design Context

Design rules for the review app live in `.claude/rules/frontend-design.md` (auto-loaded when editing review files).
