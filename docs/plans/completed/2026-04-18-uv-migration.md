# UV Migration Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace the repo's remaining `pip`-based developer workflow guidance with `uv` commands and verify the updated workflow.

**Architecture:** The project already uses `pyproject.toml` and has a committed `uv.lock`, so the migration is a workflow normalization task rather than a packaging redesign. Keep `pyproject.toml` as the dependency source of truth, use `uv sync --extra dev` for environment creation, and standardize execution through `uv run`.

**Tech Stack:** Python 3.10+, `uv`, Hatchling, pytest, ruff, mypy, pre-commit

---

### Task 1: Document the uv workflow

**Files:**
- Create: `docs/plans/2026-04-18-uv-migration.md`
- Modify: `README.md`
- Modify: `docs/developer.md`
- Modify: `docs/runbook.md`

**Step 1: Update installation commands**

Replace `python -m venv`, `pip install -e ".[dev]"`, and bare `pre-commit install` guidance with:

```bash
uv sync --extra dev
uv run pre-commit install
```

**Step 2: Update developer command examples**

Replace bare tool invocation examples with:

```bash
uv run pytest tests/
uv run pre-commit run --all-files
```

**Step 3: Keep scope tight**

Do not change historical completed plan docs. Avoid touching unrelated code or in-progress feature work.

### Task 2: Verify the normalized workflow

**Files:**
- Modify: `README.md`
- Modify: `docs/developer.md`
- Modify: `docs/runbook.md`

**Step 1: Check remaining pip references**

Run: `rg -n "\bpip\b|python -m venv|pytest tests/|pre-commit install" README.md docs`
Expected: no active workflow docs should still advertise the old commands

**Step 2: Verify uv commands run in this repo**

Run: `uv run pytest tests/test_cli.py -q`
Expected: exit 0 if the current worktree state is compatible, or a concrete failure that reflects existing unrelated work

**Step 3: Inspect resulting diff**

Run: `git diff -- README.md docs/developer.md docs/runbook.md docs/plans/2026-04-18-uv-migration.md`
Expected: only the migration plan and workflow-doc updates appear
