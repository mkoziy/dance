"""YAML config loader for the dance dataset builder pipeline."""

from __future__ import annotations

from pathlib import Path

import yaml

from dance_dataset_builder.config.schema import PipelineConfig


def load_config(path: Path) -> PipelineConfig:
    """Load a PipelineConfig from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Validated PipelineConfig instance.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file is not valid YAML.
        pydantic.ValidationError: If the config values fail validation.
    """
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if raw is None:
        raw = {}

    return PipelineConfig.model_validate(raw)
