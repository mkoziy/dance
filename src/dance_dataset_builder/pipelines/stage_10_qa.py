"""Stage 10 — Dataset QA and validation.

For every DatasetRecord in the assembled dataset, this stage:

1. Validates each record for missing files, NaN features, bad timestamps,
   and shape mismatches in the saved numpy arrays.
2. Computes aggregate statistics: video / segment counts, duration histogram,
   BPM distribution, pose confidence distribution, split breakdown.
3. Runs a stratified spot-check sampler to produce a small, representative
   review set (low confidence, high motion, per cluster, per BPM band).
4. Writes QA artefacts and the checkpoint sentinel.

Outputs:
  - ``artifacts/10_qa_report.json``   full validation + statistics report
  - ``artifacts/10_qa_samples.json``  spot-check sample segment IDs per stratum
  - ``artifacts/.checkpoints/10_qa.done``
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, cast

import numpy as np
from loguru import logger

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import DatasetRecord

_CHECKPOINT_NAME = "10_qa.done"
_REPORT_NAME = "10_qa_report.json"
_SAMPLES_NAME = "10_qa_samples.json"


def _checkpoint_path(output_root: Path) -> Path:
    return output_root / "artifacts" / ".checkpoints" / _CHECKPOINT_NAME


def _report_path(output_root: Path) -> Path:
    return output_root / "artifacts" / _REPORT_NAME


def _samples_path(output_root: Path) -> Path:
    return output_root / "artifacts" / _SAMPLES_NAME


# ---------------------------------------------------------------------------
# Record validation
# ---------------------------------------------------------------------------


def validate_record_files(record: DatasetRecord) -> list[str]:
    """Check that all array paths in the record exist on disk.

    Returns a list of error strings; empty means no issues found.
    """
    errors: list[str] = []
    for field, path_str in [
        ("mel_path", record.mel_path),
        ("pose_raw_path", record.pose_raw_path),
        ("pose_norm_path", record.pose_norm_path),
    ]:
        if not path_str:
            errors.append(f"{field} is empty")
        elif not Path(path_str).exists():
            errors.append(f"{field} file not found: {path_str}")
    return errors


def validate_record_shapes(record: DatasetRecord) -> list[str]:
    """Load saved numpy arrays and verify their shapes are internally consistent.

    Returns a list of error strings; empty means shapes are valid.
    """
    errors: list[str] = []

    for field, path_str, ndim in [
        ("mel_path", record.mel_path, 2),
        ("pose_raw_path", record.pose_raw_path, 3),
        ("pose_norm_path", record.pose_norm_path, 3),
    ]:
        if not path_str or not Path(path_str).exists():
            continue
        try:
            arr = np.load(path_str)
        except Exception as exc:
            errors.append(f"{field}: could not load array — {exc}")
            continue

        if arr.ndim != ndim:
            errors.append(f"{field}: expected {ndim}-D array, got shape {arr.shape}")
            continue

        if np.any(np.isnan(arr)):
            errors.append(f"{field}: contains NaN values")
        if np.any(np.isinf(arr)):
            errors.append(f"{field}: contains Inf values")

        if field in ("pose_raw_path", "pose_norm_path") and (
            arr.shape[1] != 33 or arr.shape[2] != 3
        ):
            errors.append(f"{field}: expected [F,33,3], got {arr.shape}")

        if field == "mel_path" and arr.shape[0] == 0:
            errors.append(f"{field}: empty mel spectrogram (0 frames)")

    return errors


def _has_nan_features(record: DatasetRecord) -> bool:
    """Return True if any float value in motion_features or audio_features is NaN."""
    for feat_dict in (record.motion_features, record.audio_features):
        if feat_dict is None:
            continue
        for v in feat_dict.values():
            if isinstance(v, float) and math.isnan(v):
                return True
    return False


def validate_record_values(record: DatasetRecord) -> list[str]:
    """Validate timestamps, BPM, and feature values.

    Returns a list of error strings; empty means no issues found.
    """
    errors: list[str] = []

    if record.time_end <= record.time_start:
        errors.append(
            f"invalid time range: time_start={record.time_start} >= time_end={record.time_end}"
        )

    if record.bpm <= 0:
        errors.append(f"non-positive bpm: {record.bpm}")

    if not record.beat_timestamps:
        errors.append("empty beat_timestamps")

    if _has_nan_features(record):
        errors.append("NaN in motion_features or audio_features")

    return errors


def validate_record(record: DatasetRecord, check_files: bool = True) -> list[str]:
    """Run all validation checks on a DatasetRecord.

    Parameters
    ----------
    record:
        Record to validate.
    check_files:
        If True, also check that array files exist on disk (may be slow for
        large datasets — disable when files are not available in test fixtures).

    Returns
    -------
    list[str]
        All error strings across all checks; empty = valid.
    """
    errors = validate_record_values(record)
    if check_files:
        errors.extend(validate_record_files(record))
    return errors


# ---------------------------------------------------------------------------
# Statistical QA
# ---------------------------------------------------------------------------


def _histogram(values: list[float], bins: int = 10) -> dict[str, Any]:
    """Return a simple histogram as a serialisable dict."""
    if not values:
        return {"bins": [], "counts": [], "min": None, "max": None, "mean": None}
    arr = np.array(values, dtype=np.float64)
    counts, edges = np.histogram(arr, bins=bins)
    bin_labels = [f"{edges[i]:.2f}-{edges[i+1]:.2f}" for i in range(len(edges) - 1)]
    return {
        "bins": bin_labels,
        "counts": counts.tolist(),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
    }


def compute_statistics(records: list[DatasetRecord]) -> dict[str, Any]:
    """Compute aggregate statistics over the full record set.

    Returns a serialisable dict with keys:
    - video_count, segment_count
    - duration_histogram (segment durations)
    - bpm_distribution
    - split_breakdown (counts per split)
    - cluster_distribution (counts per cluster_id)
    - motion_features_present, audio_features_present, cluster_assigned
    """
    video_ids = {r.video_id for r in records}
    durations = [r.time_end - r.time_start for r in records]
    bpms = [r.bpm for r in records]

    split_counts: dict[str, int] = {}
    cluster_counts: dict[str, int] = {}
    for r in records:
        split_key = r.split or "unassigned"
        split_counts[split_key] = split_counts.get(split_key, 0) + 1
        cid_key = str(r.cluster_id) if r.cluster_id is not None else "unassigned"
        cluster_counts[cid_key] = cluster_counts.get(cid_key, 0) + 1

    n_motion = sum(1 for r in records if r.motion_features is not None)
    n_audio = sum(1 for r in records if r.audio_features is not None)
    n_cluster = sum(1 for r in records if r.cluster_id is not None)

    return {
        "video_count": len(video_ids),
        "segment_count": len(records),
        "duration_histogram": _histogram(durations),
        "bpm_distribution": _histogram(bpms),
        "split_breakdown": split_counts,
        "cluster_distribution": cluster_counts,
        "motion_features_present": n_motion,
        "audio_features_present": n_audio,
        "cluster_assigned": n_cluster,
    }


# ---------------------------------------------------------------------------
# Spot-check sampler
# ---------------------------------------------------------------------------


def _bpm_band(bpm: float) -> str:
    if bpm < 90:
        return "slow"
    elif bpm < 120:
        return "moderate"
    elif bpm < 150:
        return "fast"
    else:
        return "very_fast"


def _motion_energy(record: DatasetRecord) -> float:
    """Return a proxy for total motion energy from motion_features."""
    if record.motion_features is None:
        return 0.0
    return float(record.motion_features.get("total_energy", 0.0))


def _confidence_proxy(record: DatasetRecord) -> float:
    """Return a proxy for pose confidence (lower = worse) from audio_features or qa."""
    if record.qa is not None:
        return record.qa.avg_confidence
    return 1.0  # unknown → assume fine


def sample_spot_checks(
    records: list[DatasetRecord],
    n_per_stratum: int = 3,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Return a dict mapping stratum name → list of segment_ids to spot-check.

    Strata:
    - ``low_confidence``: bottom n records by pose confidence proxy
    - ``high_motion``: top n records by motion energy
    - ``cluster_{k}``: n records from each cluster
    - ``bpm_{band}``: n records from each BPM band (slow/moderate/fast/very_fast)

    Parameters
    ----------
    records:
        DatasetRecord list.
    n_per_stratum:
        How many records to sample from each stratum.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    dict mapping stratum label → list of segment_id strings.
    """
    rng = random.Random(seed)
    samples: dict[str, list[str]] = {}

    if not records:
        return samples

    # Low confidence stratum
    sorted_by_conf = sorted(records, key=_confidence_proxy)
    low_conf = sorted_by_conf[: max(n_per_stratum, len(sorted_by_conf) // 5)]
    samples["low_confidence"] = [
        r.segment_id for r in rng.sample(low_conf, min(n_per_stratum, len(low_conf)))
    ]

    # High motion stratum
    sorted_by_motion = sorted(records, key=_motion_energy, reverse=True)
    high_motion = sorted_by_motion[: max(n_per_stratum, len(sorted_by_motion) // 5)]
    samples["high_motion"] = [
        r.segment_id for r in rng.sample(high_motion, min(n_per_stratum, len(high_motion)))
    ]

    # Per-cluster strata
    by_cluster: dict[str, list[DatasetRecord]] = {}
    for r in records:
        key = f"cluster_{r.cluster_id}" if r.cluster_id is not None else "cluster_unassigned"
        by_cluster.setdefault(key, []).append(r)
    for key, cluster_records in sorted(by_cluster.items()):
        samples[key] = [
            r.segment_id
            for r in rng.sample(cluster_records, min(n_per_stratum, len(cluster_records)))
        ]

    # Per-BPM-band strata
    by_band: dict[str, list[DatasetRecord]] = {}
    for r in records:
        band = f"bpm_{_bpm_band(r.bpm)}"
        by_band.setdefault(band, []).append(r)
    for band, band_records in sorted(by_band.items()):
        samples[band] = [
            r.segment_id for r in rng.sample(band_records, min(n_per_stratum, len(band_records)))
        ]

    return samples


# ---------------------------------------------------------------------------
# Stage runner
# ---------------------------------------------------------------------------


def run_stage_10(
    config: PipelineConfig,
    records: list[DatasetRecord],
    output_root: Path,
    *,
    force: bool = False,
    check_files: bool = True,
) -> dict[str, Any]:
    """Run stage 10: dataset QA and validation.

    Parameters
    ----------
    config:
        Pipeline configuration.
    records:
        DatasetRecord list from stage 08/09.
    output_root:
        Root directory for all pipeline outputs.
    force:
        If True, rerun even if the checkpoint sentinel exists.
    check_files:
        If False, skip file-existence checks (useful in tests without real files).

    Returns
    -------
    dict
        QA report (same content as written to ``10_qa_report.json``).
    """
    sentinel = _checkpoint_path(output_root)

    if sentinel.exists() and not force:
        report_file = _report_path(output_root)
        if report_file.exists():
            logger.info("Stage 10 already complete (sentinel exists). Loading report.")
            return cast(dict[str, Any], json.loads(report_file.read_text()))
        # Sentinel exists but report missing — rerun
        logger.warning("Stage 10 sentinel exists but report missing — rerunning.")

    logger.info("Stage 10 starting — validating {} record(s)", len(records))

    # --- Validation ---
    invalid_records: list[dict[str, Any]] = []
    nan_records: list[str] = []
    missing_file_records: list[str] = []
    shape_mismatch_records: list[str] = []

    for record in records:
        value_errors = validate_record_values(record)
        file_errors = validate_record_files(record) if check_files else []

        all_errors = value_errors + file_errors
        if all_errors:
            invalid_records.append(
                {
                    "segment_id": record.segment_id,
                    "errors": all_errors,
                }
            )

        # Track NaN specifically
        if any("NaN" in e for e in value_errors):
            nan_records.append(record.segment_id)

        # Track missing files
        if any("not found" in e or "is empty" in e for e in file_errors):
            missing_file_records.append(record.segment_id)

        # Shape checks (only when files exist)
        if check_files:
            shape_errors = validate_record_shapes(record)
            if shape_errors:
                shape_mismatch_records.append(record.segment_id)
                for err in shape_errors:
                    invalid_records.append(
                        {
                            "segment_id": record.segment_id,
                            "errors": [f"shape: {err}"],
                        }
                    )

    n_invalid = len({d["segment_id"] for d in invalid_records})
    logger.info(
        "Stage 10 validation: {}/{} records passed, {} failed",
        len(records) - n_invalid,
        len(records),
        n_invalid,
    )

    # --- Statistics ---
    stats = compute_statistics(records)

    # --- Spot-check sampling ---
    spot_samples = sample_spot_checks(
        records,
        n_per_stratum=3,
        seed=config.reproducibility.random_seed,
    )

    # --- Build report ---
    report: dict[str, Any] = {
        "n_records": len(records),
        "n_invalid": n_invalid,
        "n_nan_features": len(nan_records),
        "n_missing_files": len(missing_file_records),
        "n_shape_mismatches": len(shape_mismatch_records),
        "invalid_records": invalid_records,
        "nan_segment_ids": nan_records,
        "missing_file_segment_ids": missing_file_records,
        "shape_mismatch_segment_ids": shape_mismatch_records,
        "statistics": stats,
    }

    # Write artefacts
    report_file = _report_path(output_root)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2))
    logger.info("Stage 10 QA report written to {}", report_file)

    samples_file = _samples_path(output_root)
    samples_file.write_text(json.dumps(spot_samples, indent=2))
    logger.info("Stage 10 spot-check samples written to {}", samples_file)

    # Write checkpoint
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()

    logger.info("Stage 10 complete.")
    return report
