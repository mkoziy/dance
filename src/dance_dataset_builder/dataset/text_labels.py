"""Rule-based weak text label generation for dance segments and clusters.

Produces human-readable descriptors from motion feature statistics.  These
labels are intentionally coarse — they capture the most salient movement
qualities rather than fine-grained choreographic details.

Segment descriptor pipeline
----------------------------
1. Classify intensity (low / moderate / high) from mean_speed.
2. Classify primary movement axis (lateral / vertical / mixed) from
   lateral_motion vs vertical_motion variance.
3. Classify arm activity (low / moderate / high) from arm_activity.
4. Classify leg activity (low / moderate / high) from leg_activity.
5. Optionally note repetition, symmetry, or travel quality.

Cluster descriptor pipeline
----------------------------
Uses centroid feature values (same keys as segment motion_features) to
produce a representative label for the cluster's "typical" segment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dance_dataset_builder.dataset.writer import write_jsonl
from dance_dataset_builder.domain.models import DatasetRecord

# ---------------------------------------------------------------------------
# Intensity thresholds (in normalised pose units per frame)
# ---------------------------------------------------------------------------
_SPEED_LOW = 0.02
_SPEED_HIGH = 0.08

_ARM_LOW = 0.02
_ARM_HIGH = 0.07

_LEG_LOW = 0.015
_LEG_HIGH = 0.06

_REPETITION_HIGH = 0.6
_SYMMETRY_HIGH = 0.75
_STATIONARITY_HIGH = 0.7
_LATERAL_DOMINANCE = 1.5  # ratio: lateral_motion / vertical_motion
_PATH_LENGTH_TRAVELING = 0.05  # metres; hip path length above which we note "traveling"


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _classify(value: float, low: float, high: float) -> str:
    if value < low:
        return "low"
    if value < high:
        return "moderate"
    return "high"


def _movement_axis(motion: dict[str, Any]) -> str:
    lateral = float(motion.get("lateral_motion", 0.0))
    vertical = float(motion.get("vertical_motion", 0.0))
    if lateral + vertical < 1e-8:
        return "minimal"
    ratio = lateral / (vertical + 1e-8)
    if ratio > _LATERAL_DOMINANCE:
        return "side-to-side"
    if ratio < 1.0 / _LATERAL_DOMINANCE:
        return "up-and-down"
    return "mixed-direction"


def _qualifiers(motion: dict[str, Any]) -> list[str]:
    notes: list[str] = []

    rep = float(motion.get("repetition_score", 0.0))
    if rep >= _REPETITION_HIGH:
        notes.append("repetitive pattern")

    sym = float(motion.get("symmetry_score", 0.0))
    if sym >= _SYMMETRY_HIGH:
        notes.append("bilateral symmetry")

    # Prefer explicit path_length from raw-pose travel features when available;
    # fall back to normalized-pose stationarity otherwise.
    path_length = motion.get("path_length")
    if path_length is not None:
        if float(path_length) >= _PATH_LENGTH_TRAVELING:
            notes.append("traveling")
        # No "stationary" note when path_length is available and below threshold
    else:
        stat = float(motion.get("stationarity", 0.0))
        if stat >= _STATIONARITY_HIGH:
            notes.append("stationary")
        elif stat < 1.0 - _STATIONARITY_HIGH:
            notes.append("traveling")

    lr = float(motion.get("left_right_alternation", 0.0))
    if lr >= 0.5:
        notes.append("left-right alternation")

    return notes


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def describe_segment(motion_features: dict[str, Any]) -> str:
    """Build a rule-based text descriptor for a single segment.

    Parameters
    ----------
    motion_features:
        Dict as produced by ``compute_motion_features`` (all keys expected but
        missing keys are treated as 0).

    Returns
    -------
    str
        Short, human-readable phrase describing movement quality.
    """
    if not motion_features:
        return "no motion data"

    speed = float(motion_features.get("mean_speed", 0.0))
    intensity = _classify(speed, _SPEED_LOW, _SPEED_HIGH)

    axis = _movement_axis(motion_features)

    arm = float(motion_features.get("arm_activity", 0.0))
    arm_level = _classify(arm, _ARM_LOW, _ARM_HIGH)

    leg = float(motion_features.get("leg_activity", 0.0))
    leg_level = _classify(leg, _LEG_LOW, _LEG_HIGH)

    qualifiers = _qualifiers(motion_features)

    # Compose the base phrase
    parts: list[str] = [f"{axis} movement with {intensity} overall energy"]

    # Add body-part detail when non-trivial
    if arm_level != "low" or leg_level != "low":
        body_parts: list[str] = []
        if arm_level != "low":
            body_parts.append(f"{arm_level} arm activity")
        if leg_level != "low":
            body_parts.append(f"{leg_level} leg activity")
        parts.append(", ".join(body_parts))

    if qualifiers:
        parts.append(", ".join(qualifiers))

    return "; ".join(parts)


def describe_cluster(centroid: dict[str, Any]) -> str:
    """Build a representative text label for a cluster from its centroid.

    Parameters
    ----------
    centroid:
        Dict of mean feature values for the cluster (same keys as motion_features).

    Returns
    -------
    str
        Short phrase describing the cluster's characteristic movement.
    """
    if not centroid:
        return "undefined cluster"

    # Reuse segment descriptor on the centroid feature vector
    base = describe_segment(centroid)
    return f"cluster: {base}"


def apply_text_labels(
    records: list[DatasetRecord],
    cluster_report: dict[str, Any] | None = None,
) -> list[DatasetRecord]:
    """Attach ``segment_text_summary`` and ``cluster_text_summary`` to every record.

    Parameters
    ----------
    records:
        DatasetRecord list to annotate (mutated in place via model_copy).
    cluster_report:
        Optional cluster report dict as produced by ``build_cluster_report``
        (keys: ``clusters`` → list of dicts with ``cluster_id`` and ``centroid``).
        When provided, ``cluster_text_summary`` is derived from centroid stats.

    Returns
    -------
    list[DatasetRecord]
        New list of updated DatasetRecord instances.
    """
    # Build cluster_id → text label lookup
    cluster_labels: dict[int, str] = {}
    if cluster_report is not None:
        for cluster_info in cluster_report.get("clusters", []):
            cid = int(cluster_info["cluster_id"])
            centroid = cluster_info.get("centroid", {})
            cluster_labels[cid] = describe_cluster(centroid)

    updated: list[DatasetRecord] = []
    for rec in records:
        seg_text = describe_segment(rec.motion_features or {})

        if rec.cluster_id is not None and rec.cluster_id in cluster_labels:
            clus_text: str | None = cluster_labels[rec.cluster_id]
        elif rec.cluster_id is not None:
            clus_text = f"cluster {rec.cluster_id}"
        else:
            clus_text = None

        updated.append(
            rec.model_copy(
                update={
                    "segment_text_summary": seg_text,
                    "cluster_text_summary": clus_text,
                }
            )
        )

    return updated


def write_text_labels(records: list[DatasetRecord], output_root: Path) -> None:
    """Persist records with text labels to ``dataset/metadata.jsonl``.

    Parameters
    ----------
    records:
        Annotated DatasetRecord list.
    output_root:
        Root directory of the pipeline output (the ``dataset/`` sub-dir is
        created automatically).
    """
    metadata_path = output_root / "dataset" / "metadata.jsonl"
    write_jsonl(records, metadata_path)
