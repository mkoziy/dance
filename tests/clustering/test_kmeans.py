"""Tests for clustering/kmeans.py and clustering/reporter.py."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from dance_dataset_builder.clustering.kmeans import (
    build_feature_matrix_from_records,
    compute_distances_to_centroids,
    run_kmeans,
)
from dance_dataset_builder.clustering.reporter import build_cluster_report
from dance_dataset_builder.domain.models import DatasetRecord


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_record(
    segment_id: str = "vid0001_seg0000",
    motion_features: dict[str, float] | None = None,
    audio_features: dict[str, float] | None = None,
    cluster_id: int | None = None,
) -> DatasetRecord:
    return DatasetRecord(
        segment_id=segment_id,
        video_id="vid0001",
        time_start=0.0,
        time_end=2.0,
        bpm=120.0,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5],
        mel_path="features/audio/vid0001_seg0000.npy",
        pose_raw_path="poses/raw/vid0001_seg0000.npy",
        pose_norm_path="poses/normalized/vid0001_seg0000.npy",
        motion_features=motion_features,
        audio_features=audio_features,
        cluster_id=cluster_id,
    )


def make_motion_features(seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    return {
        "mean_speed": float(rng.random()),
        "speed_variance": float(rng.random()),
        "total_energy": float(rng.random()),
        "lateral_motion": float(rng.random()),
        "arm_activity": float(rng.random()),
    }


def make_audio_features(seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    return {
        "mean_rms_db": float(rng.random() * -80),
        "onset_density": float(rng.random() * 5),
        "beat_regularity": float(rng.random() * 0.1),
    }


def make_records(n: int, with_motion: bool = True, with_audio: bool = False) -> list[DatasetRecord]:
    return [
        make_record(
            segment_id=f"vid0001_seg{i:04d}",
            motion_features=make_motion_features(i) if with_motion else None,
            audio_features=make_audio_features(i) if with_audio else None,
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# build_feature_matrix_from_records
# ---------------------------------------------------------------------------


class TestBuildFeatureMatrix:
    def test_shape_motion(self):
        records = make_records(10, with_motion=True)
        matrix, keys, ids = build_feature_matrix_from_records(records, "motion")
        assert matrix.shape == (10, len(keys))
        assert len(ids) == 10

    def test_shape_audio(self):
        records = make_records(5, with_motion=False, with_audio=True)
        matrix, keys, ids = build_feature_matrix_from_records(records, "audio")
        assert matrix.shape == (5, len(keys))
        assert len(keys) == len(make_audio_features())

    def test_shape_combined(self):
        records = make_records(6, with_motion=True, with_audio=True)
        matrix_m, keys_m, _ = build_feature_matrix_from_records(records, "motion")
        matrix_a, keys_a, _ = build_feature_matrix_from_records(records, "audio")
        matrix_c, keys_c, _ = build_feature_matrix_from_records(records, "combined")
        assert matrix_c.shape[1] == matrix_m.shape[1] + matrix_a.shape[1]

    def test_no_nans(self):
        records = make_records(20)
        matrix, _, _ = build_feature_matrix_from_records(records, "motion")
        assert not np.any(np.isnan(matrix))

    def test_no_infs(self):
        records = make_records(20)
        matrix, _, _ = build_feature_matrix_from_records(records, "motion")
        assert not np.any(np.isinf(matrix))

    def test_dtype_is_float32(self):
        records = make_records(5)
        matrix, _, _ = build_feature_matrix_from_records(records, "motion")
        assert matrix.dtype == np.float32

    def test_segment_ids_aligned(self):
        records = make_records(4)
        _, _, ids = build_feature_matrix_from_records(records, "motion")
        expected = [f"vid0001_seg{i:04d}" for i in range(4)]
        assert ids == expected

    def test_missing_features_become_zeros(self):
        """Records with None features should produce zero rows."""
        records = [
            make_record("vid_s0", motion_features=make_motion_features(0)),
            make_record("vid_s1", motion_features=None),
            make_record("vid_s2", motion_features=make_motion_features(2)),
        ]
        matrix, keys, ids = build_feature_matrix_from_records(records, "motion")
        assert matrix.shape == (3, len(keys))
        np.testing.assert_array_equal(matrix[1], 0.0)

    def test_invalid_feature_source_raises(self):
        records = make_records(3)
        with pytest.raises(ValueError, match="feature_source"):
            build_feature_matrix_from_records(records, "invalid_source")

    def test_empty_records(self):
        matrix, keys, ids = build_feature_matrix_from_records([], "motion")
        assert len(ids) == 0

    def test_keys_are_sorted(self):
        records = make_records(3)
        _, keys, _ = build_feature_matrix_from_records(records, "motion")
        assert keys == sorted(keys)


# ---------------------------------------------------------------------------
# run_kmeans
# ---------------------------------------------------------------------------


class TestRunKMeans:
    def test_label_count_matches_input(self):
        rng = np.random.default_rng(0)
        matrix = rng.random((30, 5)).astype(np.float32)
        labels, centroids = run_kmeans(matrix, n_clusters=4, random_seed=0)
        assert len(labels) == 30

    def test_labels_in_valid_range(self):
        rng = np.random.default_rng(0)
        matrix = rng.random((50, 8)).astype(np.float32)
        k = 6
        labels, centroids = run_kmeans(matrix, n_clusters=k, random_seed=42)
        assert labels.min() >= 0
        assert labels.max() < k

    def test_centroid_shape(self):
        rng = np.random.default_rng(0)
        matrix = rng.random((40, 7)).astype(np.float32)
        k = 5
        labels, centroids = run_kmeans(matrix, n_clusters=k, random_seed=0)
        assert centroids.shape == (k, 7)

    def test_every_cluster_assigned(self):
        """Every sample should have a valid cluster label."""
        rng = np.random.default_rng(1)
        matrix = rng.random((20, 4)).astype(np.float32)
        labels, _ = run_kmeans(matrix, n_clusters=3, random_seed=0)
        assert not np.any(labels < 0)

    def test_k_larger_than_samples_clips_to_n_samples(self):
        """When n_clusters > n_samples, effective k should be clamped."""
        matrix = np.eye(5, dtype=np.float32)
        labels, centroids = run_kmeans(matrix, n_clusters=100, random_seed=0)
        assert len(labels) == 5
        assert centroids.shape[0] <= 5

    def test_empty_matrix_raises(self):
        with pytest.raises(ValueError):
            run_kmeans(np.empty((0, 5), dtype=np.float32), n_clusters=3)

    def test_zero_features_raises(self):
        with pytest.raises(ValueError):
            run_kmeans(np.empty((10, 0), dtype=np.float32), n_clusters=3)

    def test_reproducibility(self):
        rng = np.random.default_rng(7)
        matrix = rng.random((30, 5)).astype(np.float32)
        labels_a, _ = run_kmeans(matrix, n_clusters=3, random_seed=99)
        labels_b, _ = run_kmeans(matrix, n_clusters=3, random_seed=99)
        np.testing.assert_array_equal(labels_a, labels_b)


# ---------------------------------------------------------------------------
# compute_distances_to_centroids
# ---------------------------------------------------------------------------


class TestComputeDistances:
    def test_shape(self):
        matrix = np.eye(5, dtype=np.float32)
        labels, centroids = run_kmeans(matrix, n_clusters=2, random_seed=0)
        dists = compute_distances_to_centroids(matrix, labels, centroids)
        assert dists.shape == (5,)

    def test_non_negative(self):
        rng = np.random.default_rng(0)
        matrix = rng.random((20, 4)).astype(np.float32)
        labels, centroids = run_kmeans(matrix, n_clusters=3, random_seed=0)
        dists = compute_distances_to_centroids(matrix, labels, centroids)
        assert np.all(dists >= 0)

    def test_dtype_float32(self):
        rng = np.random.default_rng(0)
        matrix = rng.random((10, 3)).astype(np.float32)
        labels, centroids = run_kmeans(matrix, n_clusters=2, random_seed=0)
        dists = compute_distances_to_centroids(matrix, labels, centroids)
        assert dists.dtype == np.float32

    def test_centroid_distance_is_zero(self):
        """A point placed exactly at a centroid should have distance ≈ 0."""
        centroids = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        matrix = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        labels = np.array([0, 1], dtype=np.int32)
        dists = compute_distances_to_centroids(matrix, labels, centroids)
        np.testing.assert_allclose(dists, 0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# build_cluster_report
# ---------------------------------------------------------------------------


class TestBuildClusterReport:
    def _run(self, n_records: int = 20, n_clusters: int = 3) -> dict[str, Any]:
        records = make_records(n_records)
        matrix, keys, _ = build_feature_matrix_from_records(records, "motion")
        labels, centroids = run_kmeans(matrix, n_clusters=n_clusters, random_seed=0)
        distances = compute_distances_to_centroids(matrix, labels, centroids)
        # Attach cluster_id to records for report
        updated = [r.model_copy(update={"cluster_id": int(labels[i])}) for i, r in enumerate(records)]
        return build_cluster_report(updated, keys, labels, centroids, distances)

    def test_top_level_keys(self):
        report = self._run()
        assert "n_clusters" in report
        assert "n_segments" in report
        assert "feature_keys" in report
        assert "clusters" in report

    def test_cluster_count(self):
        report = self._run(n_records=20, n_clusters=4)
        assert report["n_clusters"] == 4
        assert len(report["clusters"]) == 4

    def test_segment_count(self):
        report = self._run(n_records=15)
        assert report["n_segments"] == 15

    def test_cluster_count_sum_equals_n_segments(self):
        report = self._run(n_records=20, n_clusters=3)
        total = sum(c["count"] for c in report["clusters"])
        assert total == 20

    def test_nearest_segment_ids_present(self):
        report = self._run(n_records=20, n_clusters=3)
        for cluster in report["clusters"]:
            if cluster["count"] > 0:
                assert len(cluster["nearest_segment_ids"]) > 0

    def test_intra_variance_non_negative(self):
        report = self._run(n_records=20, n_clusters=3)
        for cluster in report["clusters"]:
            assert cluster["intra_variance"] >= 0.0

    def test_centroid_keys_match_features(self):
        records = make_records(12)
        matrix, keys, _ = build_feature_matrix_from_records(records, "motion")
        labels, centroids = run_kmeans(matrix, n_clusters=2, random_seed=0)
        distances = compute_distances_to_centroids(matrix, labels, centroids)
        updated = [r.model_copy(update={"cluster_id": int(labels[i])}) for i, r in enumerate(records)]
        report = build_cluster_report(updated, keys, labels, centroids, distances)
        for cluster in report["clusters"]:
            if cluster["count"] > 0:
                assert set(cluster["centroid"].keys()) == set(keys)
