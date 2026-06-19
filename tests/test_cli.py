"""Tests for the top-level CLI orchestration."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dance_dataset_builder.config.schema import PipelineConfig
from dance_dataset_builder.domain.models import (
    AudioFeatures,
    DatasetRecord,
    PoseSequence,
    Segment,
    TrainingSampleSpec,
)


def write_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "output_root": str(tmp_path / "output"),
                "ingestion": {"min_duration": 1.0},
            }
        ),
        encoding="utf-8",
    )
    return path


def make_config(output_root: Path) -> PipelineConfig:
    return PipelineConfig(output_root=output_root)


def make_audio_feature(video_id: str = "vid0001") -> AudioFeatures:
    return AudioFeatures(
        video_id=video_id,
        sample_rate=22050,
        duration=8.0,
        bpm=120.0,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5],
        mel_path=f"features/audio/{video_id}.npy",
    )


def make_pose_sequence(video_id: str = "vid0001") -> PoseSequence:
    return PoseSequence(
        video_id=video_id,
        fps=30.0,
        n_frames=4,
        frame_timestamps=[0.0, 0.5, 1.0, 1.5],
        raw_path=f"poses/raw/{video_id}.npy",
        norm_path=f"poses/normalized/{video_id}.npy",
    )


def make_segment(video_id: str = "vid0001", segment_id: str = "vid0001_seg0000") -> Segment:
    return Segment(
        id=segment_id,
        video_id=video_id,
        beat_start=0,
        beat_end=4,
        time_start=0.0,
        time_end=2.0,
        frame_start=0,
        frame_end=60,
        bpm=120.0,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5],
        mel_path="",
        pose_raw_path="",
        pose_norm_path="",
    )


def make_record(video_id: str = "vid0001", segment_id: str = "vid0001_seg0000") -> DatasetRecord:
    return DatasetRecord(
        segment_id=segment_id,
        video_id=video_id,
        time_start=0.0,
        time_end=2.0,
        bpm=120.0,
        beat_timestamps=[0.0, 0.5, 1.0, 1.5],
        mel_path=f"features/audio/{segment_id}.npy",
        pose_raw_path=f"poses/raw/{segment_id}.npy",
        pose_norm_path=f"poses/normalized/{segment_id}.npy",
    )


class TestRunAll:
    def test_runs_pipeline_stages_in_order(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dance_dataset_builder import cli

        config_path = write_config(tmp_path)
        output_root = tmp_path / "output"
        calls: list[str] = []

        monkeypatch.setattr(cli, "load_config", lambda path: make_config(output_root))

        def stage01(config: PipelineConfig, video_root: Path, root: Path, *, force: bool = False):
            calls.append("01")
            return [{"id": "manifest"}]

        def stage02(
            config: PipelineConfig, manifest: list[object], root: Path, *, force: bool = False
        ):
            assert manifest == [{"id": "manifest"}]
            calls.append("02")
            return [make_audio_feature()]

        def stage03(
            config: PipelineConfig, manifest: list[object], root: Path, *, force: bool = False
        ):
            assert manifest == [{"id": "manifest"}]
            calls.append("03")
            return [make_pose_sequence()]

        def stage05(
            config: PipelineConfig,
            audio_index: list[AudioFeatures],
            pose_index: list[PoseSequence],
            root: Path,
            *,
            force: bool = False,
        ):
            assert len(audio_index) == 1
            assert len(pose_index) == 1
            calls.append("05")
            return [make_segment()]

        def stage08(
            config: PipelineConfig,
            segments: list[Segment],
            audio_index: list[AudioFeatures],
            pose_index: list[PoseSequence],
            root: Path,
            *,
            force: bool = False,
        ):
            assert len(segments) == 1
            calls.append("08")
            return [make_record()]

        def stage06(
            config: PipelineConfig, segments: list[Segment], root: Path, *, force: bool = False
        ):
            assert segments[0].pose_norm_path.endswith("vid0001_seg0000.npy")
            calls.append("06")
            return [segments[0].model_copy(update={"motion_features": {"energy": 1.0}})]

        def stage07(
            config: PipelineConfig,
            segments: list[Segment],
            audio_index: list[AudioFeatures],
            root: Path,
            *,
            force: bool = False,
        ):
            assert segments[0].mel_path.endswith("vid0001_seg0000.npy")
            calls.append("07")
            return [segments[0].model_copy(update={"audio_features": {"flux": 2.0}})]

        def stage09(
            config: PipelineConfig, records: list[DatasetRecord], root: Path, *, force: bool = False
        ):
            assert records[0].motion_features == {"energy": 1.0}
            assert records[0].audio_features == {"flux": 2.0}
            calls.append("09")
            return [records[0].model_copy(update={"cluster_id": 3})]

        def stage10(
            config: PipelineConfig, records: list[DatasetRecord], root: Path, *, force: bool = False
        ):
            assert records[0].cluster_id == 3
            assert records[0].split == "train"
            assert records[0].segment_text_summary == "segment summary"
            assert records[0].cluster_text_summary == "cluster summary"
            calls.append("10")
            return {"status": "ok"}

        monkeypatch.setattr(cli, "run_stage_01", stage01)
        monkeypatch.setattr(cli, "run_stage_02", stage02)
        monkeypatch.setattr(cli, "run_stage_03", stage03)
        monkeypatch.setattr(cli, "run_stage_05", stage05)
        monkeypatch.setattr(cli, "run_stage_08", stage08)
        monkeypatch.setattr(cli, "run_stage_06", stage06)
        monkeypatch.setattr(cli, "run_stage_07", stage07)
        monkeypatch.setattr(cli, "run_stage_09", stage09)
        monkeypatch.setattr(
            cli,
            "assign_splits",
            lambda records, config: [records[0].model_copy(update={"split": "train"})],
        )
        monkeypatch.setattr(cli, "write_split_assignments", lambda records, root: None)
        monkeypatch.setattr(
            cli,
            "apply_text_labels",
            lambda records, cluster_report=None: [
                records[0].model_copy(
                    update={
                        "segment_text_summary": "segment summary",
                        "cluster_text_summary": "cluster summary",
                    }
                )
            ],
        )
        monkeypatch.setattr(cli, "write_text_labels", lambda records, root: None)
        monkeypatch.setattr(cli, "run_stage_10", stage10)

        exit_code = cli.main(
            ["run-all", "--config", str(config_path), "--video-root", str(tmp_path / "videos")]
        )

        assert exit_code == 0
        assert calls == ["01", "02", "03", "05", "08", "06", "07", "09", "10"]

    def test_stage_flag_runs_only_requested_stage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dance_dataset_builder import cli

        config_path = write_config(tmp_path)
        output_root = tmp_path / "output"
        calls: list[str] = []

        monkeypatch.setattr(cli, "load_config", lambda path: make_config(output_root))
        monkeypatch.setattr(cli, "_load_audio_index", lambda root: [make_audio_feature()])
        monkeypatch.setattr(cli, "_load_pose_index", lambda root: [make_pose_sequence()])

        def stage05(
            config: PipelineConfig,
            audio_index: list[AudioFeatures],
            pose_index: list[PoseSequence],
            root: Path,
            *,
            force: bool = False,
        ):
            calls.append("05")
            return [make_segment()]

        monkeypatch.setattr(cli, "run_stage_05", stage05)

        exit_code = cli.main(
            [
                "run-all",
                "--config",
                str(config_path),
                "--video-root",
                str(tmp_path / "videos"),
                "--stage",
                "05",
            ]
        )

        assert exit_code == 0
        assert calls == ["05"]

    def test_build_training_dataset_command_invokes_sample_builder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dance_dataset_builder import cli

        config_path = write_config(tmp_path)
        output_root = tmp_path / "output"
        observed: dict[str, object] = {}

        monkeypatch.setattr(cli, "load_config", lambda path: make_config(output_root))
        monkeypatch.setattr(cli, "_load_dataset_records", lambda root: [make_record()])

        def fake_build_training_samples(
            records: list[DatasetRecord], spec: TrainingSampleSpec, root: Path
        ) -> list[object]:
            observed["records"] = records
            observed["spec"] = spec
            observed["root"] = root
            return []

        monkeypatch.setattr(cli, "build_training_samples", fake_build_training_samples)

        exit_code = cli.main(
            [
                "build-training-dataset",
                "--config",
                str(config_path),
                "--audio-context-seconds",
                "1.5",
                "--audio-frame-count",
                "64",
                "--pose-history-seconds",
                "0.5",
                "--pose-history-frame-count",
                "10",
                "--pose-target-seconds",
                "1.0",
                "--pose-target-frame-count",
                "20",
                "--sample-stride-seconds",
                "0.25",
            ]
        )

        assert exit_code == 0
        spec = observed["spec"]
        assert isinstance(spec, TrainingSampleSpec)
        assert spec.audio_context_seconds == 1.5
        assert spec.audio_frame_count == 64
        assert spec.pose_history_seconds == 0.5
        assert spec.pose_history_frame_count == 10
        assert spec.pose_target_seconds == 1.0
        assert spec.pose_target_frame_count == 20
        assert spec.sample_stride_seconds == 0.25
        assert observed["root"] == output_root

    def test_train_baseline_command_invokes_trainer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dance_dataset_builder import cli

        config_path = write_config(tmp_path)
        output_root = tmp_path / "output"
        observed: dict[str, object] = {}

        monkeypatch.setattr(cli, "load_config", lambda path: make_config(output_root))

        def fake_train_mobile_baseline(root: Path, config: PipelineConfig) -> dict[str, object]:
            observed["root"] = root
            observed["config"] = config
            return {"status": "ok"}

        monkeypatch.setattr(cli, "train_mobile_baseline", fake_train_mobile_baseline)

        exit_code = cli.main(["train-baseline", "--config", str(config_path)])

        assert exit_code == 0
        assert observed["root"] == output_root

    def test_eval_baseline_command_invokes_evaluator(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dance_dataset_builder import cli

        config_path = write_config(tmp_path)
        output_root = tmp_path / "output"
        observed: dict[str, object] = {}

        monkeypatch.setattr(cli, "load_config", lambda path: make_config(output_root))

        def fake_evaluate_mobile_baseline(
            root: Path,
            config: PipelineConfig,
            *,
            split: str = "val",
            max_samples: int | None = 16,
            checkpoint_path: Path | None = None,
        ) -> dict[str, object]:
            observed["root"] = root
            observed["split"] = split
            observed["max_samples"] = max_samples
            observed["checkpoint_path"] = checkpoint_path
            return {"status": "ok"}

        monkeypatch.setattr(cli, "evaluate_mobile_baseline", fake_evaluate_mobile_baseline)

        checkpoint = tmp_path / "best_model.pt"
        exit_code = cli.main(
            [
                "eval-baseline",
                "--config",
                str(config_path),
                "--split",
                "train",
                "--max-samples",
                "4",
                "--checkpoint",
                str(checkpoint),
            ]
        )

        assert exit_code == 0
        assert observed["root"] == output_root
        assert observed["split"] == "train"
        assert observed["max_samples"] == 4
        assert observed["checkpoint_path"] == checkpoint

    def test_force_flag_is_forwarded(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from dance_dataset_builder import cli

        config_path = write_config(tmp_path)
        output_root = tmp_path / "output"
        observed: list[tuple[str, bool]] = []

        monkeypatch.setattr(cli, "load_config", lambda path: make_config(output_root))

        def record(name: str):
            def _runner(*args, force: bool = False, **kwargs):
                observed.append((name, force))
                if name == "01":
                    return [{"id": "manifest"}]
                if name == "02":
                    return [make_audio_feature()]
                if name == "03":
                    return [make_pose_sequence()]
                if name == "05":
                    return [make_segment()]
                if name == "08":
                    return [make_record()]
                if name == "06":
                    seg = args[1][0]
                    return [seg.model_copy(update={"motion_features": {"energy": 1.0}})]
                if name == "07":
                    seg = args[1][0]
                    return [seg.model_copy(update={"audio_features": {"flux": 2.0}})]
                if name == "09":
                    rec = args[1][0]
                    return [rec.model_copy(update={"cluster_id": 2})]
                return {"status": "ok"}

            return _runner

        monkeypatch.setattr(cli, "run_stage_01", record("01"))
        monkeypatch.setattr(cli, "run_stage_02", record("02"))
        monkeypatch.setattr(cli, "run_stage_03", record("03"))
        monkeypatch.setattr(cli, "run_stage_05", record("05"))
        monkeypatch.setattr(cli, "run_stage_08", record("08"))
        monkeypatch.setattr(cli, "run_stage_06", record("06"))
        monkeypatch.setattr(cli, "run_stage_07", record("07"))
        monkeypatch.setattr(cli, "run_stage_09", record("09"))
        monkeypatch.setattr(cli, "assign_splits", lambda records, config: records)
        monkeypatch.setattr(cli, "write_split_assignments", lambda records, root: None)
        monkeypatch.setattr(cli, "apply_text_labels", lambda records, cluster_report=None: records)
        monkeypatch.setattr(cli, "write_text_labels", lambda records, root: None)
        monkeypatch.setattr(cli, "run_stage_10", record("10"))

        exit_code = cli.main(
            [
                "run-all",
                "--config",
                str(config_path),
                "--video-root",
                str(tmp_path / "videos"),
                "--force",
            ]
        )

        assert exit_code == 0
        assert observed
        assert all(force for _, force in observed)


class TestIndividualCommands:
    def test_segment_command_loads_indexes_and_runs_stage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dance_dataset_builder import cli

        config_path = write_config(tmp_path)
        output_root = tmp_path / "output"

        monkeypatch.setattr(cli, "load_config", lambda path: make_config(output_root))
        monkeypatch.setattr(cli, "_load_audio_index", lambda root: [make_audio_feature()])
        monkeypatch.setattr(cli, "_load_pose_index", lambda root: [make_pose_sequence()])

        seen: dict[str, int] = {}

        def stage05(
            config: PipelineConfig,
            audio_index: list[AudioFeatures],
            pose_index: list[PoseSequence],
            root: Path,
            *,
            force: bool = False,
        ):
            seen["audio"] = len(audio_index)
            seen["pose"] = len(pose_index)
            return [make_segment()]

        monkeypatch.setattr(cli, "run_stage_05", stage05)

        exit_code = cli.main(["segment", "--config", str(config_path)])

        assert exit_code == 0
        assert seen == {"audio": 1, "pose": 1}

    def test_review_command_starts_local_review_server(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dance_dataset_builder import cli

        config_path = write_config(tmp_path)
        output_root = tmp_path / "output"
        seen: dict[str, object] = {}

        monkeypatch.setattr(cli, "load_config", lambda path: make_config(output_root))

        def fake_serve_review_app(root: Path, *, host: str = "127.0.0.1", port: int = 8000) -> None:
            seen["root"] = root
            seen["host"] = host
            seen["port"] = port

        monkeypatch.setattr(cli, "serve_review_app", fake_serve_review_app)

        exit_code = cli.main(
            ["review", "--config", str(config_path), "--host", "0.0.0.0", "--port", "8123"]
        )

        assert exit_code == 0
        assert seen == {"root": output_root, "host": "0.0.0.0", "port": 8123}


class TestIntegrationStyleRunAll:
    def test_run_all_creates_expected_output_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dance_dataset_builder import cli

        config_path = write_config(tmp_path)
        output_root = tmp_path / "output"
        config = make_config(output_root)
        video_root = tmp_path / "videos"
        video_root.mkdir()

        monkeypatch.setattr(cli, "load_config", lambda path: config)

        def stage01(cfg: PipelineConfig, source_root: Path, root: Path, *, force: bool = False):
            manifest_path = root / "artifacts" / "01_video_manifest.jsonl"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text('{"id":"vid0001"}\n', encoding="utf-8")
            return [{"id": "vid0001"}]

        def stage02(
            cfg: PipelineConfig, manifest: list[object], root: Path, *, force: bool = False
        ):
            (root / "audio").mkdir(parents=True, exist_ok=True)
            (root / "audio" / "vid0001.wav").write_bytes(b"wav")
            (root / "features" / "audio").mkdir(parents=True, exist_ok=True)
            (root / "features" / "audio" / "vid0001.npy").write_bytes(b"mel")
            (root / "artifacts" / "02_audio_index.jsonl").write_text("audio\n", encoding="utf-8")
            return [make_audio_feature()]

        def stage03(
            cfg: PipelineConfig, manifest: list[object], root: Path, *, force: bool = False
        ):
            (root / "poses" / "raw").mkdir(parents=True, exist_ok=True)
            (root / "poses" / "normalized").mkdir(parents=True, exist_ok=True)
            (root / "poses" / "raw" / "vid0001.npy").write_bytes(b"raw")
            (root / "poses" / "normalized" / "vid0001.npy").write_bytes(b"norm")
            (root / "artifacts" / "03_pose_index.jsonl").write_text("pose\n", encoding="utf-8")
            return [make_pose_sequence()]

        def stage05(
            cfg: PipelineConfig,
            audio_index: list[AudioFeatures],
            pose_index: list[PoseSequence],
            root: Path,
            *,
            force: bool = False,
        ):
            (root / "segments").mkdir(parents=True, exist_ok=True)
            (root / "segments" / "vid0001.json").write_text("[]", encoding="utf-8")
            (root / "artifacts" / "05_segment_index.jsonl").write_text(
                "segment\n", encoding="utf-8"
            )
            return [make_segment()]

        def stage08(
            cfg: PipelineConfig,
            segments: list[Segment],
            audio_index: list[AudioFeatures],
            pose_index: list[PoseSequence],
            root: Path,
            *,
            force: bool = False,
        ):
            (root / "dataset").mkdir(parents=True, exist_ok=True)
            (root / "dataset" / "metadata.jsonl").write_text("record\n", encoding="utf-8")
            return [make_record()]

        def stage06(
            cfg: PipelineConfig, segments: list[Segment], root: Path, *, force: bool = False
        ):
            (root / "features" / "motion").mkdir(parents=True, exist_ok=True)
            (root / "features" / "motion" / "vid0001_seg0000.npy").write_bytes(b"motion")
            return [segments[0].model_copy(update={"motion_features": {"energy": 1.0}})]

        def stage07(
            cfg: PipelineConfig,
            segments: list[Segment],
            audio_index: list[AudioFeatures],
            root: Path,
            *,
            force: bool = False,
        ):
            (root / "features" / "segment_audio").mkdir(parents=True, exist_ok=True)
            (root / "features" / "segment_audio" / "vid0001_seg0000.npy").write_bytes(b"audio")
            return [segments[0].model_copy(update={"audio_features": {"flux": 2.0}})]

        def stage09(
            cfg: PipelineConfig, records: list[DatasetRecord], root: Path, *, force: bool = False
        ):
            (root / "clusters").mkdir(parents=True, exist_ok=True)
            (root / "clusters" / "assignments.json").write_text("{}", encoding="utf-8")
            (root / "artifacts" / "09_cluster_report.json").write_text("{}", encoding="utf-8")
            return [records[0].model_copy(update={"cluster_id": 1})]

        def stage10(
            cfg: PipelineConfig, records: list[DatasetRecord], root: Path, *, force: bool = False
        ):
            (root / "artifacts" / "10_qa_report.json").write_text("{}", encoding="utf-8")
            (root / "artifacts" / "10_qa_samples.json").write_text("{}", encoding="utf-8")
            return {"status": "ok"}

        monkeypatch.setattr(cli, "run_stage_01", stage01)
        monkeypatch.setattr(cli, "run_stage_02", stage02)
        monkeypatch.setattr(cli, "run_stage_03", stage03)
        monkeypatch.setattr(cli, "run_stage_05", stage05)
        monkeypatch.setattr(cli, "run_stage_08", stage08)
        monkeypatch.setattr(cli, "run_stage_06", stage06)
        monkeypatch.setattr(cli, "run_stage_07", stage07)
        monkeypatch.setattr(cli, "run_stage_09", stage09)
        monkeypatch.setattr(cli, "run_stage_10", stage10)

        exit_code = cli.main(
            ["run-all", "--config", str(config_path), "--video-root", str(video_root)]
        )

        assert exit_code == 0
        assert (output_root / "artifacts" / "01_video_manifest.jsonl").exists()
        assert (output_root / "artifacts" / "02_audio_index.jsonl").exists()
        assert (output_root / "artifacts" / "03_pose_index.jsonl").exists()
        assert (output_root / "artifacts" / "05_segment_index.jsonl").exists()
        assert (output_root / "dataset" / "metadata.jsonl").exists()
        assert (output_root / "features" / "motion" / "vid0001_seg0000.npy").exists()
        assert (output_root / "features" / "segment_audio" / "vid0001_seg0000.npy").exists()
        assert (output_root / "clusters" / "assignments.json").exists()
        assert (output_root / "artifacts" / "09_cluster_report.json").exists()
        assert (output_root / "artifacts" / "10_qa_report.json").exists()
        assert (output_root / "artifacts" / "10_qa_samples.json").exists()
