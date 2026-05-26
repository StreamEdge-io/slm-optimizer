import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization import (
    DistillationExample,
    FrozenTeacher,
    KDConfig,
    KDLossConfig,
    LinearStudent,
    PruningMetadata,
    build_pytorchjob_manifest,
    run_distillation,
    select_loss_config,
)
from slm_optimizer.optimization.kd import (
    KD_LOSS_CURVE_ARTIFACT,
    KD_MLFLOW_LOG_INTERVAL_MAX,
    KD_TRAIN_LOSS_METRIC,
    kd_loss_curve_points,
    log_kd_loss_curve_to_mlflow,
)


def pruning_metadata(regime="width-only", width_ratio=0.2):
    return PruningMetadata(
        regime=regime,
        calibration_dataset="pile",
        precision="bf16",
        fp8_excluded=True,
        depth_pruned_layers=(),
        width_pruning_target="ffn_only",
        width_pruning_ratio=width_ratio,
        parameter_count_before=100,
        parameter_count_after=80,
        sparsity=0.2,
        checkpoint_size_bytes=160,
        pre_kd_metrics={"tinybench_score": 0.5},
        artifact_uri="s3://mlflow/artifacts/slm-optimizer/run/pruning/pruned-model",
    )


def examples():
    return (
        DistillationExample(features=(1.0, 0.0), label=0),
        DistillationExample(features=(0.9, 0.1), label=0),
        DistillationExample(features=(0.0, 1.0), label=1),
        DistillationExample(features=(0.1, 0.9), label=1),
    )


def teacher():
    return FrozenTeacher(
        logits_by_example=(
            (4.0, -2.0),
            (3.0, -1.0),
            (-2.0, 4.0),
            (-1.0, 3.0),
        )
    )


class KnowledgeDistillationTests(unittest.TestCase):
    def test_kd_loss_curve_interval_selects_nth_and_final_epoch(self):
        points = kd_loss_curve_points((0.5, 0.4, 0.3, 0.2, 0.1), log_interval=2)

        self.assertEqual([point["epoch"] for point in points], [2, 4, 5])
        self.assertEqual([point["loss"] for point in points], [0.4, 0.2, 0.1])

    def test_kd_loss_curve_rejects_excessive_log_interval(self):
        with self.assertRaisesRegex(ValueError, str(KD_MLFLOW_LOG_INTERVAL_MAX)):
            kd_loss_curve_points((0.5,), log_interval=KD_MLFLOW_LOG_INTERVAL_MAX + 1)

    def test_kd_loss_curve_mlflow_logs_async_metric_history_and_json_artifact(self):
        class FakeMetric:
            def __init__(self, key, value, timestamp, step):
                self.key = key
                self.value = value
                self.timestamp = timestamp
                self.step = step

        fake_client = mock.MagicMock()
        fake_mlflow = types.SimpleNamespace(
            tracking=types.SimpleNamespace(MlflowClient=mock.MagicMock(return_value=fake_client)),
            log_dict=mock.MagicMock(),
        )

        with mock.patch.dict(sys.modules, {"mlflow.entities": types.SimpleNamespace(Metric=FakeMetric)}):
            status = log_kd_loss_curve_to_mlflow(
                mlflow=fake_mlflow,
                run_id="run-1",
                mode="synthetic-linear",
                loss_curve=(0.5, 0.4, 0.3),
                quality_curve=(0.8, 0.9, 1.0),
                log_interval=2,
            )

        fake_client.log_batch.assert_called_once()
        args, kwargs = fake_client.log_batch.call_args
        self.assertEqual(args[0], "run-1")
        self.assertFalse(kwargs["synchronous"])
        self.assertEqual([metric.key for metric in kwargs["metrics"]], [KD_TRAIN_LOSS_METRIC, KD_TRAIN_LOSS_METRIC])
        self.assertEqual([metric.step for metric in kwargs["metrics"]], [2, 3])
        fake_mlflow.log_dict.assert_called_once()
        payload, artifact_path = fake_mlflow.log_dict.call_args.args
        self.assertEqual(artifact_path, KD_LOSS_CURVE_ARTIFACT)
        self.assertEqual(payload["points"], [{"epoch": 2, "loss": 0.4}, {"epoch": 3, "loss": 0.3}])
        self.assertTrue(status["metric_history_logged"])
        self.assertTrue(status["artifact_logged"])

    def test_kd_loss_curve_mlflow_failure_does_not_block_artifact(self):
        class FakeMetric:
            def __init__(self, key, value, timestamp, step):
                self.key = key
                self.value = value
                self.timestamp = timestamp
                self.step = step

        fake_client = mock.MagicMock()
        fake_client.log_batch.side_effect = RuntimeError("metric store unavailable")
        fake_mlflow = types.SimpleNamespace(
            tracking=types.SimpleNamespace(MlflowClient=mock.MagicMock(return_value=fake_client)),
            log_dict=mock.MagicMock(),
        )

        with mock.patch.dict(sys.modules, {"mlflow.entities": types.SimpleNamespace(Metric=FakeMetric)}):
            status = log_kd_loss_curve_to_mlflow(
                mlflow=fake_mlflow,
                run_id="run-1",
                mode="synthetic-linear",
                loss_curve=(0.5,),
                log_interval=1,
            )

        self.assertFalse(status["metric_history_logged"])
        self.assertIn("metric store unavailable", status["metric_history_error"])
        fake_mlflow.log_dict.assert_called_once()
        payload = fake_mlflow.log_dict.call_args.args[0]
        self.assertIn("metric store unavailable", payload["metric_history_error"])

    def test_regime_gated_loss_selection(self):
        self.assertEqual(select_loss_config(pruning_metadata("width-only", 0.2)), KDLossConfig.LOGIT_ONLY)
        self.assertEqual(select_loss_config(pruning_metadata("depth-only", 0.0)), KDLossConfig.COMPOUND_KD)
        self.assertEqual(select_loss_config(pruning_metadata("joint", 0.3)), KDLossConfig.FLEX_KD)
        self.assertEqual(select_loss_config(pruning_metadata("width-only", 0.2), low_data=True), KDLossConfig.LRC)

    def test_teacher_is_frozen_student_updates_and_loss_decreases(self):
        frozen_teacher = teacher()
        before_teacher = frozen_teacher.logits_by_example
        student = LinearStudent.zeros(feature_count=2, class_count=2)

        result = run_distillation(
            frozen_teacher,
            student,
            examples(),
            KDConfig(kd_temperature=2.0, kd_alpha=1.0, learning_rate=0.4, epochs=12, target_quality=0.95),
            pruning_metadata("width-only", 0.2),
        )

        self.assertEqual(frozen_teacher.logits_by_example, before_teacher)
        self.assertTrue(result.metadata.teacher_frozen)
        self.assertLess(result.loss_curve[-1], result.loss_curve[0])
        self.assertGreaterEqual(result.quality_curve[-1], 0.95)
        self.assertEqual(len(result.epoch_duration_curve), 12)
        self.assertNotEqual(result.student.weights, LinearStudent.zeros(2, 2).weights)

    def test_synthetic_kd_emits_progress_health_and_compatibility_metrics(self):
        result = run_distillation(
            teacher(),
            LinearStudent.zeros(feature_count=2, class_count=2),
            examples(),
            KDConfig(kd_temperature=2.0, kd_alpha=1.0, learning_rate=0.4, epochs=4, target_quality=0.95),
            pruning_metadata("width-only", 0.2),
        )

        metrics = result.metadata.mlflow_metrics()
        self.assertEqual(metrics["kd.epoch.total"], 4.0)
        self.assertEqual(metrics["kd.epoch.completed"], 4.0)
        self.assertEqual(metrics["kd.progress.percent"], 100.0)
        self.assertEqual(metrics["kd.examples.count"], 4.0)
        self.assertGreaterEqual(metrics["kd.epoch.duration_seconds_p95"], 0.0)
        self.assertGreaterEqual(metrics["kd.stage.duration_seconds_p95"], 0.0)
        self.assertEqual(metrics["kd.loss.initial"], metrics["kd_loss_initial"])
        self.assertEqual(metrics["kd.loss.final"], metrics["kd_loss_final"])
        self.assertEqual(metrics["kd.loss.delta"], metrics["kd.loss.final"] - metrics["kd.loss.initial"])
        self.assertEqual(metrics["kd.quality.final"], result.metadata.final_quality)
        self.assertEqual(metrics["kd.quality.target"], result.metadata.target_quality)
        self.assertEqual(metrics["kd.quality.gap"], result.metadata.quality_gap)

    def test_compound_kd_records_quality_gap_when_threshold_not_met(self):
        result = run_distillation(
            teacher(),
            LinearStudent.zeros(feature_count=2, class_count=2),
            examples(),
            KDConfig(kd_temperature=2.0, kd_alpha=0.2, learning_rate=0.01, epochs=1, target_quality=1.0),
            pruning_metadata("depth-only", 0.0),
        )

        self.assertEqual(result.metadata.loss_config, "compound_kd")
        self.assertGreaterEqual(result.metadata.quality_gap, 0.0)
        self.assertIn("kd_loss_final", result.metadata.mlflow_metrics())
        self.assertIn("benchmark_score", result.metadata.optuna_report())

    def test_feature_flagged_lrc_and_self_data_options(self):
        with self.assertRaises(ValueError):
            run_distillation(
                teacher(),
                LinearStudent.zeros(2, 2),
                examples(),
                KDConfig(kd_loss_config=KDLossConfig.LRC),
                pruning_metadata("width-only", 0.2),
            )

        result = run_distillation(
            teacher(),
            LinearStudent.zeros(2, 2),
            examples(),
            KDConfig(kd_loss_config=KDLossConfig.LRC, enable_lrc=True, epochs=2),
            pruning_metadata("width-only", 0.2),
        )

        self.assertEqual(result.metadata.loss_config, "lrc")

    def test_flex_kd_path_runs_for_joint_pruning(self):
        result = run_distillation(
            teacher(),
            LinearStudent.zeros(2, 2),
            examples(),
            KDConfig(kd_temperature=2.0, kd_alpha=0.2, epochs=3),
            pruning_metadata("joint", 0.3),
        )

        self.assertEqual(result.metadata.loss_config, "flex_kd")

    def test_pytorchjob_manifest_targets_k3s_gpu_queue(self):
        manifest = build_pytorchjob_manifest(
            name="kd-smoke",
            image="registry.local/slm-optimizer:dev",
            command=("python", "-m", "slm_optimizer.optimization.kd"),
        )

        self.assertEqual(manifest["kind"], "PyTorchJob")
        self.assertEqual(manifest["metadata"]["namespace"], "slm-training")
        self.assertEqual(manifest["metadata"]["labels"]["kueue.x-k8s.io/queue-name"], "kfp-training")
        container = manifest["spec"]["pytorchReplicaSpecs"]["Master"]["template"]["spec"]["containers"][0]
        self.assertEqual(container["resources"]["limits"]["nvidia.com/gpu"], 1)


if __name__ == "__main__":
    unittest.main()
