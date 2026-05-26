import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization.e2e_trial import (
    E2ETrialConfig,
    build_qwen_e2e_pytorchjob_manifest,
    run_e2e_trial,
)


class FakeTensor:
    def __init__(self, value=1.0):
        self.value = value

    def to(self, _device):
        return self

    def clone(self):
        return self

    def sum(self):
        return self

    def item(self):
        return self.value


class FakeLoss(FakeTensor):
    def backward(self):
        return None

    def detach(self):
        return self

    def cpu(self):
        return self


class FakeParameter:
    def __init__(self):
        self.requires_grad = True

    def requires_grad_(self, value):
        self.requires_grad = value


class FakeOptimizer:
    def __init__(self, _params, lr):
        self.lr = lr

    def zero_grad(self, set_to_none=True):
        return None

    def step(self):
        return None


class FakeTorch:
    float16 = "float16"
    float32 = "float32"

    class cuda:
        @staticmethod
        def is_available():
            return False

    class optim:
        SGD = FakeOptimizer


class FakeTokenizer:
    pad_token_id = None

    @classmethod
    def from_pretrained(cls, *_args, **_kwargs):
        return cls()

    def __call__(self, _prompts, return_tensors, padding):
        return {"input_ids": FakeTensor(11), "attention_mask": FakeTensor(11)}

    def save_pretrained(self, _path):
        return None


class FakeModel:
    def __init__(self):
        self.parameter = FakeParameter()
        self.losses = [0.3, 0.2, 0.1]

    @classmethod
    def from_pretrained(cls, *_args, **_kwargs):
        return cls()

    def to(self, _device):
        return self

    def train(self):
        return None

    def parameters(self):
        return [self.parameter]

    def get_output_embeddings(self):
        return self

    def __call__(self, **_kwargs):
        value = self.losses.pop(0)
        return types.SimpleNamespace(loss=FakeLoss(value))

    def save_pretrained(self, _path):
        return None


class FailingSaveModel(FakeModel):
    def save_pretrained(self, _path):
        raise OSError("model checkpoint write failed")


class FailingSaveTokenizer(FakeTokenizer):
    def save_pretrained(self, _path):
        raise OSError("tokenizer checkpoint write failed")


class E2ETrialTests(unittest.TestCase):
    def test_full_trial_runs_hands_free_in_v5_order_and_writes_report(self):
        with tempfile.TemporaryDirectory() as directory:
            report = run_e2e_trial(E2ETrialConfig(run_id="issue-60", output_dir=Path(directory)))
            report_path = Path(directory) / "validation-report.json"
            payload = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(
            report.stages,
            (
                "prune",
                "tinybenchmarks_gate",
                "kd",
                "vllm_benchmark",
                "quality_benchmark",
                "optuna_record",
                "export",
            ),
        )
        self.assertFalse(report.early_stopped)
        self.assertGreater(report.wall_clock_seconds, 0.0)
        self.assertGreaterEqual(report.sparsity, 0.40)
        self.assertGreaterEqual(report.benchmark_score, 0.95)
        self.assertGreater(report.latency_p95, 0.0)
        self.assertEqual(report.optuna_values, (report.benchmark_score, report.latency_p95))
        self.assertTrue(report.export_path and report.export_path.endswith(".onnx"))
        self.assertEqual(payload["run_id"], "issue-60")

    def test_kd_mlflow_log_interval_fails_fast_above_maximum(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "cannot exceed 1000"):
                run_e2e_trial(
                    E2ETrialConfig(
                        run_id="invalid-kd-interval",
                        output_dir=Path(directory),
                        kd_mlflow_log_interval=1001,
                    )
                )
            self.assertFalse((Path(directory) / "validation-report.json").exists())

    def test_early_stop_records_pruning_only_baseline_when_tinybench_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            report = run_e2e_trial(
                E2ETrialConfig(run_id="early-stop", output_dir=Path(directory), tinybench_threshold=0.99)
            )
            payload = json.loads((Path(directory) / "validation-report.json").read_text(encoding="utf-8"))

        self.assertTrue(report.early_stopped)
        self.assertEqual(report.stages, ("prune", "tinybenchmarks_gate"))
        self.assertIsNone(report.optuna_values)
        self.assertIn("tinybenchmarks_gate_below_threshold", report.failure_modes)
        self.assertIn("pre_kd_tinybench_score", report.mlflow["metrics"])
        self.assertIn("pruned_model", report.mlflow["artifacts"])
        self.assertEqual(report.mlflow["lineage"]["pruning"], report.mlflow["artifacts"]["pruned_model"])
        self.assertIsNone(report.mlflow["lineage"]["kd"])
        self.assertIsNone(report.mlflow["lineage"]["export"])
        self.assertEqual(payload["mlflow"]["lineage"]["pruning"], report.mlflow["artifacts"]["pruned_model"])

    def test_mlflow_payload_contains_metrics_artifacts_hyperparams_and_lineage(self):
        with tempfile.TemporaryDirectory() as directory:
            report = run_e2e_trial(E2ETrialConfig(run_id="lineage", output_dir=Path(directory)))

        mlflow = report.mlflow
        self.assertIn("params", mlflow)
        self.assertIn("metrics", mlflow)
        self.assertIn("artifacts", mlflow)
        self.assertIn("lineage", mlflow)
        self.assertIn("latency_p95", mlflow["metrics"])
        self.assertIn("exported_model", mlflow["artifacts"])
        self.assertIn("optuna_study_name", mlflow["params"])
        self.assertEqual(mlflow["params"]["source_artifact_uri"], mlflow["artifacts"]["kd_student"])
        self.assertIn("/lineage/kd/student-checkpoint", mlflow["params"]["source_artifact_uri"])

    def test_manual_export_source_artifact_override_is_preserved(self):
        override = "s3://mlflow/artifacts/slm-optimizer/manual/kd/student-checkpoint"
        with tempfile.TemporaryDirectory() as directory:
            report = run_e2e_trial(
                E2ETrialConfig(
                    run_id="override",
                    output_dir=Path(directory),
                    source_artifact_uri=override,
                )
            )

        self.assertEqual(report.mlflow["params"]["source_artifact_uri"], override)
        self.assertNotEqual(report.mlflow["params"]["source_artifact_uri"], report.mlflow["artifacts"]["kd_student"])

    def test_missing_export_runtime_is_recorded_as_failure_mode(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.e2e_trial.export_optimized_model",
            side_effect=RuntimeError("install the export optional dependencies to export runtime artifacts"),
        ):
            report = run_e2e_trial(E2ETrialConfig(run_id="missing-export-runtime", output_dir=Path(directory)))
            payload = json.loads((Path(directory) / "validation-report.json").read_text(encoding="utf-8"))

        self.assertIn("export_runtime_unavailable", report.failure_modes)
        self.assertIn("export_validation_failed", report.failure_modes)
        self.assertIsNone(report.export_path)
        self.assertEqual(payload["export_path"], None)
        self.assertEqual(report.mlflow["metrics"]["export_validation_passed"], 0.0)

    def test_optional_mlflow_tracking_logs_run_and_updates_report(self):
        class FakeMetric:
            def __init__(self, key, value, timestamp, step):
                self.key = key
                self.value = value
                self.timestamp = timestamp
                self.step = step

        mlflow = mock.MagicMock()
        active_run = types.SimpleNamespace(
            info=types.SimpleNamespace(
                run_id="mlflow-run-1",
                artifact_uri="s3://mlflow-artifacts/1/mlflow-run-1/artifacts",
            )
        )
        mlflow.start_run.return_value.__enter__.return_value = active_run
        mlflow.tracking.MlflowClient.return_value.download_artifacts.return_value = (
            "/tmp/downloaded/validation-report.json"
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            sys.modules,
            {"mlflow": mlflow, "mlflow.entities": types.SimpleNamespace(Metric=FakeMetric)},
        ):
            report = run_e2e_trial(
                E2ETrialConfig(
                    run_id="tracked",
                    output_dir=Path(directory),
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    mlflow_experiment_name="issue-70-validation",
                    kd_mlflow_log_interval=5,
                )
            )
            payload = json.loads((Path(directory) / "validation-report.json").read_text(encoding="utf-8"))

        mlflow.set_tracking_uri.assert_called_once_with("http://mlflow.example:5000")
        mlflow.set_experiment.assert_called_once_with("issue-70-validation")
        mlflow.log_metrics.assert_called()
        mlflow.log_params.assert_called()
        mlflow.log_artifact.assert_any_call(str(Path(directory) / "validation-report.json"), artifact_path="reports")
        mlflow.tracking.MlflowClient.return_value.download_artifacts.assert_called_once()
        logged_params = mlflow.log_params.call_args.args[0]
        logged_metrics = mlflow.log_metrics.call_args.args[0]
        logged_tags = mlflow.set_tags.call_args.args[0]
        self.assertEqual(logged_params["schema.version"], "v5")
        self.assertEqual(logged_params["pruning.selection_strategy"], "activation_norm")
        self.assertEqual(logged_params["pruning.width_ratio"], "0.35")
        self.assertEqual(logged_params["kd.temperature"], "2.0")
        self.assertEqual(logged_params["lm_eval.policy"], "pareto_only")
        self.assertIn("objective.benchmark_score", logged_metrics)
        self.assertIn("objective.latency_p95", logged_metrics)
        self.assertIn("vllm.ttft_p95", logged_metrics)
        self.assertIn("vllm.itl_p95", logged_metrics)
        self.assertIn("vllm.tokens_per_second", logged_metrics)
        self.assertIn("vllm.queue_depth", logged_metrics)
        self.assertEqual(logged_metrics["lm_eval.finalist_logged"], 1.0)
        mlflow.tracking.MlflowClient.return_value.log_batch.assert_called_once()
        log_batch_kwargs = mlflow.tracking.MlflowClient.return_value.log_batch.call_args.kwargs
        self.assertFalse(log_batch_kwargs["synchronous"])
        self.assertEqual([metric.step for metric in log_batch_kwargs["metrics"]], [5, 10, 12])
        mlflow.log_dict.assert_any_call(
            mock.ANY,
            "kd-loss-curve.json",
        )
        self.assertEqual(logged_tags["slm.schema.version"], "v5")
        self.assertEqual(logged_tags["slm.base_model"], "local-linear-teacher")
        self.assertIn("slm.artifact.exported_model", logged_tags)
        self.assertEqual(logged_tags["slm.failure_modes"], "")
        self.assertEqual(report.mlflow["tracking"]["run_id"], "mlflow-run-1")
        self.assertEqual(report.mlflow["tracking"]["schema_version"], "v5")
        self.assertEqual(report.mlflow["tracking"]["verified_objective_metric"], "objective.benchmark_score")
        self.assertEqual(report.mlflow["tracking"]["verified_lineage_tag"], "slm.artifact.exported_model")
        self.assertEqual(report.mlflow["tracking"]["verified_report_artifact"], "validation-report.json")
        self.assertTrue(report.mlflow["tracking"]["kd_loss_curve"]["metric_history_logged"])
        self.assertTrue(report.mlflow["tracking"]["kd_loss_curve"]["artifact_logged"])
        self.assertEqual(payload["mlflow"]["tracking"]["run_id"], "mlflow-run-1")

    def test_optional_mlflow_tracking_skips_vllm_metrics_for_early_stop(self):
        mlflow = mock.MagicMock()
        active_run = types.SimpleNamespace(
            info=types.SimpleNamespace(
                run_id="mlflow-early-stop",
                artifact_uri="s3://mlflow-artifacts/1/mlflow-early-stop/artifacts",
            )
        )
        mlflow.start_run.return_value.__enter__.return_value = active_run
        mlflow.tracking.MlflowClient.return_value.download_artifacts.return_value = (
            "/tmp/downloaded/validation-report.json"
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": mlflow}):
            report = run_e2e_trial(
                E2ETrialConfig(
                    run_id="tracked-early-stop",
                    output_dir=Path(directory),
                    tinybench_threshold=0.99,
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    mlflow_experiment_name="issue-127-validation",
                )
            )
            payload = json.loads((Path(directory) / "validation-report.json").read_text(encoding="utf-8"))

        logged_metrics = mlflow.log_metrics.call_args.args[0]
        logged_tags = mlflow.set_tags.call_args.args[0]
        self.assertTrue(report.early_stopped)
        self.assertEqual(report.stages, ("prune", "tinybenchmarks_gate"))
        self.assertIn("pre_kd_tinybench_score", logged_metrics)
        self.assertIn("objective.benchmark_score", logged_metrics)
        self.assertIn("objective.latency_p95", logged_metrics)
        self.assertNotIn("vllm.ttft_p95", logged_metrics)
        self.assertNotIn("vllm.itl_p95", logged_metrics)
        self.assertNotIn("vllm.tokens_per_second", logged_metrics)
        self.assertNotIn("vllm.queue_depth", logged_metrics)
        self.assertEqual(logged_tags["slm.failure_modes"], "tinybenchmarks_gate_below_threshold")
        self.assertEqual(payload["mlflow"]["tracking"]["run_id"], "mlflow-early-stop")

    def test_qwen_real_model_path_requires_skip_lora_without_training_data(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.e2e_trial._require_hf_runtime"
        ) as require_runtime:
            report = run_e2e_trial(
                E2ETrialConfig(
                    run_id="qwen-lora-required",
                    output_dir=Path(directory),
                    model_id="Qwen/Qwen2-1.5B",
                    local_files_only=True,
                    device="cuda",
                    skip_lora=False,
                )
            )
            payload = json.loads((Path(directory) / "validation-report.json").read_text(encoding="utf-8"))

        require_runtime.assert_not_called()
        self.assertIn("lora_skip_required_without_training_data", report.failure_modes)
        self.assertFalse(report.lora["lora_skipped"])
        self.assertEqual(payload["model_id"], "Qwen/Qwen2-1.5B")

    def test_qwen_real_model_path_records_hf_dependency_failure(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.e2e_trial._require_hf_runtime",
            side_effect=RuntimeError("huggingface-hub>=0.34.0,<1.0 is required"),
        ):
            report = run_e2e_trial(
                E2ETrialConfig(
                    run_id="qwen-missing-runtime",
                    output_dir=Path(directory),
                    model_id="Qwen/Qwen2-1.5B",
                    local_files_only=True,
                    device="cuda",
                    skip_lora=True,
                    iterations=50,
                )
            )

        self.assertEqual(report.stages, ("load_model",))
        self.assertIn("hf_runtime_unavailable", report.failure_modes[0])
        self.assertTrue(report.lora["lora_skipped"])
        self.assertEqual(report.lora["lora_skip_reason"], "no_training_data")
        self.assertEqual(report.iterations, 50)

    def test_qwen_real_model_path_emits_kd_iteration_health_metrics(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.e2e_trial._require_hf_runtime",
            return_value=(FakeTorch, FakeTokenizer, FakeModel),
        ):
            report = run_e2e_trial(
                E2ETrialConfig(
                    run_id="qwen-kd-metrics",
                    output_dir=Path(directory),
                    model_id="Qwen/Qwen2-1.5B",
                    local_files_only=True,
                    device="cpu",
                    skip_lora=True,
                    iterations=3,
                )
            )

        metrics = report.mlflow["metrics"]
        self.assertEqual(metrics["kd.iteration.total"], 3.0)
        self.assertEqual(metrics["kd.iteration.completed"], 3.0)
        self.assertEqual(metrics["kd.progress.percent"], 100.0)
        self.assertEqual(metrics["kd.tokens.processed"], 33.0)
        self.assertGreaterEqual(metrics["kd.iteration.duration_seconds_p95"], 0.0)
        self.assertGreaterEqual(metrics["kd.stage.duration_seconds_p95"], 0.0)
        self.assertEqual(metrics["kd.loss.initial"], 0.3)
        self.assertEqual(metrics["kd.loss.final"], 0.1)
        self.assertEqual(metrics["kd.loss.delta"], -0.19999999999999998)
        self.assertEqual(metrics["kd.cuda.memory_allocated_mb.final"], 0.0)
        self.assertEqual(metrics["kd_proxy_loss_initial"], metrics["kd.loss.initial"])
        self.assertEqual(metrics["kd_proxy_loss_final"], metrics["kd.loss.final"])

    def test_qwen_e2e_pytorchjob_manifest_targets_k3s_gpu_queue(self):
        manifest = build_qwen_e2e_pytorchjob_manifest(iterations=50)
        container = manifest["spec"]["pytorchReplicaSpecs"]["Master"]["template"]["spec"]["containers"][0]

        self.assertEqual(manifest["kind"], "PyTorchJob")
        self.assertEqual(manifest["metadata"]["namespace"], "slm-training")
        self.assertEqual(manifest["metadata"]["labels"]["kueue.x-k8s.io/queue-name"], "kfp-training")
        self.assertEqual(manifest["spec"]["pytorchReplicaSpecs"]["Master"]["template"]["spec"]["runtimeClassName"], "nvidia")
        self.assertEqual(container["resources"]["limits"]["nvidia.com/gpu"], 1)
        self.assertIn("Qwen/Qwen2-1.5B", container["command"])
        self.assertIn("--skip-lora", container["command"])
        self.assertEqual(container["command"][-1], "50")

    def test_qwen_failure_report_does_not_claim_checkpoint_artifact(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.e2e_trial._require_hf_runtime",
            side_effect=RuntimeError("missing hf runtime"),
        ):
            report = run_e2e_trial(
                E2ETrialConfig(
                    run_id="qwen-no-checkpoint",
                    output_dir=Path(directory),
                    model_id="Qwen/Qwen2-1.5B",
                    local_files_only=True,
                    device="cuda",
                    skip_lora=True,
                )
            )

        self.assertIsNone(report.export_path)

    def test_qwen_model_save_failure_does_not_claim_checkpoint_artifact(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.e2e_trial._require_hf_runtime",
            return_value=(FakeTorch, FakeTokenizer, FailingSaveModel),
        ):
            report = run_e2e_trial(
                E2ETrialConfig(
                    run_id="qwen-model-save-failure",
                    output_dir=Path(directory),
                    model_id="Qwen/Qwen2-1.5B",
                    local_files_only=True,
                    device="cpu",
                    skip_lora=True,
                    iterations=1,
                )
            )
            payload = json.loads((Path(directory) / "validation-report.json").read_text(encoding="utf-8"))

        self.assertIsNone(report.export_path)
        self.assertIsNone(payload["export_path"])
        self.assertIn("hf_checkpoint_save_failed", report.failure_modes[0])
        self.assertNotIn("kd_student", report.mlflow["artifacts"])
        self.assertIsNone(report.mlflow["lineage"]["kd"])
        self.assertEqual(report.mlflow["metrics"]["hf.checkpoint_save_failed"], 1.0)

    def test_qwen_tokenizer_save_failure_does_not_claim_checkpoint_artifact(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.e2e_trial._require_hf_runtime",
            return_value=(FakeTorch, FailingSaveTokenizer, FakeModel),
        ):
            report = run_e2e_trial(
                E2ETrialConfig(
                    run_id="qwen-tokenizer-save-failure",
                    output_dir=Path(directory),
                    model_id="Qwen/Qwen2-1.5B",
                    local_files_only=True,
                    device="cpu",
                    skip_lora=True,
                    iterations=1,
                )
            )

        self.assertIsNone(report.export_path)
        self.assertIn("hf_checkpoint_save_failed", report.failure_modes[0])
        self.assertNotIn("kd_student", report.mlflow["artifacts"])
        self.assertIsNone(report.mlflow["lineage"]["kd"])
        self.assertEqual(report.mlflow["metrics"]["hf.checkpoint_save_failed"], 1.0)


if __name__ == "__main__":
    unittest.main()
