import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization.e2e_trial import E2ETrialConfig, run_e2e_trial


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

    def test_early_stop_records_pruning_only_baseline_when_tinybench_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            report = run_e2e_trial(
                E2ETrialConfig(run_id="early-stop", output_dir=Path(directory), tinybench_threshold=0.99)
            )

        self.assertTrue(report.early_stopped)
        self.assertEqual(report.stages, ("prune", "tinybenchmarks_gate"))
        self.assertIsNone(report.optuna_values)
        self.assertIn("tinybenchmarks_gate_below_threshold", report.failure_modes)
        self.assertIn("pre_kd_tinybench_score", report.mlflow["metrics"])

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

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": mlflow}):
            report = run_e2e_trial(
                E2ETrialConfig(
                    run_id="tracked",
                    output_dir=Path(directory),
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    mlflow_experiment_name="issue-70-validation",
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
        self.assertEqual(logged_metrics["lm_eval.finalist_logged"], 1.0)
        self.assertEqual(logged_tags["slm.schema.version"], "v5")
        self.assertEqual(logged_tags["slm.base_model"], "local-linear-teacher")
        self.assertIn("slm.artifact.exported_model", logged_tags)
        self.assertEqual(report.mlflow["tracking"]["run_id"], "mlflow-run-1")
        self.assertEqual(report.mlflow["tracking"]["schema_version"], "v5")
        self.assertEqual(report.mlflow["tracking"]["verified_objective_metric"], "objective.benchmark_score")
        self.assertEqual(report.mlflow["tracking"]["verified_lineage_tag"], "slm.artifact.exported_model")
        self.assertEqual(report.mlflow["tracking"]["verified_report_artifact"], "validation-report.json")
        self.assertEqual(payload["mlflow"]["tracking"]["run_id"], "mlflow-run-1")


if __name__ == "__main__":
    unittest.main()
