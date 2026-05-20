import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization import (
    QwenSoakTrackingConfig,
    build_qwen_soak_tracking_payload,
    log_qwen_soak_to_mlflow,
)


def write_reports(root: Path) -> tuple[Path, Path, Path]:
    quality = root / "quality.json"
    materialization = root / "materialization.json"
    benchmark = root / "benchmark.json"
    quality.write_text(
        json.dumps(
            {
                "run_id": "quality-run",
                "model_id": "Qwen/Qwen2-1.5B",
                "candidates": [
                    {
                        "candidate_id": "candidate-a",
                        "accepted": True,
                        "heldout_loss": 5.0,
                        "perplexity": 148.4,
                        "loss_regression": 0.01,
                        "depth_layers": [1],
                        "width_keep_ratio": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    materialization.write_text(
        json.dumps(
            {
                "run_id": "materialization-run",
                "candidates": [
                    {
                        "candidate_id": "candidate-a",
                        "candidate_dir": "/tmp/candidate-a",
                        "artifact_uri": "s3://mlflow/artifacts/candidate-a",
                        "pruning": {"depth_layers": [1], "width_keep_ratio": 1.0},
                        "validation": {"accepted": True, "required_files_present": True},
                        "mlflow": {"run_id": "candidate-run-a"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    benchmark.write_text(
        json.dumps(
            {
                "run_id": "benchmark-run",
                "candidates": [
                    {
                        "candidate_id": "candidate-a",
                        "candidate_dir": "/tmp/candidate-a",
                        "artifact_uri": "s3://mlflow/artifacts/candidate-a",
                        "benchmark_passed": True,
                        "latency_p50_seconds": 0.1,
                        "latency_p95_seconds": 0.2,
                        "tokens_per_second": 42.0,
                        "gpu_memory_allocated_mb": 1024.0,
                        "gpu_memory_peak_mb": 2048.0,
                        "load_time_seconds": 3.5,
                        "rank": 1,
                        "failure_modes": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return quality, materialization, benchmark


class QwenSoakTrackingTests(unittest.TestCase):
    def test_builds_candidate_payload_and_aggregate_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            quality, materialization, benchmark = write_reports(root)
            payload = build_qwen_soak_tracking_payload(
                QwenSoakTrackingConfig(
                    run_id="soak-139",
                    output_dir=root / "tracking",
                    mlflow_experiment_name="qwen-soak-139",
                    quality_report_path=quality,
                    materialization_report_path=materialization,
                    benchmark_report_path=benchmark,
                )
            )
            candidate = payload.candidates[0]
            artifacts = {name: Path(path).exists() for name, path in payload.aggregate_artifacts.items()}

        self.assertEqual(payload.mlflow_experiment_name, "qwen-soak-139")
        self.assertEqual(candidate.existing_mlflow_run_id, "candidate-run-a")
        self.assertEqual(candidate.params["candidate_id"], "candidate-a")
        self.assertEqual(candidate.params["soak.artifact_uri"], "s3://mlflow/artifacts/candidate-a")
        self.assertEqual(candidate.metrics["benchmark.latency_p95_seconds"], 0.2)
        self.assertEqual(candidate.metrics["benchmark.gpu_memory_peak_mb"], 2048.0)
        self.assertEqual(candidate.metrics["candidate.rank"], 1.0)
        self.assertTrue(all(artifacts.values()))

    def test_logs_one_mlflow_run_per_candidate_and_artifacts_are_attached(self):
        mlflow = mock.MagicMock()
        active_run = types.SimpleNamespace(info=types.SimpleNamespace(run_id="candidate-run-a"))
        mlflow.start_run.return_value.__enter__.return_value = active_run
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": mlflow}):
            root = Path(directory)
            quality, materialization, benchmark = write_reports(root)
            payload = log_qwen_soak_to_mlflow(
                QwenSoakTrackingConfig(
                    run_id="soak-139",
                    output_dir=root / "tracking",
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    mlflow_experiment_name="qwen-soak-139",
                    quality_report_path=quality,
                    materialization_report_path=materialization,
                    benchmark_report_path=benchmark,
                )
            )

        self.assertEqual(len(payload.candidates), 1)
        mlflow.set_experiment.assert_called_once_with("qwen-soak-139")
        mlflow.start_run.assert_called_once()
        self.assertEqual(mlflow.start_run.call_args.kwargs["run_id"], "candidate-run-a")
        self.assertIn("benchmark.latency_p95_seconds", mlflow.log_metrics.call_args.args[0])
        mlflow.log_artifacts.assert_called_once()


if __name__ == "__main__":
    unittest.main()
