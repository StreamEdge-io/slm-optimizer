import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization import (
    QwenCandidateMaterializationConfig,
    materialize_qwen_candidates,
)


class FakeTokenizer:
    load_kwargs = {}

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_kwargs = {"model_id": model_id, **kwargs}
        return cls()

    def save_pretrained(self, path):
        Path(path, "tokenizer.json").write_text("{}", encoding="utf-8")
        Path(path, "tokenizer_config.json").write_text("{}", encoding="utf-8")


class FakeModel:
    load_kwargs = {}

    def __init__(self):
        self.config = types.SimpleNamespace(num_hidden_layers=4, layer_types=["full_attention"] * 4)
        self.model = types.SimpleNamespace(layers=["layer-0", "layer-1", "layer-2", "layer-3"])

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_kwargs = {"model_id": model_id, **kwargs}
        return cls()

    def save_pretrained(self, path):
        Path(path, "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen2",
                    "num_hidden_layers": self.config.num_hidden_layers,
                    "layer_types": self.config.layer_types,
                }
            ),
            encoding="utf-8",
        )
        Path(path, "model.safetensors").write_bytes(b"fake-weights")


def write_quality_report(path: Path, *, width_keep_ratio: float = 1.0, include_width_targets: bool = True) -> None:
    accepted_candidate = {
        "candidate_id": "depth1",
        "accepted": True,
        "heldout_loss": 5.1,
        "perplexity": 164.021907,
        "loss_regression": 0.02,
        "depth_layers": [1],
        "width_keep_ratio": width_keep_ratio,
    }
    if include_width_targets:
        accepted_candidate["width_targets"] = ["self_attn", "mlp"]
    path.write_text(
        json.dumps(
            {
                "run_id": "quality-run-137",
                "model_id": "Qwen/Qwen2-1.5B",
                "base_heldout_loss": 5.0,
                "base_perplexity": 148.413159,
                "max_loss_regression": 0.05,
                "candidates": [
                    accepted_candidate,
                    {
                        "candidate_id": "rejected",
                        "accepted": False,
                        "heldout_loss": 9.0,
                        "perplexity": 8103.083928,
                        "loss_regression": 0.8,
                        "depth_layers": [2],
                        "width_keep_ratio": 1.0,
                        "width_targets": ["self_attn"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )


class QwenCandidateMaterializationTests(unittest.TestCase):
    def test_materializes_hf_candidate_directory_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(report_path)

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-137",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
            )
            candidate_dir = output_dir / "depth1"
            manifest = json.loads((candidate_dir / "manifest.json").read_text(encoding="utf-8"))
            config = json.loads((candidate_dir / "config.json").read_text(encoding="utf-8"))
            file_checks = {
                "weights": (candidate_dir / "model.safetensors").exists(),
                "tokenizer": (candidate_dir / "tokenizer.json").exists(),
                "metadata": (candidate_dir / "pruning_metadata.json").exists(),
                "card": (candidate_dir / "README.md").exists(),
            }

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(report.skipped_count, 0)
        self.assertEqual(config["num_hidden_layers"], 3)
        self.assertEqual(len(config["layer_types"]), 3)
        self.assertTrue(file_checks["weights"])
        self.assertTrue(file_checks["tokenizer"])
        self.assertTrue(file_checks["metadata"])
        self.assertTrue(file_checks["card"])
        self.assertEqual(manifest["candidate_id"], "depth1")
        self.assertEqual(manifest["pruning"]["removed_layer_count"], 1)
        self.assertTrue(manifest["validation"]["latency_claim_ready"])
        self.assertEqual(FakeModel.load_kwargs["local_files_only"], True)
        self.assertEqual(FakeTokenizer.load_kwargs["local_files_only"], True)

    def test_width_candidates_are_not_latency_ready_without_explicit_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(report_path, width_keep_ratio=0.95)

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-137",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
            )

        self.assertEqual(report.materialized_count, 0)
        self.assertEqual(report.skipped_count, 1)
        self.assertIn("width-pruned candidates", report.skipped_candidates[0]["reason"])

    def test_width_pruned_candidates_require_target_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(report_path, width_keep_ratio=0.95, include_width_targets=False)

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-137",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                    allow_width_dense_fallback=True,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
            )

        self.assertEqual(report.materialized_count, 0)
        self.assertEqual(report.skipped_count, 1)
        self.assertIn("width_targets metadata", report.skipped_candidates[0]["reason"])

    def test_manifest_exposes_mlflow_lineage_payload_and_logs_artifact(self):
        mlflow = mock.MagicMock()
        active_run = types.SimpleNamespace(info=types.SimpleNamespace(run_id="mlflow-materialized-depth1"))
        mlflow.start_run.return_value.__enter__.return_value = active_run
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": mlflow}):
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(report_path)

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-137",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    mlflow_experiment_name="qwen-candidates",
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
            )

        manifest = report.candidates[0]
        self.assertEqual(manifest.mlflow["run_id"], "mlflow-materialized-depth1")
        self.assertEqual(manifest.mlflow_params()["base_model_id"], "Qwen/Qwen2-1.5B")
        self.assertEqual(manifest.mlflow_params()["source_quality_run_id"], "quality-run-137")
        self.assertEqual(manifest.mlflow_metrics()["artifact.latency_claim_ready"], 1.0)
        mlflow.log_artifacts.assert_called_once()

    def test_caller_owned_mlflow_mode_skips_stage_run_creation(self):
        mlflow = mock.MagicMock()
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": mlflow}):
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(report_path)

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-137",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    mlflow_logging_mode="caller-owned",
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
            )

        self.assertTrue(report.candidates[0].mlflow["caller_owned"])
        mlflow.start_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
