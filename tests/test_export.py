import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization import (
    BaseLinearModel,
    ExportConfig,
    ExportFormat,
    export_optimized_model,
    export_script_arguments,
    unsupported_export_error,
    validate_export_equivalence,
)


def model():
    return BaseLinearModel(
        weights=((1.0, -0.5), (-0.25, 0.75)),
        bias=(0.1, -0.2),
    )


class ExportTests(unittest.TestCase):
    def test_export_script_arguments_cover_pipeline_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            config = ExportConfig(
                model_id="student-small",
                run_id="run-59",
                source_artifact_uri="s3://mlflow/artifacts/slm-optimizer/run/kd/student-checkpoint",
                output_dir=Path(directory),
                export_format=ExportFormat.ONNX,
                opset_or_version=17,
            )

            args = export_script_arguments(config)

        self.assertEqual(args["model_id"], "student-small")
        self.assertEqual(args["run_id"], "run-59")
        self.assertEqual(args["source_artifact_uri"], config.source_artifact_uri)
        self.assertEqual(args["export_format"], "onnx")
        self.assertEqual(args["opset_or_version"], 17)
        self.assertTrue(args["dynamic_batch"])
        self.assertTrue(args["dynamic_sequence"])

    def test_onnx_export_records_dynamic_axes_and_validates_equivalence(self):
        with tempfile.TemporaryDirectory() as directory:
            result = export_optimized_model(
                model(),
                ExportConfig(
                    model_id="student-small",
                    run_id="run-59",
                    source_artifact_uri="s3://mlflow/artifacts/slm-optimizer/run/kd/student-checkpoint",
                    output_dir=Path(directory),
                    export_format=ExportFormat.ONNX,
                    pruning_regime="joint",
                    kd_config="flex_kd",
                    lora_merged=True,
                ),
                sample_inputs=((1.0, 0.0), (0.0, 1.0)),
            )

            metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))

        self.assertEqual(result.path.suffix, ".onnx")
        self.assertTrue(result.metadata.validation_passed)
        self.assertEqual(result.metadata.max_abs_diff, 0.0)
        self.assertEqual(metadata["dynamic_axes"]["input_ids"]["0"], "batch")
        self.assertEqual(metadata["dynamic_axes"]["input_ids"]["1"], "sequence")
        self.assertEqual(result.metadata.mlflow_params()["pruning_regime"], "joint")
        self.assertEqual(result.metadata.mlflow_params()["kd_config"], "flex_kd")
        self.assertEqual(result.metadata.mlflow_params()["lora_merged"], "true")
        self.assertGreater(result.metadata.mlflow_metrics()["export_artifact_size_bytes"], 0.0)

    def test_torchscript_export_is_produced_when_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            result = export_optimized_model(
                model(),
                ExportConfig(
                    model_id="student-small",
                    run_id="run-59",
                    source_artifact_uri="s3://mlflow/artifacts/slm-optimizer/run/lora/merged-model",
                    output_dir=Path(directory),
                    export_format=ExportFormat.TORCHSCRIPT,
                    opset_or_version=2,
                ),
                sample_inputs=((1.0, 0.0),),
            )

        self.assertEqual(result.path.suffix, ".pt")
        self.assertEqual(result.metadata.export_format, "torchscript")
        self.assertTrue(result.metadata.validation_passed)

    def test_equivalence_check_fails_cleanly_when_export_differs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.onnx"
            path.write_text(
                json.dumps(
                    {
                        "weights": [[99.0, 0.0], [0.0, 1.0]],
                        "bias": [0.0, 0.0],
                        "modules": [],
                    }
                ),
                encoding="utf-8",
            )

            result = validate_export_equivalence(model(), path, ((1.0, 0.0),), tolerance=1e-5)

        self.assertFalse(result.passed)
        self.assertGreater(result.max_abs_diff, 1.0)

    def test_unsupported_export_failure_is_structured_metadata(self):
        metadata = unsupported_export_error("custom-arch", ExportFormat.ONNX, "unsupported operator aten::custom")

        self.assertFalse(metadata.validation_passed)
        self.assertEqual(metadata.error, "unsupported operator aten::custom")
        self.assertEqual(metadata.mlflow_metrics()["export_validation_passed"], 0.0)


if __name__ == "__main__":
    unittest.main()
