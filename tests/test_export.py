import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization import (
    BaseLinearModel,
    ExportConfig,
    ExportFormat,
    export_optimized_model,
    export_script_arguments,
    unsupported_export_error,
    validate_export_equivalence,
    validate_onnxruntime_equivalence,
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
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
        except ModuleNotFoundError as exc:
            self.skipTest(f"ONNX export dependencies are not installed: {exc.name}")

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
            artifact_prefix = result.path.read_bytes()[:1]

        self.assertEqual(result.path.suffix, ".onnx")
        self.assertNotEqual(artifact_prefix, b"{")
        self.assertTrue(result.metadata.validation_passed)
        self.assertLessEqual(result.metadata.max_abs_diff, 1e-5)
        self.assertEqual(metadata["dynamic_axes"]["features"]["0"], "batch")
        self.assertEqual(metadata["dynamic_axes"]["features"]["1"], "sequence")
        self.assertEqual(result.metadata.mlflow_params()["pruning_regime"], "joint")
        self.assertEqual(result.metadata.mlflow_params()["kd_config"], "flex_kd")
        self.assertEqual(result.metadata.mlflow_params()["lora_merged"], "true")
        self.assertGreater(result.metadata.mlflow_metrics()["export_artifact_size_bytes"], 0.0)

    def test_onnx_export_honors_sequence_only_dynamic_axes(self):
        try:
            import onnx
            import onnxruntime  # noqa: F401
        except ModuleNotFoundError as exc:
            self.skipTest(f"ONNX export dependencies are not installed: {exc.name}")

        with tempfile.TemporaryDirectory() as directory:
            result = export_optimized_model(
                model(),
                ExportConfig(
                    model_id="student-small",
                    run_id="run-59",
                    source_artifact_uri="s3://mlflow/artifacts/slm-optimizer/run/kd/student-checkpoint",
                    output_dir=Path(directory),
                    export_format=ExportFormat.ONNX,
                    dynamic_batch=False,
                    dynamic_sequence=True,
                ),
                sample_inputs=((1.0, 0.0),),
            )
            exported = onnx.load(str(result.path))

        dims = exported.graph.input[0].type.tensor_type.shape.dim
        self.assertEqual(dims[0].dim_value, 1)
        self.assertEqual(dims[1].dim_param, "sequence")

    def test_torchscript_export_is_produced_when_requested(self):
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError as exc:
            self.skipTest(f"TorchScript export dependency is not installed: {exc.name}")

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
            artifact_prefix = result.path.read_bytes()[:1]

        self.assertEqual(result.path.suffix, ".pt")
        self.assertNotEqual(artifact_prefix, b"{")
        self.assertEqual(result.metadata.export_format, "torchscript")
        self.assertTrue(result.metadata.validation_passed)

    def test_equivalence_check_fails_cleanly_when_export_differs(self):
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError as exc:
            self.skipTest(f"TorchScript export dependency is not installed: {exc.name}")

        with tempfile.TemporaryDirectory() as directory:
            bad = BaseLinearModel(
                weights=((99.0, 0.0), (0.0, 1.0)),
                bias=(0.0, 0.0),
            )
            exported = export_optimized_model(
                bad,
                ExportConfig(
                    model_id="bad",
                    run_id="run-59",
                    source_artifact_uri="s3://mlflow/artifacts/slm-optimizer/run/lora/merged-model",
                    output_dir=Path(directory),
                    export_format=ExportFormat.TORCHSCRIPT,
                    opset_or_version=2,
                ),
                sample_inputs=((1.0, 0.0),),
            )

            result = validate_export_equivalence(model(), exported.path, ((1.0, 0.0),), tolerance=1e-5)

        self.assertFalse(result.passed)
        self.assertGreater(result.max_abs_diff, 1.0)

    def test_onnxruntime_validation_uses_inference_session(self):
        class FakeInput:
            name = "features"

        class FakeSession:
            def __init__(self, path, providers):
                self.path = path
                self.providers = providers

            def get_inputs(self):
                return [FakeInput()]

            def run(self, output_names, inputs):
                self.inputs = inputs
                return [mock.Mock(tolist=lambda: [[1.1, -0.45]])]

        fake_onnxruntime = mock.Mock(InferenceSession=FakeSession)
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            sys.modules,
            {"onnxruntime": fake_onnxruntime},
        ):
            path = Path(directory) / "model.onnx"
            path.write_bytes(b"real onnx bytes")
            result = validate_onnxruntime_equivalence(model(), path, ((1.0, 0.0),), tolerance=1e-5)

        self.assertTrue(result.passed)
        self.assertEqual(result.runtime, "onnxruntime")

    def test_onnxruntime_validation_does_not_require_torch(self):
        class FakeInput:
            name = "features"

        class FakeSession:
            def __init__(self, path, providers):
                pass

            def get_inputs(self):
                return [FakeInput()]

            def run(self, output_names, inputs):
                return [mock.Mock(tolist=lambda: [[1.1, -0.45]])]

        captured = {}
        class CapturingSession(FakeSession):
            def run(self, output_names, inputs):
                captured["inputs"] = inputs
                return [mock.Mock(tolist=lambda: [[1.1, -0.45]])]

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            sys.modules,
            {"onnxruntime": mock.Mock(InferenceSession=CapturingSession), "numpy": None, "torch": None},
        ):
            path = Path(directory) / "model.onnx"
            path.write_bytes(b"real onnx bytes")
            result = validate_onnxruntime_equivalence(model(), path, ((1.0, 0.0),), tolerance=1e-5)

        self.assertTrue(result.passed)
        self.assertEqual(captured["inputs"]["features"], [[1.0, 0.0]])

    def test_unsupported_export_failure_is_structured_metadata(self):
        metadata = unsupported_export_error("custom-arch", ExportFormat.ONNX, "unsupported operator aten::custom")

        self.assertFalse(metadata.validation_passed)
        self.assertEqual(metadata.error, "unsupported operator aten::custom")
        self.assertEqual(metadata.mlflow_metrics()["export_validation_passed"], 0.0)


if __name__ == "__main__":
    unittest.main()
