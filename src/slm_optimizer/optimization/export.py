"""Model export primitives for the Epic 2 optimization loop."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping, Sequence

from .lora import BaseLinearModel
from .pruning import ArtifactConvention


class ExportFormat(str, Enum):
    ONNX = "onnx"
    TORCHSCRIPT = "torchscript"


@dataclass(frozen=True)
class ExportConfig:
    model_id: str
    run_id: str
    source_artifact_uri: str
    output_dir: Path
    export_format: ExportFormat
    opset_or_version: int = 17
    dynamic_batch: bool = True
    dynamic_sequence: bool = True
    pruning_regime: str = "unknown"
    kd_config: str = "unknown"
    lora_merged: bool = False
    artifact_root: str = "s3://mlflow/artifacts/slm-optimizer"
    experiment_name: str = "slm-optimizer"
    tolerance: float = 1e-5


@dataclass(frozen=True)
class ExportMetadata:
    model_id: str
    run_id: str
    source_artifact_uri: str
    export_format: str
    opset_or_version: int
    dynamic_axes: Mapping[str, Mapping[int, str]]
    pruning_regime: str
    kd_config: str
    lora_merged: bool
    artifact_uri: str
    artifact_size_bytes: int
    validation_passed: bool
    max_abs_diff: float
    error: str | None = None

    def mlflow_params(self) -> dict[str, str]:
        return {
            "model_id": self.model_id,
            "source_run_id": self.run_id,
            "source_artifact_uri": self.source_artifact_uri,
            "export_format": self.export_format,
            "opset_or_version": str(self.opset_or_version),
            "pruning_regime": self.pruning_regime,
            "kd_config": self.kd_config,
            "lora_merged": str(self.lora_merged).lower(),
            "artifact_uri": self.artifact_uri,
            "validation_passed": str(self.validation_passed).lower(),
        }

    def mlflow_metrics(self) -> dict[str, float]:
        return {
            "export_artifact_size_bytes": float(self.artifact_size_bytes),
            "export_max_abs_diff": self.max_abs_diff,
            "export_validation_passed": float(self.validation_passed),
        }


@dataclass(frozen=True)
class ExportResult:
    path: Path
    metadata_path: Path
    metadata: ExportMetadata


@dataclass(frozen=True)
class EquivalenceResult:
    passed: bool
    max_abs_diff: float
    tolerance: float
    runtime: str


def export_optimized_model(
    model: BaseLinearModel,
    config: ExportConfig,
    *,
    sample_inputs: Sequence[Sequence[float]],
) -> ExportResult:
    """Export an optimized model artifact plus MLflow metadata."""

    _validate_config(config)
    if not sample_inputs:
        raise ValueError("sample_inputs are required for export validation")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    extension = "onnx" if config.export_format == ExportFormat.ONNX else "pt"
    export_path = config.output_dir / f"{config.model_id}.{extension}"

    if config.export_format == ExportFormat.ONNX:
        _export_onnx(model, config, export_path, sample_inputs)
        equivalence = validate_onnxruntime_equivalence(model, export_path, sample_inputs, tolerance=config.tolerance)
    else:
        _export_torchscript(model, export_path, sample_inputs)
        equivalence = validate_export_equivalence(model, export_path, sample_inputs, tolerance=config.tolerance)

    artifact_uri = ArtifactConvention(
        config.artifact_root,
        config.experiment_name,
        config.run_id,
        stage="export",
    ).uri_for(export_path.name)
    metadata = ExportMetadata(
        model_id=config.model_id,
        run_id=config.run_id,
        source_artifact_uri=config.source_artifact_uri,
        export_format=config.export_format.value,
        opset_or_version=config.opset_or_version,
        dynamic_axes=_dynamic_axes(config),
        pruning_regime=config.pruning_regime,
        kd_config=config.kd_config,
        lora_merged=config.lora_merged,
        artifact_uri=artifact_uri,
        artifact_size_bytes=export_path.stat().st_size,
        validation_passed=equivalence.passed,
        max_abs_diff=equivalence.max_abs_diff,
    )
    metadata_path = config.output_dir / f"{config.model_id}.metadata.json"
    metadata_path.write_text(json.dumps(_metadata_payload(metadata), indent=2, sort_keys=True), encoding="utf-8")
    return ExportResult(path=export_path, metadata_path=metadata_path, metadata=metadata)


def validate_export_equivalence(
    model: BaseLinearModel,
    export_path: Path,
    sample_inputs: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-5,
) -> EquivalenceResult:
    """Validate exported TorchScript outputs against the source model."""

    if export_path.suffix == ".onnx":
        return validate_onnxruntime_equivalence(model, export_path, sample_inputs, tolerance=tolerance)
    exported = _load_torchscript_model(export_path)
    max_abs_diff = _max_abs_diff(model, _torchscript_logits(exported, sample_inputs), sample_inputs)
    return EquivalenceResult(
        passed=max_abs_diff <= tolerance,
        max_abs_diff=max_abs_diff,
        tolerance=tolerance,
        runtime="torchscript",
    )


def validate_onnxruntime_equivalence(
    model: BaseLinearModel,
    export_path: Path,
    sample_inputs: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-5,
) -> EquivalenceResult:
    """Validate exported ONNX outputs with ONNX Runtime."""

    try:
        import onnxruntime
    except ModuleNotFoundError as exc:
        raise RuntimeError("install the export optional dependencies to run onnxruntime validation") from exc

    session = onnxruntime.InferenceSession(str(export_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: _onnxruntime_sample_inputs(sample_inputs)})[0]
    max_abs_diff = _max_abs_diff(model, outputs.tolist(), sample_inputs)
    return EquivalenceResult(
        passed=max_abs_diff <= tolerance,
        max_abs_diff=max_abs_diff,
        tolerance=tolerance,
        runtime="onnxruntime",
    )


def export_script_arguments(config: ExportConfig) -> dict[str, object]:
    """Return CLI/pipeline argument names expected by the export step."""

    return {
        "model_id": config.model_id,
        "run_id": config.run_id,
        "source_artifact_uri": config.source_artifact_uri,
        "output_dir": str(config.output_dir),
        "export_format": config.export_format.value,
        "opset_or_version": config.opset_or_version,
        "dynamic_batch": config.dynamic_batch,
        "dynamic_sequence": config.dynamic_sequence,
    }


def unsupported_export_error(model_id: str, export_format: ExportFormat, reason: str) -> ExportMetadata:
    """Surface unsupported architecture/operator failures as metadata."""

    return ExportMetadata(
        model_id=model_id,
        run_id="unknown",
        source_artifact_uri="unknown",
        export_format=export_format.value,
        opset_or_version=0,
        dynamic_axes={},
        pruning_regime="unknown",
        kd_config="unknown",
        lora_merged=False,
        artifact_uri="",
        artifact_size_bytes=0,
        validation_passed=False,
        max_abs_diff=0.0,
        error=reason,
    )


def _validate_config(config: ExportConfig) -> None:
    if not config.model_id:
        raise ValueError("model_id is required")
    if not config.run_id:
        raise ValueError("run_id is required")
    if not config.source_artifact_uri:
        raise ValueError("source_artifact_uri is required")
    if config.opset_or_version <= 0:
        raise ValueError("opset_or_version must be positive")
    if config.tolerance <= 0:
        raise ValueError("tolerance must be positive")


def _dynamic_axes(config: ExportConfig) -> dict[str, dict[int, str]]:
    input_axes: dict[int, str] = {}
    output_axes: dict[int, str] = {}
    if config.dynamic_batch:
        input_axes[0] = "batch"
        output_axes[0] = "batch"
    if config.dynamic_sequence:
        input_axes[1] = "sequence"
    return {"features": input_axes, "logits": output_axes}


def _export_onnx(
    model: BaseLinearModel,
    config: ExportConfig,
    export_path: Path,
    sample_inputs: Sequence[Sequence[float]],
) -> None:
    torch = _require_torch()
    module = _torch_linear_module(model)
    module.eval()
    dynamic_axes = _dynamic_axes(config) if config.dynamic_batch else None
    with torch.no_grad():
        torch.onnx.export(
            module,
            _torch_sample_inputs(sample_inputs[:1]),
            str(export_path),
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=config.opset_or_version,
            dynamo=False,
        )


def _export_torchscript(model: BaseLinearModel, export_path: Path, sample_inputs: Sequence[Sequence[float]]) -> None:
    torch = _require_torch()
    module = _torch_linear_module(model)
    module.eval()
    with torch.no_grad():
        traced = torch.jit.trace(module, _torch_sample_inputs(sample_inputs[:1]))
        traced.save(str(export_path))


def _load_torchscript_model(export_path: Path):
    torch = _require_torch()
    loaded = torch.jit.load(str(export_path), map_location="cpu")
    loaded.eval()
    return loaded


def _torch_linear_module(model: BaseLinearModel):
    torch = _require_torch()

    class LinearModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            weights = torch.tensor(model.weights, dtype=torch.float32)
            bias = torch.tensor(model.bias, dtype=torch.float32)
            self.linear = torch.nn.Linear(weights.shape[1], weights.shape[0])
            with torch.no_grad():
                self.linear.weight.copy_(weights)
                self.linear.bias.copy_(bias)

        def forward(self, features):
            return self.linear(features)

    return LinearModule()


def _torchscript_logits(exported, sample_inputs: Sequence[Sequence[float]]) -> list[list[float]]:
    torch = _require_torch()
    with torch.no_grad():
        return exported(_torch_sample_inputs(sample_inputs)).detach().cpu().tolist()


def _torch_sample_inputs(sample_inputs: Sequence[Sequence[float]]):
    torch = _require_torch()
    return torch.tensor(sample_inputs, dtype=torch.float32)


def _onnxruntime_sample_inputs(sample_inputs: Sequence[Sequence[float]]):
    try:
        import numpy
    except ModuleNotFoundError as exc:
        raise RuntimeError("install the export optional dependencies to run onnxruntime validation") from exc
    return numpy.asarray(sample_inputs, dtype=numpy.float32)


def _max_abs_diff(
    model: BaseLinearModel,
    exported_logits_batch: Sequence[Sequence[float]],
    sample_inputs: Sequence[Sequence[float]],
) -> float:
    max_abs_diff = 0.0
    for features, exported_logits in zip(sample_inputs, exported_logits_batch):
        source_logits = model.logits(features)
        for source, candidate in zip(source_logits, exported_logits):
            max_abs_diff = max(max_abs_diff, abs(source - candidate))
    return max_abs_diff


def _require_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError("install the export optional dependencies to export runtime artifacts") from exc
    return torch


def _metadata_payload(metadata: ExportMetadata) -> dict[str, object]:
    return {
        "model_id": metadata.model_id,
        "run_id": metadata.run_id,
        "source_artifact_uri": metadata.source_artifact_uri,
        "export_format": metadata.export_format,
        "opset_or_version": metadata.opset_or_version,
        "dynamic_axes": metadata.dynamic_axes,
        "pruning_regime": metadata.pruning_regime,
        "kd_config": metadata.kd_config,
        "lora_merged": metadata.lora_merged,
        "artifact_uri": metadata.artifact_uri,
        "artifact_size_bytes": metadata.artifact_size_bytes,
        "validation_passed": metadata.validation_passed,
        "max_abs_diff": metadata.max_abs_diff,
        "error": metadata.error,
    }
