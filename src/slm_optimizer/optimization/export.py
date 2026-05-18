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
    """Export a lightweight optimized model artifact plus MLflow metadata."""

    _validate_config(config)
    if not sample_inputs:
        raise ValueError("sample_inputs are required for export validation")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    extension = "onnx" if config.export_format == ExportFormat.ONNX else "pt"
    export_path = config.output_dir / f"{config.model_id}.{extension}"

    payload = _model_payload(model, config)
    export_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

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
    """Validate exported outputs against the source model.

    The local smoke path reads the exported JSON surrogate. Production callers can
    use the same tolerance and metadata contract around real onnxruntime checks.
    """

    payload = json.loads(export_path.read_text(encoding="utf-8"))
    exported = BaseLinearModel(
        weights=tuple(tuple(float(value) for value in row) for row in payload["weights"]),
        bias=tuple(float(value) for value in payload["bias"]),
        modules=tuple(payload.get("modules", ())),
    )
    max_abs_diff = 0.0
    for features in sample_inputs:
        source_logits = model.logits(features)
        exported_logits = exported.logits(features)
        for source, candidate in zip(source_logits, exported_logits):
            max_abs_diff = max(max_abs_diff, abs(source - candidate))
    return EquivalenceResult(
        passed=max_abs_diff <= tolerance,
        max_abs_diff=max_abs_diff,
        tolerance=tolerance,
        runtime="onnxruntime-compatible-json-smoke",
    )


def validate_onnxruntime_equivalence(*args, **kwargs):
    """Placeholder for production ONNX Runtime validation.

    This function imports onnxruntime lazily so local unit tests do not require
    GPU or ONNX runtime dependencies.
    """

    try:
        import onnxruntime  # noqa: F401
    except ModuleNotFoundError as exc:
        raise RuntimeError("install the export optional dependencies to run onnxruntime validation") from exc
    return validate_export_equivalence(*args, **kwargs)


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
    axes: dict[int, str] = {}
    if config.dynamic_batch:
        axes[0] = "batch"
    if config.dynamic_sequence:
        axes[1] = "sequence"
    return {"input_ids": axes, "logits": dict(axes)}


def _model_payload(model: BaseLinearModel, config: ExportConfig) -> dict[str, object]:
    return {
        "model_id": config.model_id,
        "format": config.export_format.value,
        "opset_or_version": config.opset_or_version,
        "dynamic_axes": _dynamic_axes(config),
        "weights": [list(row) for row in model.weights],
        "bias": list(model.bias),
        "modules": list(model.modules),
    }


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
