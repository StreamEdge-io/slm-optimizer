"""Materialize accepted Qwen quality-search candidates as deployable artifacts."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .pruning import ArtifactConvention
from .qwen_quality_search import DEFAULT_QWEN_MODEL_ID

MLFLOW_LOGGING_STANDALONE = "standalone"
MLFLOW_LOGGING_CALLER_OWNED = "caller-owned"
MLFLOW_LOGGING_MODES = (MLFLOW_LOGGING_STANDALONE, MLFLOW_LOGGING_CALLER_OWNED)


@dataclass(frozen=True)
class QwenCandidateMaterializationConfig:
    """Configuration for turning accepted quality-search masks into HF artifacts."""

    run_id: str
    quality_report_path: Path
    output_dir: Path
    model_id: str = DEFAULT_QWEN_MODEL_ID
    local_files_only: bool = True
    artifact_root: str = "s3://mlflow/artifacts/slm-optimizer"
    experiment_name: str = "qwen-materialization"
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "qwen-materialization"
    mlflow_logging_mode: str = MLFLOW_LOGGING_STANDALONE
    allow_width_dense_fallback: bool = False


@dataclass(frozen=True)
class QwenCandidateArtifactManifest:
    """Manifest stored with each deployable candidate directory."""

    candidate_id: str
    artifact_uri: str
    candidate_dir: Path
    base_model_id: str
    source_quality_run_id: str
    source_quality_report: str
    deployable_format: str
    serving_compatibility: tuple[str, ...]
    pruning: Mapping[str, object]
    quality: Mapping[str, object]
    validation: Mapping[str, object]
    files: tuple[str, ...]
    mlflow: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "qwen-candidate-artifact-v1",
            "candidate_id": self.candidate_id,
            "artifact_uri": self.artifact_uri,
            "candidate_dir": str(self.candidate_dir),
            "base_model_id": self.base_model_id,
            "source_quality_run_id": self.source_quality_run_id,
            "source_quality_report": self.source_quality_report,
            "deployable_format": self.deployable_format,
            "serving_compatibility": list(self.serving_compatibility),
            "pruning": dict(self.pruning),
            "quality": dict(self.quality),
            "validation": dict(self.validation),
            "files": list(self.files),
            "mlflow": dict(self.mlflow),
        }

    def mlflow_params(self) -> dict[str, str]:
        pruning = dict(self.pruning)
        validation = dict(self.validation)
        return {
            "schema.version": "qwen-candidate-artifact-v1",
            "candidate_id": self.candidate_id,
            "base_model_id": self.base_model_id,
            "source_quality_run_id": self.source_quality_run_id,
            "artifact_uri": self.artifact_uri,
            "deployable_format": self.deployable_format,
            "depth_layers": ",".join(str(index) for index in pruning.get("depth_layers", ())),
            "width_keep_ratio": str(pruning.get("width_keep_ratio", "")),
            "width_targets": ",".join(str(target) for target in pruning.get("width_targets", ())),
            "latency_claim_ready": str(validation.get("latency_claim_ready", False)).lower(),
        }

    def mlflow_metrics(self) -> dict[str, float]:
        quality = dict(self.quality)
        pruning = dict(self.pruning)
        validation = dict(self.validation)
        return {
            "quality.heldout_loss": float(quality["heldout_loss"]),
            "quality.perplexity": float(quality["perplexity"]),
            "quality.loss_regression": float(quality["loss_regression"]),
            "pruning.removed_layer_count": float(pruning["removed_layer_count"]),
            "pruning.width_keep_ratio": float(pruning["width_keep_ratio"]),
            "artifact.required_files_present": float(validation["required_files_present"]),
            "artifact.latency_claim_ready": float(validation["latency_claim_ready"]),
        }


@dataclass(frozen=True)
class QwenCandidateMaterializationReport:
    run_id: str
    model_id: str
    source_quality_run_id: str
    materialized_count: int
    skipped_count: int
    wall_clock_seconds: float
    candidates: tuple[QwenCandidateArtifactManifest, ...]
    skipped_candidates: tuple[Mapping[str, object], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "qwen-candidate-materialization-report-v1",
            "run_id": self.run_id,
            "model_id": self.model_id,
            "source_quality_run_id": self.source_quality_run_id,
            "materialized_count": self.materialized_count,
            "skipped_count": self.skipped_count,
            "wall_clock_seconds": self.wall_clock_seconds,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "skipped_candidates": [dict(candidate) for candidate in self.skipped_candidates],
        }


def materialize_qwen_candidates(
    config: QwenCandidateMaterializationConfig,
    *,
    tokenizer_cls: Any | None = None,
    model_cls: Any | None = None,
) -> QwenCandidateMaterializationReport:
    """Create Hugging Face-compatible directories for accepted Qwen candidates."""

    start = time.monotonic()
    if config.mlflow_logging_mode not in MLFLOW_LOGGING_MODES:
        raise ValueError(f"mlflow_logging_mode must be one of {', '.join(MLFLOW_LOGGING_MODES)}")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    quality_report = json.loads(config.quality_report_path.read_text(encoding="utf-8"))
    accepted_candidates = [candidate for candidate in quality_report["candidates"] if candidate.get("accepted")]
    tokenizer_runtime, model_runtime = _resolve_hf_runtime(tokenizer_cls, model_cls)
    manifests: list[QwenCandidateArtifactManifest] = []
    skipped: list[Mapping[str, object]] = []

    for candidate in accepted_candidates:
        try:
            manifest = _materialize_one_candidate(
                config,
                quality_report,
                candidate,
                tokenizer_cls=tokenizer_runtime,
                model_cls=model_runtime,
            )
        except ValueError as exc:
            skipped.append({"candidate_id": candidate["candidate_id"], "reason": str(exc)})
            continue
        manifests.append(manifest)

    report = QwenCandidateMaterializationReport(
        run_id=config.run_id,
        model_id=config.model_id,
        source_quality_run_id=str(quality_report["run_id"]),
        materialized_count=len(manifests),
        skipped_count=len(skipped),
        wall_clock_seconds=round(time.monotonic() - start, 6),
        candidates=tuple(manifests),
        skipped_candidates=tuple(skipped),
    )
    report_path = config.output_dir / "qwen-candidate-materialization-report.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize accepted Qwen quality-search candidates")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--quality-report-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_QWEN_MODEL_ID)
    parser.add_argument("--allow-downloads", action="store_true")
    parser.add_argument("--artifact-root", default="s3://mlflow/artifacts/slm-optimizer")
    parser.add_argument("--experiment-name", default="qwen-materialization")
    parser.add_argument("--mlflow-tracking-uri")
    parser.add_argument("--mlflow-experiment-name", default="qwen-materialization")
    parser.add_argument("--allow-width-dense-fallback", action="store_true")
    args = parser.parse_args(argv)
    report = materialize_qwen_candidates(
        QwenCandidateMaterializationConfig(
            run_id=args.run_id,
            quality_report_path=args.quality_report_path,
            output_dir=args.output_dir,
            model_id=args.model_id,
            local_files_only=not args.allow_downloads,
            artifact_root=args.artifact_root,
            experiment_name=args.experiment_name,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
            mlflow_experiment_name=args.mlflow_experiment_name,
            allow_width_dense_fallback=args.allow_width_dense_fallback,
        )
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0


def _materialize_one_candidate(
    config: QwenCandidateMaterializationConfig,
    quality_report: Mapping[str, object],
    candidate: Mapping[str, object],
    *,
    tokenizer_cls: Any,
    model_cls: Any,
) -> QwenCandidateArtifactManifest:
    candidate_id = str(candidate["candidate_id"])
    width_keep_ratio = float(candidate["width_keep_ratio"])
    depth_layers = tuple(int(index) for index in candidate.get("depth_layers", ()))
    width_targets = _candidate_width_targets(candidate, width_keep_ratio)
    if width_keep_ratio < 1.0 and not config.allow_width_dense_fallback:
        raise ValueError(
            "width-pruned candidates require --allow-width-dense-fallback until structural width compaction is implemented"
        )

    candidate_dir = config.output_dir / candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = tokenizer_cls.from_pretrained(
        config.model_id,
        local_files_only=config.local_files_only,
        trust_remote_code=True,
    )
    model = model_cls.from_pretrained(
        config.model_id,
        local_files_only=config.local_files_only,
        trust_remote_code=True,
    )
    original_layer_count, final_layer_count = _apply_depth_materialization(model, depth_layers)
    if width_keep_ratio < 1.0:
        _apply_dense_width_fallback(model, width_keep_ratio, width_targets)
    model.save_pretrained(candidate_dir)
    tokenizer.save_pretrained(candidate_dir)

    artifact_uri = ArtifactConvention(
        config.artifact_root,
        config.experiment_name,
        config.run_id,
        stage="qwen-candidates",
    ).uri_for(candidate_id)
    pruning = {
        "depth_layers": list(depth_layers),
        "removed_layer_count": original_layer_count - final_layer_count,
        "original_layer_count": original_layer_count,
        "final_layer_count": final_layer_count,
        "width_keep_ratio": width_keep_ratio,
        "width_targets": list(width_targets),
        "width_materialization": "dense_mask_fallback" if width_keep_ratio < 1.0 else "none",
        "structural_pruning": bool(depth_layers),
    }
    quality = {
        "base_heldout_loss": float(quality_report["base_heldout_loss"]),
        "heldout_loss": float(candidate["heldout_loss"]),
        "perplexity": float(candidate["perplexity"]),
        "loss_regression": float(candidate["loss_regression"]),
        "max_loss_regression": float(quality_report["max_loss_regression"]),
    }
    existing_files = {path.name for path in candidate_dir.iterdir() if path.is_file()}
    files = tuple(sorted(existing_files | {"manifest.json", "pruning_metadata.json", "README.md"}))
    model_file_present = any(name.endswith((".safetensors", ".bin")) for name in existing_files)
    tokenizer_file_present = any(name.startswith("tokenizer") for name in existing_files)
    required_files = (
        "config.json",
        "model.safetensors or pytorch_model.bin shards",
        "tokenizer files",
        "manifest.json",
        "pruning_metadata.json",
        "README.md",
    )
    validation = {
        "accepted": True,
        "required_files": list(required_files),
        "required_files_present": bool((candidate_dir / "config.json").exists() and model_file_present and tokenizer_file_present),
        "latency_claim_ready": bool(depth_layers and width_keep_ratio == 1.0),
        "serving_notes": "Depth-skipped Hugging Face causal LM artifact; vLLM serving validation is Epic 6 work.",
    }
    manifest = QwenCandidateArtifactManifest(
        candidate_id=candidate_id,
        artifact_uri=artifact_uri,
        candidate_dir=candidate_dir,
        base_model_id=config.model_id,
        source_quality_run_id=str(quality_report["run_id"]),
        source_quality_report=str(config.quality_report_path),
        deployable_format="huggingface-causal-lm",
        serving_compatibility=("transformers", "vllm"),
        pruning=pruning,
        quality=quality,
        validation=validation,
        files=files,
    )
    _write_candidate_metadata(candidate_dir, manifest)
    mlflow_payload = _log_materialized_candidate(config, candidate_dir, manifest)
    if mlflow_payload:
        manifest = QwenCandidateArtifactManifest(
            candidate_id=manifest.candidate_id,
            artifact_uri=manifest.artifact_uri,
            candidate_dir=manifest.candidate_dir,
            base_model_id=manifest.base_model_id,
            source_quality_run_id=manifest.source_quality_run_id,
            source_quality_report=manifest.source_quality_report,
            deployable_format=manifest.deployable_format,
            serving_compatibility=manifest.serving_compatibility,
            pruning=manifest.pruning,
            quality=manifest.quality,
            validation=manifest.validation,
            files=manifest.files,
            mlflow=mlflow_payload,
        )
        _write_candidate_metadata(candidate_dir, manifest)
    return manifest


def _candidate_width_targets(candidate: Mapping[str, object], width_keep_ratio: float) -> tuple[str, ...]:
    raw_targets = candidate.get("width_targets")
    if raw_targets is None:
        if width_keep_ratio < 1.0:
            raise ValueError("width-pruned candidates require width_targets metadata from quality search")
        return ("self_attn", "mlp")
    width_targets = tuple(str(target) for target in raw_targets)
    if not width_targets:
        raise ValueError("width_targets cannot be empty")
    return width_targets


def _write_candidate_metadata(candidate_dir: Path, manifest: QwenCandidateArtifactManifest) -> None:
    payload = manifest.to_dict()
    (candidate_dir / "manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    (candidate_dir / "pruning_metadata.json").write_text(
        json.dumps(
            {
                "schema_version": payload["schema_version"],
                "candidate_id": manifest.candidate_id,
                "base_model_id": manifest.base_model_id,
                "artifact_uri": manifest.artifact_uri,
                "pruning": payload["pruning"],
                "quality": payload["quality"],
                "validation": payload["validation"],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (candidate_dir / "README.md").write_text(_model_card(manifest), encoding="utf-8")


def _model_card(manifest: QwenCandidateArtifactManifest) -> str:
    pruning = dict(manifest.pruning)
    quality = dict(manifest.quality)
    validation = dict(manifest.validation)
    return "\n".join(
        (
            f"# {manifest.candidate_id}",
            "",
            f"Base model: `{manifest.base_model_id}`",
            f"Artifact URI: `{manifest.artifact_uri}`",
            f"Source quality run: `{manifest.source_quality_run_id}`",
            "",
            "## Pruning",
            "",
            f"- Removed layers: `{pruning['depth_layers']}`",
            f"- Final layer count: `{pruning['final_layer_count']}`",
            f"- Width keep ratio: `{pruning['width_keep_ratio']}`",
            f"- Width materialization: `{pruning['width_materialization']}`",
            "",
            "## Quality",
            "",
            f"- Heldout loss: `{quality['heldout_loss']}`",
            f"- Perplexity: `{quality['perplexity']}`",
            f"- Loss regression: `{quality['loss_regression']}`",
            "",
            "## Serving",
            "",
            f"- Deployable format: `{manifest.deployable_format}`",
            f"- Latency claim ready: `{validation['latency_claim_ready']}`",
            f"- Notes: {validation['serving_notes']}",
            "",
        )
    )


def _apply_depth_materialization(model: Any, depth_layers: Sequence[int]) -> tuple[int, int]:
    layers = _qwen_layers(model)
    original_count = len(layers)
    removed = set(depth_layers)
    if any(index >= original_count for index in removed):
        raise ValueError(f"depth layer index out of range for {original_count} layers")
    kept_layers = [layer for index, layer in enumerate(layers) if index not in removed]
    _set_qwen_layers(model, kept_layers)
    if hasattr(model, "config"):
        setattr(model.config, "num_hidden_layers", len(kept_layers))
        layer_types = getattr(model.config, "layer_types", None)
        if layer_types is not None:
            setattr(model.config, "layer_types", [layer_type for index, layer_type in enumerate(layer_types) if index not in removed])
    return original_count, len(kept_layers)


def _apply_dense_width_fallback(model: Any, keep_ratio: float, targets: Sequence[str]) -> None:
    for name, module in model.named_modules():
        if not _is_width_target(name, targets):
            continue
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        out_features = int(getattr(module, "out_features", 0) or len(weight))
        keep_count = max(1, min(out_features, int(round(out_features * keep_ratio))))
        _zero_rows(weight, keep_count)
        bias = getattr(module, "bias", None)
        if bias is not None:
            _zero_rows(bias, keep_count)


def _zero_rows(value: Any, keep_count: int) -> None:
    try:
        import torch

        with torch.no_grad():
            value[keep_count:].zero_()
            return
    except Exception:
        value[keep_count:] = 0


def _qwen_layers(model: Any) -> Sequence[Any]:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("model does not expose model.layers for Qwen materialization")
    return layers


def _set_qwen_layers(model: Any, kept_layers: Sequence[Any]) -> None:
    layers = _qwen_layers(model)
    try:
        import torch

        if isinstance(layers, torch.nn.ModuleList):
            model.model.layers = torch.nn.ModuleList(kept_layers)
            return
    except Exception:
        pass
    model.model.layers = list(kept_layers)


def _is_width_target(module_name: str, targets: Sequence[str]) -> bool:
    if not any(target in module_name for target in targets):
        return False
    return any(suffix in module_name for suffix in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))


def _log_materialized_candidate(
    config: QwenCandidateMaterializationConfig,
    candidate_dir: Path,
    manifest: QwenCandidateArtifactManifest,
) -> Mapping[str, object]:
    if not config.mlflow_tracking_uri:
        return {
            "tracking_enabled": False,
            "planned_experiment": config.mlflow_experiment_name,
            "artifact_uri": manifest.artifact_uri,
        }
    if config.mlflow_logging_mode == MLFLOW_LOGGING_CALLER_OWNED:
        return {
            "tracking_enabled": False,
            "caller_owned": True,
            "planned_experiment": config.mlflow_experiment_name,
            "artifact_uri": manifest.artifact_uri,
        }
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install tracking optional dependencies to log Qwen candidate artifacts") from exc
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{config.run_id}-{manifest.candidate_id}") as run:
        mlflow.log_params(manifest.mlflow_params())
        mlflow.log_metrics(manifest.mlflow_metrics())
        mlflow.set_tags(
            {
                "slm.schema.version": "qwen-candidate-artifact-v1",
                "slm.base_model": manifest.base_model_id,
                "slm.candidate_id": manifest.candidate_id,
                "slm.stage": "qwen_materialization",
                "slm.artifact.candidate": manifest.artifact_uri,
            }
        )
        mlflow.log_artifacts(str(candidate_dir), artifact_path=f"qwen-candidates/{manifest.candidate_id}")
        return {
            "tracking_enabled": True,
            "tracking_uri": config.mlflow_tracking_uri,
            "experiment_name": config.mlflow_experiment_name,
            "run_id": run.info.run_id,
            "artifact_uri": manifest.artifact_uri,
        }


def _resolve_hf_runtime(tokenizer_cls: Any | None, model_cls: Any | None) -> tuple[Any, Any]:
    if tokenizer_cls is not None and model_cls is not None:
        return tokenizer_cls, model_cls
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError("install transformers to materialize Qwen candidates") from exc
    return tokenizer_cls or AutoTokenizer, model_cls or AutoModelForCausalLM


if __name__ == "__main__":
    raise SystemExit(main())
