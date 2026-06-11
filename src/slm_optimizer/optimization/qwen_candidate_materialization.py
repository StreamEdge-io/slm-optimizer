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
from .qwen_width_pruning import QwenWidthPruningGroup, QwenWidthPruningGroupMap, load_qwen_width_group_map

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
            "width_group_ids": ",".join(str(group_id) for group_id in pruning.get("width_group_ids", ())),
            "width_group_count": str(pruning.get("width_group_count", "")),
            "width_selected_group_count": str(pruning.get("width_selected_group_count", "")),
            "width_selected_group_ids": ",".join(str(group_id) for group_id in pruning.get("width_selected_group_ids", ())),
            "width_budget_realized_group_count": str(pruning.get("width_budget_realized_group_count", "")),
            "width_budget_realized_affected_channels": str(
                pruning.get("width_budget_realized_affected_channels", "")
            ),
            "search_width_mask_group_count": str(pruning.get("search_width_mask_group_count", "")),
            "search_width_mask_realized_group_count": str(
                pruning.get("search_width_mask_realized_group_count", "")
            ),
            "search_width_mask_realized_affected_channels": str(
                pruning.get("search_width_mask_realized_affected_channels", "")
            ),
            "width_target_family": str(pruning.get("width_target_family", "")),
            "width_layer_index": str(pruning.get("width_layer_index", "")),
            "width_materialization": str(pruning.get("width_materialization", "")),
            "width_pruning_group_map_hash": str(pruning.get("width_pruning_group_map_hash", "")),
            "structural_pruning": str(pruning.get("structural_pruning", False)).lower(),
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
            "pruning.width_surgery_group_count": float(dict(pruning.get("width_surgery", {})).get("group_count", 0.0)),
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
    width_group_ids = _candidate_width_group_ids(candidate)
    if width_keep_ratio < 1.0 and not width_group_ids and not config.allow_width_dense_fallback:
        raise ValueError(
            "width-pruned candidates without width_group_ids require --allow-width-dense-fallback for dense materialization"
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
    width_materialization = "none"
    width_surgery: Mapping[str, object] = {}
    width_group_map_hash = ""
    if width_keep_ratio < 1.0:
        if width_group_ids:
            group_map = _load_width_group_map_for_quality_report(config, quality_report)
            width_group_map_hash = group_map.artifact_hash
            selected_groups = _selected_width_groups(group_map, width_group_ids)
            surviving_layers = _surviving_layer_indices_after_depth(model, depth_layers)
            if _structural_width_groups_are_config_compatible(
                model,
                selected_groups,
                group_map.groups,
                width_group_ids,
                surviving_layer_indices=surviving_layers,
            ):
                width_surgery = _apply_structural_width_surgery(
                    model,
                    group_map,
                    width_group_ids,
                    surviving_layer_indices=surviving_layers,
                )
                width_materialization = "structural_tensor_surgery"
            elif config.allow_width_dense_fallback:
                _apply_dense_width_fallback(model, width_keep_ratio, width_targets)
                width_materialization = "dense_mask_fallback"
            else:
                raise ValueError(
                    "structural width materialization requires globally uniform MLP intermediate-size choices, "
                    "complete KV-share units for attention, and valid remaining attention metadata; enable "
                    "--allow-width-dense-fallback for smoke runs or restrict search to materializable width choices"
                )
        else:
            _apply_dense_width_fallback(model, width_keep_ratio, width_targets)
            width_materialization = "dense_mask_fallback"
    original_layer_count, final_layer_count = _apply_depth_materialization(model, depth_layers)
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
        "width_group_ids": list(width_group_ids),
        "width_pruning_group_map_hash": width_group_map_hash,
        "width_materialization": width_materialization,
        "structural_pruning": bool(depth_layers or width_surgery),
        "width_surgery": dict(width_surgery),
    }
    pruning.update(_candidate_width_pruning_metadata(candidate))
    pruning = _normalize_structured_width_pruning_metadata(pruning)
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
        "latency_claim_ready": bool(depth_layers or width_surgery),
        "serving_notes": _serving_notes(width_materialization),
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


def _candidate_width_group_ids(candidate: Mapping[str, object]) -> tuple[str, ...]:
    raw_group_ids = candidate.get("width_group_ids", ())
    if isinstance(raw_group_ids, str):
        return (raw_group_ids,) if raw_group_ids else ()
    return tuple(str(group_id) for group_id in raw_group_ids if str(group_id))


def _candidate_width_pruning_metadata(candidate: Mapping[str, object]) -> dict[str, object]:
    metadata: dict[str, object] = {}
    width_mask_metadata = candidate.get("width_mask_metadata")
    if isinstance(width_mask_metadata, Mapping):
        metadata.update(_width_mask_pruning_metadata(width_mask_metadata))
    for key in (
        "width_target_family",
        "width_layer_index",
        "width_group_count",
        "width_prune_ratio_requested",
        "width_budget_total_affected_channels",
        "width_budget_target_affected_channels",
        "width_budget_target_group_count",
        "width_budget_realized_group_count",
        "width_budget_realized_affected_channels",
        "width_budget_group_count_cap",
        "width_budget_cap_applied",
        "width_budget_average_group_channels",
        "width_global_mlp_pruning",
        "width_global_mlp",
    ):
        if key in candidate:
            metadata[key] = candidate[key]
    return metadata


def _normalize_structured_width_pruning_metadata(pruning: Mapping[str, object]) -> dict[str, object]:
    normalized = dict(pruning)
    if normalized.get("width_materialization") != "structural_tensor_surgery":
        return normalized
    width_surgery = normalized.get("width_surgery")
    if not isinstance(width_surgery, Mapping):
        return normalized
    groups = tuple(group for group in width_surgery.get("groups", ()) if isinstance(group, Mapping))
    width_group_ids = tuple(str(group_id) for group_id in normalized.get("width_group_ids", ()) if str(group_id))
    selected_group_ids = tuple(str(group.get("group_id")) for group in groups if group.get("group_id"))
    selected_group_count = _metadata_int(width_surgery.get("group_count")) or len(selected_group_ids) or len(width_group_ids)
    if selected_group_count <= 0:
        return normalized

    for key, search_key in (
        ("width_group_count", "search_width_mask_group_count"),
        ("width_budget_target_group_count", "search_width_mask_target_group_count"),
        ("width_budget_realized_group_count", "search_width_mask_realized_group_count"),
        ("width_budget_total_affected_channels", "search_width_mask_total_affected_channels"),
        ("width_budget_realized_affected_channels", "search_width_mask_realized_affected_channels"),
        ("width_target_family", "search_width_mask_target_family"),
        ("width_layer_index", "search_width_mask_layer_index"),
    ):
        if key in normalized and search_key not in normalized:
            normalized[search_key] = normalized[key]

    selected_affected_channels = sum(_metadata_int(group.get("affected_channel_count")) for group in groups)
    canonical_group_ids = list(selected_group_ids or width_group_ids)
    targets = tuple(sorted({str(group.get("target")) for group in groups if group.get("target") is not None}))
    layers = tuple(
        sorted(
            {
                int(group["layer_index"])
                for group in groups
                if group.get("layer_index") is not None
            }
        )
    )

    normalized["width_group_count"] = selected_group_count
    normalized["width_selected_group_count"] = selected_group_count
    normalized["width_selected_group_ids"] = canonical_group_ids
    normalized["width_budget_realized_group_count"] = selected_group_count
    if selected_affected_channels:
        normalized["width_budget_realized_affected_channels"] = selected_affected_channels
    if targets:
        normalized["width_target_family"] = targets[0] if len(targets) == 1 else ",".join(targets)
        normalized["width_target_families"] = list(targets)
    if layers:
        normalized["width_layer_index"] = layers[0] if len(layers) == 1 else ",".join(str(layer) for layer in layers)
        normalized["width_layer_indices"] = list(layers)
    return normalized


def _width_mask_pruning_metadata(width_mask_metadata: Mapping[str, object]) -> dict[str, object]:
    groups = width_mask_metadata.get("groups", ())
    if not isinstance(groups, Sequence) or isinstance(groups, (str, bytes)):
        groups = ()
    group_payloads = tuple(group for group in groups if isinstance(group, Mapping))
    targets = tuple(sorted({str(group.get("target")) for group in group_payloads if group.get("target") is not None}))
    layers = tuple(
        sorted(
            {
                int(group["layer_index"])
                for group in group_payloads
                if group.get("layer_index") is not None
            }
        )
    )
    total_channels = sum(_metadata_int(group.get("out_features")) for group in group_payloads)
    kept_channels = sum(_metadata_int(group.get("keep_count")) for group in group_payloads)
    pruned_channels = max(0, total_channels - kept_channels)
    metadata: dict[str, object] = {
        "width_mask_schema_version": str(width_mask_metadata.get("schema_version", "")),
        "width_selection_strategy": str(width_mask_metadata.get("selection_strategy", "")),
        "width_mask_seed": width_mask_metadata.get("seed", ""),
        "width_attention_head_dim": width_mask_metadata.get("attention_head_dim", ""),
        "width_group_count": len(group_payloads),
        "width_budget_total_affected_channels": total_channels,
        "width_budget_realized_group_count": len(group_payloads),
        "width_budget_realized_affected_channels": pruned_channels,
    }
    if targets:
        metadata["width_target_family"] = targets[0] if len(targets) == 1 else ",".join(targets)
        metadata["width_target_families"] = list(targets)
    if layers:
        metadata["width_layer_index"] = layers[0] if len(layers) == 1 else ",".join(str(layer) for layer in layers)
        metadata["width_layer_indices"] = list(layers)
    return metadata


def _metadata_int(value: object) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _load_width_group_map_for_quality_report(
    config: QwenCandidateMaterializationConfig,
    quality_report: Mapping[str, object],
) -> QwenWidthPruningGroupMap:
    payload = quality_report.get("width_pruning_group_map")
    candidates: list[Path] = []
    if isinstance(payload, Mapping):
        artifact_path = str(payload.get("artifact_path", "")).strip()
        if artifact_path:
            path = Path(artifact_path)
            candidates.append(path if path.is_absolute() else config.quality_report_path.parent / path)
    candidates.append(config.quality_report_path.parent / "qwen-width-pruning-group-map.json")
    for path in candidates:
        if path.exists():
            return load_qwen_width_group_map(str(path))
    raise ValueError("structural width materialization requires qwen-width-pruning-group-map.json")


def _selected_width_groups(
    group_map: QwenWidthPruningGroupMap,
    selected_group_ids: Sequence[str],
) -> tuple[QwenWidthPruningGroup, ...]:
    selected = set(str(group_id) for group_id in selected_group_ids)
    return tuple(group for group in group_map.groups if group.group_id in selected)


def _structural_width_groups_are_config_compatible(
    model: Any,
    selected_groups: Sequence[QwenWidthPruningGroup],
    all_groups: Sequence[QwenWidthPruningGroup],
    selected_group_ids: Sequence[str],
    surviving_layer_indices: Sequence[int] | None = None,
) -> bool:
    attention_groups = tuple(group for group in selected_groups if group.kind == "attention_head")
    mlp_groups = tuple(group for group in selected_groups if group.kind == "mlp_intermediate_channel")
    if mlp_groups and not _selected_mlp_groups_are_global_uniform(
        model,
        mlp_groups,
        surviving_layer_indices=surviving_layer_indices,
    ):
        return False
    if not attention_groups:
        return True
    layer_count = _qwen_layer_count(model)
    if layer_count <= 0:
        return False
    removed_heads_by_layer: dict[int, int] = {}
    for group in attention_groups:
        removed_heads_by_layer[group.layer_index] = removed_heads_by_layer.get(group.layer_index, 0) + 1
    if not _selected_attention_groups_are_complete_kv_share_units(all_groups, selected_group_ids):
        return False
    return _remaining_attention_metadata_is_compatible(
        model,
        all_groups,
        selected_group_ids,
        layer_count,
        removed_heads_by_layer,
    )


def _selected_mlp_groups_are_global_uniform(
    model: Any,
    selected_groups: Sequence[QwenWidthPruningGroup],
    surviving_layer_indices: Sequence[int] | None = None,
) -> bool:
    surviving_layers = (
        tuple(int(layer) for layer in surviving_layer_indices)
        if surviving_layer_indices is not None
        else tuple(range(_qwen_layer_count(model)))
    )
    if not surviving_layers:
        return False
    surviving_layer_set = set(surviving_layers)
    removed_channels_by_layer = {layer: 0 for layer in surviving_layers}
    for group in selected_groups:
        if group.layer_index not in surviving_layer_set:
            continue
        if group.layer_index not in removed_channels_by_layer:
            return False
        removed_channels_by_layer[group.layer_index] += max(1, len(tuple(group.channel_indices)))
    counts = set(removed_channels_by_layer.values())
    return len(counts) == 1 and next(iter(counts)) > 0


def _surviving_layer_indices_after_depth(model: Any, depth_layers: Sequence[int]) -> tuple[int, ...]:
    layer_count = _qwen_layer_count(model)
    if layer_count <= 0:
        return ()
    removed = {int(index) for index in depth_layers}
    return tuple(index for index in range(layer_count) if index not in removed)


def _qwen_layer_count(model: Any) -> int:
    config = getattr(model, "config", None)
    configured = getattr(config, "num_hidden_layers", None)
    if configured is not None:
        return int(configured)
    try:
        return len(_qwen_layers(model))
    except Exception:
        return 0


def _apply_structural_width_surgery(
    model: Any,
    group_map: QwenWidthPruningGroupMap,
    width_group_ids: Sequence[str],
    surviving_layer_indices: Sequence[int] | None = None,
) -> dict[str, object]:
    groups_by_id = {group.group_id: group for group in group_map.groups}
    missing = tuple(group_id for group_id in width_group_ids if group_id not in groups_by_id)
    if missing:
        raise ValueError(f"unknown structural width_group_ids: {', '.join(missing)}")
    modules = dict(model.named_modules())
    selected_groups = tuple(groups_by_id[group_id] for group_id in width_group_ids)
    prunable_kv_keys = _fully_selected_attention_kv_keys(group_map.groups, width_group_ids)
    module_operations: dict[str, dict[str, object]] = {}
    for group in selected_groups:
        for module_name, axis, indices in _group_module_operations(group, prunable_kv_keys=prunable_kv_keys):
            operation = module_operations.setdefault(
                module_name,
                {"axis": axis, "indices": set(), "group_ids": []},
            )
            if operation["axis"] != axis:
                raise ValueError(f"conflicting structural width axes for module {module_name}")
            operation["indices"].update(int(index) for index in indices)
            operation["group_ids"].append(group.group_id)
    module_changes: dict[str, dict[str, object]] = {}
    for module_name, operation in module_operations.items():
        module = _required_module(modules, module_name, ",".join(str(group_id) for group_id in operation["group_ids"]))
        removed_indices = tuple(sorted(operation["indices"]))
        if operation["axis"] == "out_features":
            module_changes[module_name] = _prune_linear_out_features(module, module_name, removed_indices)
        elif operation["axis"] == "in_features":
            module_changes[module_name] = _prune_linear_in_features(module, module_name, removed_indices)
        else:
            raise ValueError(f"unsupported structural width axis {operation['axis']!r} for {module_name}")
    _update_attention_head_metadata(modules, selected_groups, prunable_kv_keys)
    _update_config_for_structural_width_surgery(
        model,
        modules,
        module_changes,
        surviving_layer_indices=surviving_layer_indices,
    )
    changes = [
        _group_surgery_record(group, _module_changes_for_group(group, module_changes, prunable_kv_keys))
        for group in selected_groups
    ]
    return {
        "schema_version": "qwen-width-structural-surgery-v1",
        "group_count": len(changes),
        "groups": changes,
    }


def load_materialized_qwen_candidate_model(
    candidate_dir: str | Path,
    *,
    model_cls: Any,
    local_files_only: bool = True,
    model_kwargs: Mapping[str, object] | None = None,
) -> Any:
    """Load a materialized candidate, replaying per-layer structural surgery when needed."""

    candidate_path = Path(candidate_dir)
    metadata = _read_candidate_pruning_metadata(candidate_path)
    pruning = dict(metadata.get("pruning", {}))
    if pruning.get("width_materialization") != "structural_tensor_surgery":
        return model_cls.from_pretrained(str(candidate_path), local_files_only=local_files_only, **dict(model_kwargs or {}))
    base_model_id = str(metadata.get("base_model_id") or DEFAULT_QWEN_MODEL_ID)
    model = model_cls.from_pretrained(base_model_id, local_files_only=local_files_only, trust_remote_code=True, **dict(model_kwargs or {}))
    prepare_qwen_candidate_model_for_structural_reload(model, candidate_path)
    _load_materialized_candidate_state_dict(model, candidate_path)
    return model


def prepare_qwen_candidate_model_for_structural_reload(model: Any, candidate_dir: str | Path) -> None:
    """Replay recorded structural pruning so a candidate state dict can load strictly."""

    metadata = _read_candidate_pruning_metadata(Path(candidate_dir))
    pruning = dict(metadata.get("pruning", {}))
    depth_layers = tuple(int(index) for index in pruning.get("depth_layers", ()) or ())
    width_surgery = pruning.get("width_surgery")
    if isinstance(width_surgery, Mapping) and pruning.get("width_materialization") == "structural_tensor_surgery":
        _apply_manifest_structural_width_surgery(
            model,
            width_surgery,
            surviving_layer_indices=_surviving_layer_indices_after_depth(model, depth_layers),
        )
    if depth_layers:
        _apply_depth_materialization(model, depth_layers)


def _read_candidate_pruning_metadata(candidate_dir: Path) -> dict[str, object]:
    for name in ("pruning_metadata.json", "manifest.json"):
        path = candidate_dir / name
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if name == "manifest.json":
                return {
                    "base_model_id": payload.get("base_model_id"),
                    "pruning": payload.get("pruning", {}),
                }
            return payload
    return {}


def _apply_manifest_structural_width_surgery(
    model: Any,
    width_surgery: Mapping[str, object],
    surviving_layer_indices: Sequence[int] | None = None,
) -> None:
    groups = tuple(group for group in width_surgery.get("groups", ()) if isinstance(group, Mapping))
    modules = dict(model.named_modules())
    module_operations: dict[str, dict[str, object]] = {}
    for group in groups:
        for change in group.get("modules", ()) or ():
            if not isinstance(change, Mapping):
                continue
            module_name = str(change.get("module", ""))
            axis = str(change.get("axis", ""))
            if not module_name or axis not in {"in_features", "out_features"}:
                continue
            operation = module_operations.setdefault(module_name, {"axis": axis, "indices": set()})
            if operation["axis"] != axis:
                raise ValueError(f"conflicting structural width axes for module {module_name}")
            operation["indices"].update(int(index) for index in change.get("removed_indices", ()) or ())
    module_changes: dict[str, dict[str, object]] = {}
    for module_name, operation in module_operations.items():
        module = _required_module(modules, module_name, "candidate-manifest")
        removed_indices = tuple(sorted(operation["indices"]))
        if operation["axis"] == "out_features":
            module_changes[module_name] = _prune_linear_out_features(module, module_name, removed_indices)
        elif operation["axis"] == "in_features":
            module_changes[module_name] = _prune_linear_in_features(module, module_name, removed_indices)
    _update_attention_head_metadata_from_surgery_manifest(modules, groups)
    _update_config_for_structural_width_surgery(
        model,
        modules,
        module_changes,
        surviving_layer_indices=surviving_layer_indices,
    )


def _update_attention_head_metadata_from_surgery_manifest(modules: Mapping[str, Any], groups: Sequence[Mapping[str, object]]) -> None:
    removed_heads_by_module: dict[str, int] = {}
    removed_kv_keys_by_module: dict[str, set[tuple[tuple[str, tuple[int, ...]], ...]]] = {}
    for group in groups:
        if group.get("kind") != "attention_head":
            continue
        module_changes = tuple(change for change in group.get("modules", ()) or () if isinstance(change, Mapping))
        module_names = tuple(str(change.get("module", "")) for change in module_changes if str(change.get("module", "")))
        parent_name = next((name.rsplit(".", 1)[0] for name in module_names if ".self_attn." in name), "")
        if not parent_name:
            continue
        removed_heads_by_module[parent_name] = removed_heads_by_module.get(parent_name, 0) + 1
        kv_key = tuple(
            sorted(
                (
                    str(change.get("module", "")),
                    tuple(int(index) for index in change.get("removed_indices", ()) or ()),
                )
                for change in module_changes
                if str(change.get("module", "")).endswith(("k_proj", "v_proj"))
            )
        )
        if kv_key:
            removed_kv_keys_by_module.setdefault(parent_name, set()).add(kv_key)
    for module_name, removed_heads in removed_heads_by_module.items():
        attention_module = modules.get(module_name)
        if attention_module is None:
            continue
        for attr in ("num_heads", "num_attention_heads"):
            if hasattr(attention_module, attr):
                setattr(attention_module, attr, max(1, int(getattr(attention_module, attr)) - removed_heads))
        removed_kv_heads = len(removed_kv_keys_by_module.get(module_name, set()))
        if removed_kv_heads and hasattr(attention_module, "num_key_value_heads"):
            setattr(
                attention_module,
                "num_key_value_heads",
                max(1, int(getattr(attention_module, "num_key_value_heads")) - removed_kv_heads),
            )


def _load_materialized_candidate_state_dict(model: Any, candidate_dir: Path) -> None:
    state_dict = _read_materialized_candidate_state_dict(candidate_dir)
    load_result = model.load_state_dict(state_dict, strict=False)
    missing = tuple(str(name) for name in getattr(load_result, "missing_keys", ()) or ())
    unexpected = tuple(str(name) for name in getattr(load_result, "unexpected_keys", ()) or ())
    allowed_missing = {"lm_head.weight"} if _model_uses_tied_lm_head(model) and hasattr(model, "tie_weights") else set()
    disallowed_missing = tuple(name for name in missing if name not in allowed_missing)
    if allowed_missing and missing and not disallowed_missing:
        model.tie_weights()
    if disallowed_missing or unexpected:
        raise RuntimeError(
            "materialized_candidate_state_dict_mismatch"
            f" missing_keys={list(disallowed_missing)} unexpected_keys={list(unexpected)}"
        )


def _model_uses_tied_lm_head(model: Any) -> bool:
    config = getattr(model, "config", None)
    tied = getattr(config, "tie_word_embeddings", None)
    if tied is not None:
        return bool(tied)
    try:
        input_embeddings = model.get_input_embeddings()
        output_embeddings = model.get_output_embeddings()
        return getattr(input_embeddings, "weight", None) is getattr(output_embeddings, "weight", None)
    except Exception:
        return False


def _read_materialized_candidate_state_dict(candidate_dir: Path) -> Mapping[str, object]:
    safetensors_file = candidate_dir / "model.safetensors"
    if safetensors_file.exists():
        from safetensors.torch import load_file

        return load_file(str(safetensors_file), device="cpu")
    index_file = candidate_dir / "model.safetensors.index.json"
    if index_file.exists():
        from safetensors.torch import load_file

        index = json.loads(index_file.read_text(encoding="utf-8"))
        shards = sorted(set(str(path) for path in dict(index.get("weight_map", {})).values()))
        state_dict: dict[str, object] = {}
        for shard in shards:
            state_dict.update(load_file(str(candidate_dir / shard), device="cpu"))
        return state_dict
    bin_file = candidate_dir / "pytorch_model.bin"
    if bin_file.exists():
        import torch

        return torch.load(bin_file, map_location="cpu")
    raise FileNotFoundError(f"no materialized candidate weights found in {candidate_dir}")


def _group_module_operations(
    group: QwenWidthPruningGroup,
    *,
    prunable_kv_keys: set[tuple[tuple[str, tuple[int, ...]], ...]] | None = None,
) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
    if group.kind == "mlp_intermediate_channel":
        return tuple(_mlp_width_group_operations(group))
    if group.kind == "attention_head":
        return tuple(_attention_width_group_operations(group, prunable_kv_keys=prunable_kv_keys))
    raise ValueError(f"unsupported structural width group kind {group.kind!r} for {group.group_id}")


def _mlp_width_group_operations(group: QwenWidthPruningGroup) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
    module_indices = _module_channel_indices(group)
    operations: list[tuple[str, str, tuple[int, ...]]] = []
    for module_name, indices in module_indices.items():
        if module_name.endswith(("gate_proj", "up_proj")):
            operations.append((module_name, "out_features", tuple(indices)))
        elif module_name.endswith("down_proj"):
            operations.append((module_name, "in_features", tuple(indices)))
        else:
            raise ValueError(f"unsupported MLP projection {module_name!r} for {group.group_id}")
    return tuple(operations)


def _attention_width_group_operations(
    group: QwenWidthPruningGroup,
    *,
    prunable_kv_keys: set[tuple[tuple[str, tuple[int, ...]], ...]] | None = None,
) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
    module_indices = _module_channel_indices(group)
    kv_key = _attention_kv_share_key(group)
    operations: list[tuple[str, str, tuple[int, ...]]] = []
    for module_name, indices in module_indices.items():
        if module_name.endswith("q_proj"):
            operations.append((module_name, "out_features", tuple(indices)))
        elif module_name.endswith(("k_proj", "v_proj")):
            if prunable_kv_keys is None or (kv_key is not None and kv_key in prunable_kv_keys):
                operations.append((module_name, "out_features", tuple(indices)))
        elif module_name.endswith("o_proj"):
            operations.append((module_name, "in_features", tuple(indices)))
        else:
            raise ValueError(f"unsupported attention projection {module_name!r} for {group.group_id}")
    return tuple(operations)


def _attention_kv_share_key(group: QwenWidthPruningGroup) -> tuple[tuple[str, tuple[int, ...]], ...] | None:
    if group.kind != "attention_head":
        return None
    module_indices = _module_channel_indices(group)
    kv_items = tuple(
        sorted(
            (module_name, tuple(indices))
            for module_name, indices in module_indices.items()
            if module_name.endswith(("k_proj", "v_proj"))
        )
    )
    return kv_items or None


def _fully_selected_attention_kv_keys(
    groups: Sequence[QwenWidthPruningGroup],
    selected_group_ids: Sequence[str],
) -> set[tuple[tuple[str, tuple[int, ...]], ...]]:
    selected = set(str(group_id) for group_id in selected_group_ids)
    grouped: dict[tuple[tuple[str, tuple[int, ...]], ...], set[str]] = {}
    for group in groups:
        key = _attention_kv_share_key(group)
        if key is None:
            continue
        grouped.setdefault(key, set()).add(group.group_id)
    return {key for key, group_ids in grouped.items() if group_ids <= selected}


def _selected_attention_groups_are_complete_kv_share_units(
    groups: Sequence[QwenWidthPruningGroup],
    selected_group_ids: Sequence[str],
) -> bool:
    selected = set(str(group_id) for group_id in selected_group_ids)
    grouped: dict[tuple[int, tuple[tuple[str, tuple[int, ...]], ...]], set[str]] = {}
    for group in groups:
        if group.kind != "attention_head":
            continue
        kv_key = _attention_kv_share_key(group)
        if kv_key is None:
            continue
        grouped.setdefault((int(group.layer_index), kv_key), set()).add(str(group.group_id))
    for group_ids in grouped.values():
        selected_in_unit = group_ids & selected
        if selected_in_unit and selected_in_unit != group_ids:
            return False
    return True


def _remaining_attention_metadata_is_compatible(
    model: Any,
    groups: Sequence[QwenWidthPruningGroup],
    selected_group_ids: Sequence[str],
    layer_count: int,
    removed_heads_by_layer: Mapping[int, int],
) -> bool:
    selected = set(str(group_id) for group_id in selected_group_ids)
    groups_by_layer: dict[int, list[QwenWidthPruningGroup]] = {}
    for group in groups:
        if group.kind == "attention_head":
            groups_by_layer.setdefault(int(group.layer_index), []).append(group)
    for layer_index in range(layer_count):
        layer_groups = groups_by_layer.get(layer_index, [])
        removed_query_heads = int(removed_heads_by_layer.get(layer_index, 0))
        kv_keys = {_attention_kv_share_key(group) for group in layer_groups}
        kv_keys.discard(None)
        if not kv_keys and removed_query_heads <= 0:
            continue
        pruned_kv_keys = _fully_selected_attention_kv_keys(layer_groups, selected)
        total_query_heads = _configured_attention_head_count(model, fallback=len(layer_groups))
        total_kv_heads = _configured_kv_head_count(model, fallback=len(kv_keys))
        remaining_query_heads = total_query_heads - removed_query_heads
        remaining_kv_heads = total_kv_heads - len(pruned_kv_keys)
        if remaining_query_heads <= 0 or remaining_kv_heads <= 0:
            return False
        if remaining_query_heads % remaining_kv_heads != 0:
            return False
    return True


def _configured_attention_head_count(model: Any, *, fallback: int) -> int:
    config = getattr(model, "config", None)
    configured = getattr(config, "num_attention_heads", None)
    return int(configured) if configured is not None else int(fallback)


def _configured_kv_head_count(model: Any, *, fallback: int) -> int:
    config = getattr(model, "config", None)
    configured = getattr(config, "num_key_value_heads", None)
    return int(configured) if configured is not None else int(fallback)


def _update_attention_head_metadata(
    modules: Mapping[str, Any],
    groups: Sequence[QwenWidthPruningGroup],
    prunable_kv_keys: set[tuple[tuple[str, tuple[int, ...]], ...]],
) -> None:
    heads_removed_by_module: dict[str, int] = {}
    kv_heads_removed_by_module: dict[str, int] = {}
    counted_kv_keys: set[tuple[str, tuple[tuple[str, tuple[int, ...]], ...]]] = set()
    for group in groups:
        if group.kind != "attention_head":
            continue
        module_indices = _module_channel_indices(group)
        if not module_indices:
            continue
        parent_name = next(iter(module_indices)).rsplit(".", 1)[0]
        heads_removed_by_module[parent_name] = heads_removed_by_module.get(parent_name, 0) + 1
        kv_key = _attention_kv_share_key(group)
        counted_key = (parent_name, kv_key) if kv_key is not None else None
        if kv_key is not None and kv_key in prunable_kv_keys and counted_key not in counted_kv_keys:
            kv_heads_removed_by_module[parent_name] = kv_heads_removed_by_module.get(parent_name, 0) + 1
            counted_kv_keys.add(counted_key)
    for module_name, removed_heads in heads_removed_by_module.items():
        attention_module = modules.get(module_name)
        if attention_module is None:
            continue
        for attr in ("num_heads", "num_attention_heads"):
            if hasattr(attention_module, attr):
                setattr(attention_module, attr, max(1, int(getattr(attention_module, attr)) - removed_heads))
        removed_kv_heads = kv_heads_removed_by_module.get(module_name, 0)
        if removed_kv_heads and hasattr(attention_module, "num_key_value_heads"):
            setattr(
                attention_module,
                "num_key_value_heads",
                max(1, int(getattr(attention_module, "num_key_value_heads")) - removed_kv_heads),
            )


def _update_config_for_structural_width_surgery(
    model: Any,
    modules: Mapping[str, Any],
    module_changes: Mapping[str, Mapping[str, object]],
    surviving_layer_indices: Sequence[int] | None = None,
) -> None:
    config = getattr(model, "config", None)
    if config is None:
        return
    if any(".mlp." in module_name for module_name in module_changes):
        intermediate_sizes = _mlp_intermediate_sizes_by_layer(
            modules,
            surviving_layer_indices=surviving_layer_indices,
        )
        unique_sizes = sorted(set(intermediate_sizes.values()))
        if len(unique_sizes) > 1:
            observed = ", ".join(
                f"layer{layer}={size}" for layer, size in sorted(intermediate_sizes.items())[:16]
            )
            raise ValueError(
                "structural MLP width surgery requires a uniform global intermediate_size across all layers; "
                f"observed {observed}"
            )
        if unique_sizes and hasattr(config, "intermediate_size"):
            setattr(config, "intermediate_size", int(unique_sizes[0]))
    for module_name in module_changes:
        if module_name.endswith("self_attn.q_proj"):
            attention_module = modules.get(module_name.rsplit(".", 1)[0])
            for attr in ("num_attention_heads", "num_heads"):
                if attention_module is not None and hasattr(attention_module, attr) and hasattr(config, "num_attention_heads"):
                    setattr(config, "num_attention_heads", max(1, int(getattr(attention_module, attr))))
                    break
        if module_name.endswith("self_attn.k_proj"):
            attention_module = modules.get(module_name.rsplit(".", 1)[0])
            if attention_module is not None and hasattr(attention_module, "num_key_value_heads") and hasattr(config, "num_key_value_heads"):
                setattr(config, "num_key_value_heads", max(1, int(getattr(attention_module, "num_key_value_heads"))))


def _mlp_intermediate_sizes_by_layer(
    modules: Mapping[str, Any],
    surviving_layer_indices: Sequence[int] | None = None,
) -> dict[int, int]:
    surviving_layer_set = (
        {int(layer) for layer in surviving_layer_indices}
        if surviving_layer_indices is not None
        else None
    )
    layer_sizes: dict[int, dict[str, int]] = {}
    for module_name, module in modules.items():
        if ".mlp." not in module_name:
            continue
        layer_index = _module_layer_index(module_name)
        if layer_index is None:
            continue
        if surviving_layer_set is not None and layer_index not in surviving_layer_set:
            continue
        if module_name.endswith("mlp.gate_proj") and hasattr(module, "out_features"):
            layer_sizes.setdefault(layer_index, {})["gate"] = int(getattr(module, "out_features"))
        elif module_name.endswith("mlp.up_proj") and hasattr(module, "out_features"):
            layer_sizes.setdefault(layer_index, {})["up"] = int(getattr(module, "out_features"))
        elif module_name.endswith("mlp.down_proj") and hasattr(module, "in_features"):
            layer_sizes.setdefault(layer_index, {})["down"] = int(getattr(module, "in_features"))
    intermediate_sizes: dict[int, int] = {}
    for layer_index, sizes in sorted(layer_sizes.items()):
        present_sizes = set(sizes.values())
        if len(present_sizes) > 1:
            raise ValueError(
                "structural MLP width surgery produced inconsistent MLP module shapes within "
                f"layer {layer_index}: {sizes}"
            )
        if present_sizes:
            intermediate_sizes[layer_index] = int(next(iter(present_sizes)))
    return intermediate_sizes


def _module_layer_index(module_name: str) -> int | None:
    parts = module_name.split(".")
    for index, part in enumerate(parts[:-1]):
        if part == "layers" and index + 1 < len(parts):
            try:
                return int(parts[index + 1])
            except ValueError:
                return None
    return None


def _module_changes_for_group(
    group: QwenWidthPruningGroup,
    module_changes: Mapping[str, Mapping[str, object]],
    prunable_kv_keys: set[tuple[tuple[str, tuple[int, ...]], ...]] | None = None,
) -> tuple[Mapping[str, object], ...]:
    changes: list[Mapping[str, object]] = []
    for module_name, _, indices in _group_module_operations(group, prunable_kv_keys=prunable_kv_keys):
        change = dict(module_changes[module_name])
        change["group_removed_indices"] = list(indices)
        changes.append(change)
    return tuple(changes)


def _module_channel_indices(group: QwenWidthPruningGroup) -> Mapping[str, tuple[int, ...]]:
    if group.module_channel_indices:
        return {str(name): tuple(int(index) for index in indices) for name, indices in group.module_channel_indices.items()}
    return {str(name): tuple(int(index) for index in group.channel_indices) for name in group.module_names}


def _required_module(modules: Mapping[str, Any], module_name: str, group_id: str) -> Any:
    module = modules.get(module_name)
    if module is None:
        raise ValueError(f"width group {group_id} references missing module {module_name}")
    return module


def _prune_linear_out_features(module: Any, module_name: str, removed_indices: Sequence[int]) -> dict[str, object]:
    weight = getattr(module, "weight", None)
    if weight is None:
        raise ValueError(f"{module_name} does not expose weight")
    before = _linear_shape(module)
    keep = _keep_indices(_size_at_dim(weight, 0), removed_indices)
    _replace_weight_data(module, _index_select(weight, 0, keep))
    bias = getattr(module, "bias", None)
    if bias is not None:
        _replace_bias_data(module, _index_select(bias, 0, keep))
    setattr(module, "out_features", len(keep))
    return {"module": module_name, "axis": "out_features", "removed_indices": list(removed_indices), "before": before, "after": _linear_shape(module)}


def _prune_linear_in_features(module: Any, module_name: str, removed_indices: Sequence[int]) -> dict[str, object]:
    weight = getattr(module, "weight", None)
    if weight is None:
        raise ValueError(f"{module_name} does not expose weight")
    before = _linear_shape(module)
    keep = _keep_indices(_size_at_dim(weight, 1), removed_indices)
    _replace_weight_data(module, _index_select(weight, 1, keep))
    setattr(module, "in_features", len(keep))
    return {"module": module_name, "axis": "in_features", "removed_indices": list(removed_indices), "before": before, "after": _linear_shape(module)}


def _keep_indices(size: int, removed_indices: Sequence[int]) -> list[int]:
    removed = {int(index) for index in removed_indices}
    if any(index < 0 or index >= size for index in removed):
        raise ValueError(f"removed channel index out of range for size {size}: {sorted(removed)}")
    if len(removed) >= size:
        raise ValueError("structural width surgery cannot remove every channel from a tensor dimension")
    return [index for index in range(size) if index not in removed]


def _index_select(value: Any, dim: int, keep: Sequence[int]) -> Any:
    try:
        import torch

        index = torch.tensor(list(keep), dtype=torch.long, device=value.device)
        with torch.no_grad():
            return value.index_select(dim, index).clone()
    except Exception:
        if dim == 0:
            return value[list(keep)]
        return value[:, list(keep)]


def _replace_weight_data(module: Any, value: Any) -> None:
    try:
        import torch

        if isinstance(getattr(module, "weight", None), torch.nn.Parameter):
            module.weight = torch.nn.Parameter(value)
            return
    except Exception:
        pass
    module.weight = value


def _replace_bias_data(module: Any, value: Any) -> None:
    try:
        import torch

        if isinstance(getattr(module, "bias", None), torch.nn.Parameter):
            module.bias = torch.nn.Parameter(value)
            return
    except Exception:
        pass
    module.bias = value


def _size_at_dim(value: Any, dim: int) -> int:
    shape = getattr(value, "shape", None)
    if shape is not None:
        return int(shape[dim])
    return len(value) if dim == 0 else len(value[0])


def _linear_shape(module: Any) -> dict[str, int]:
    return {
        "in_features": int(getattr(module, "in_features", 0) or _size_at_dim(getattr(module, "weight"), 1)),
        "out_features": int(getattr(module, "out_features", 0) or _size_at_dim(getattr(module, "weight"), 0)),
    }


def _group_surgery_record(group: QwenWidthPruningGroup, modules: Sequence[Mapping[str, object]]) -> dict[str, object]:
    return {
        "group_id": group.group_id,
        "layer_index": group.layer_index,
        "target": group.target,
        "kind": group.kind,
        "affected_channel_count": len(group.channel_indices),
        "modules": [dict(module) for module in modules],
    }


def _serving_notes(width_materialization: str) -> str:
    if width_materialization == "structural_tensor_surgery":
        return "Structurally width-pruned Hugging Face causal LM artifact; vLLM serving validation is Epic 6 work."
    if width_materialization == "dense_mask_fallback":
        return "Dense masked width fallback artifact; not deployment-latency claim evidence."
    return "Depth-skipped Hugging Face causal LM artifact; vLLM serving validation is Epic 6 work."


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
            f"- Width group IDs: `{pruning.get('width_group_ids', [])}`",
            f"- Width group-map hash: `{pruning.get('width_pruning_group_map_hash', '')}`",
            f"- Width target family: `{pruning.get('width_target_family', '')}`",
            f"- Width layer index: `{pruning.get('width_layer_index', '')}`",
            f"- Realized width groups: `{pruning.get('width_budget_realized_group_count', '')}`",
            f"- Realized affected channels: `{pruning.get('width_budget_realized_affected_channels', '')}`",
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
    _renumber_qwen_layer_indices(kept_layers)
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


def _renumber_qwen_layer_indices(layers: Sequence[Any]) -> None:
    for index, layer in enumerate(layers):
        for module in (layer, getattr(layer, "self_attn", None)):
            if module is not None and hasattr(module, "layer_idx"):
                setattr(module, "layer_idx", index)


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
