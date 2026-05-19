"""Structured pruning primitives for Epic 2.

The module intentionally works on a lightweight model description instead of a
specific transformer implementation. Later KFP steps can adapt real model
weights into ``LayerSpec`` objects, persist the emitted masks, and apply them in
framework-specific code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import ceil
from typing import Mapping, Sequence


class CalibrationDataset(str, Enum):
    """Supported calibration datasets for importance scoring."""

    PILE = "pile"
    C4 = "c4"
    WIKITEXT2 = "wikitext2"


class PrecisionPolicy(str, Enum):
    """Development precision policy for toaster/Titan RTX."""

    FP16 = "fp16"
    BF16 = "bf16"


@dataclass(frozen=True)
class LayerSpec:
    """Framework-neutral structural data for one transformer layer."""

    name: str
    parameter_count: int
    activation_norm: float = 0.0
    loss_sensitivity: float = 0.0
    cosine_similarity: float = 0.0
    ffn_weights: tuple[float, ...] = ()
    attention_weights: tuple[float, ...] = ()
    ffn_gradients: tuple[float, ...] = ()
    attention_gradients: tuple[float, ...] = ()


@dataclass(frozen=True)
class SparsityScheduler:
    """Simple monotonic scheduler for gradual width pruning."""

    start_ratio: float = 0.0
    final_ratio: float = 0.0
    warmup_steps: int = 0
    total_steps: int = 1
    schedule: str = "linear"

    def ratio_at(self, step: int) -> float:
        if self.total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if self.start_ratio < 0 or self.final_ratio < 0:
            raise ValueError("sparsity ratios must be non-negative")
        if self.start_ratio > self.final_ratio:
            raise ValueError("start_ratio cannot exceed final_ratio")
        if step <= self.warmup_steps:
            return self.start_ratio
        if step >= self.total_steps:
            return self.final_ratio

        progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        if self.schedule == "linear":
            scaled = progress
        elif self.schedule == "cubic":
            scaled = 1 - (1 - progress) ** 3
        else:
            raise ValueError(f"unsupported sparsity schedule: {self.schedule}")
        return self.start_ratio + (self.final_ratio - self.start_ratio) * scaled


@dataclass(frozen=True)
class PruningConfig:
    """Configuration for depth and width pruning."""

    depth_pruning_count: int = 0
    layer_selection_strategy: str = "activation_norm"
    width_pruning_ratio: float = 0.0
    width_pruning_target: str = "joint"
    calibration_dataset: CalibrationDataset = CalibrationDataset.PILE
    precision: PrecisionPolicy = PrecisionPolicy.BF16
    artifact_root: str = "s3://mlflow/artifacts/slm-optimizer"
    experiment_name: str = "slm-optimizer"
    run_id: str = "local"
    scheduler: SparsityScheduler | None = None


@dataclass(frozen=True)
class ArtifactConvention:
    """KFP/MinIO/MLflow-compatible artifact path convention."""

    root: str
    experiment_name: str
    run_id: str
    stage: str = "pruning"

    def uri_for(self, name: str) -> str:
        cleaned = name.strip().strip("/")
        if not cleaned:
            raise ValueError("artifact name cannot be empty")
        parts = [
            self.root.rstrip("/"),
            self.experiment_name.strip("/"),
            self.run_id.strip("/"),
            self.stage.strip("/"),
            cleaned,
        ]
        return "/".join(part for part in parts if part)


@dataclass(frozen=True)
class PruningMetadata:
    """Metadata consumed by KD, Optuna, and MLflow steps."""

    regime: str
    calibration_dataset: str
    precision: str
    fp8_excluded: bool
    depth_pruned_layers: tuple[str, ...]
    width_pruning_target: str
    width_pruning_ratio: float
    parameter_count_before: int
    parameter_count_after: int
    sparsity: float
    checkpoint_size_bytes: int
    pre_kd_metrics: Mapping[str, float]
    artifact_uri: str
    layer_selection_strategy: str = "activation_norm"

    def mlflow_metrics(self) -> dict[str, float]:
        metrics = {
            "checkpoint_size_bytes": float(self.checkpoint_size_bytes),
            "parameter_count_before": float(self.parameter_count_before),
            "parameter_count_after": float(self.parameter_count_after),
            "sparsity": self.sparsity,
        }
        metrics.update({f"pre_kd_{key}": float(value) for key, value in self.pre_kd_metrics.items()})
        return metrics

    def mlflow_params(self) -> dict[str, str]:
        return {
            "pruning_regime": self.regime,
            "calibration_dataset": self.calibration_dataset,
            "precision": self.precision,
            "fp8_excluded": str(self.fp8_excluded).lower(),
            "layer_selection_strategy": self.layer_selection_strategy,
            "width_pruning_target": self.width_pruning_target,
            "width_pruning_ratio": str(self.width_pruning_ratio),
            "depth_pruned_layers": ",".join(self.depth_pruned_layers),
            "artifact_uri": self.artifact_uri,
        }


@dataclass(frozen=True)
class PruningPlan:
    """Complete pruning output for the next optimization stage."""

    depth_mask: Mapping[str, bool]
    width_masks: Mapping[str, Mapping[str, tuple[bool, ...]]]
    metadata: PruningMetadata
    scheduler_trace: tuple[float, ...] = field(default_factory=tuple)


def build_artifact_uri(
    artifact_root: str,
    experiment_name: str,
    run_id: str,
    name: str = "pruned-model",
) -> str:
    return ArtifactConvention(artifact_root, experiment_name, run_id).uri_for(name)


def apply_pruning(
    layers: Sequence[LayerSpec],
    config: PruningConfig,
    *,
    pre_kd_metrics: Mapping[str, float] | None = None,
    checkpoint_bytes_per_parameter: int = 2,
) -> PruningPlan:
    """Build depth and width pruning masks plus KD/MLflow metadata."""

    _validate_config(config)
    if not layers:
        raise ValueError("at least one layer is required")

    depth_pruned = _select_depth_layers(layers, config)
    depth_mask = {layer.name: layer.name not in depth_pruned for layer in layers}
    width_masks = _build_width_masks(layers, config, depth_pruned)

    before_params = sum(layer.parameter_count for layer in layers)
    after_params = _estimate_remaining_parameters(layers, depth_mask, width_masks)
    sparsity = 1.0 - (after_params / before_params if before_params else 0.0)
    regime = _regime(config.depth_pruning_count, config.width_pruning_ratio)
    artifact_uri = build_artifact_uri(config.artifact_root, config.experiment_name, config.run_id)

    scheduler = config.scheduler or SparsityScheduler(final_ratio=config.width_pruning_ratio)
    scheduler_trace = tuple(round(scheduler.ratio_at(step), 6) for step in range(scheduler.total_steps + 1))

    metadata = PruningMetadata(
        regime=regime,
        calibration_dataset=config.calibration_dataset.value,
        precision=config.precision.value,
        fp8_excluded=True,
        depth_pruned_layers=tuple(sorted(depth_pruned, key=lambda name: list(depth_mask).index(name))),
        width_pruning_target=config.width_pruning_target,
        width_pruning_ratio=config.width_pruning_ratio,
        parameter_count_before=before_params,
        parameter_count_after=after_params,
        sparsity=sparsity,
        checkpoint_size_bytes=after_params * checkpoint_bytes_per_parameter,
        pre_kd_metrics=pre_kd_metrics or {},
        artifact_uri=artifact_uri,
        layer_selection_strategy=config.layer_selection_strategy,
    )
    return PruningPlan(depth_mask=depth_mask, width_masks=width_masks, metadata=metadata, scheduler_trace=scheduler_trace)


def _validate_config(config: PruningConfig) -> None:
    if config.depth_pruning_count < 0:
        raise ValueError("depth_pruning_count cannot be negative")
    if not 0.0 <= config.width_pruning_ratio <= 0.35:
        raise ValueError("width_pruning_ratio must be between 0.0 and 0.35 for dev search")
    if config.width_pruning_target not in {"ffn_only", "attention_only", "joint"}:
        raise ValueError("width_pruning_target must be ffn_only, attention_only, or joint")
    if config.layer_selection_strategy not in {"activation_norm", "loss_sensitivity", "cosine_similarity"}:
        raise ValueError("unsupported layer_selection_strategy")


def _select_depth_layers(layers: Sequence[LayerSpec], config: PruningConfig) -> set[str]:
    if config.depth_pruning_count == 0:
        return set()
    if config.depth_pruning_count >= len(layers):
        raise ValueError("depth_pruning_count must leave at least one layer")

    second_half = {layer.name for layer in layers[len(layers) // 2 :]}

    def score(layer: LayerSpec) -> tuple[float, int]:
        metric = getattr(layer, config.layer_selection_strategy)
        second_half_priority = 0 if layer.name in second_half else 1
        return (metric, second_half_priority)

    ranked = sorted(layers, key=score)
    return {layer.name for layer in ranked[: config.depth_pruning_count]}


def _build_width_masks(
    layers: Sequence[LayerSpec],
    config: PruningConfig,
    depth_pruned: set[str],
) -> dict[str, dict[str, tuple[bool, ...]]]:
    masks: dict[str, dict[str, tuple[bool, ...]]] = {}
    for layer in layers:
        if layer.name in depth_pruned:
            masks[layer.name] = {
                "ffn": tuple(False for _ in layer.ffn_weights),
                "attention": tuple(False for _ in layer.attention_weights),
            }
            continue

        layer_masks: dict[str, tuple[bool, ...]] = {}
        if config.width_pruning_target in {"ffn_only", "joint"}:
            layer_masks["ffn"] = _mask_by_importance(layer.ffn_weights, layer.ffn_gradients, config.width_pruning_ratio)
        else:
            layer_masks["ffn"] = tuple(True for _ in layer.ffn_weights)

        if config.width_pruning_target in {"attention_only", "joint"}:
            layer_masks["attention"] = _mask_by_importance(
                layer.attention_weights,
                layer.attention_gradients,
                config.width_pruning_ratio,
            )
        else:
            layer_masks["attention"] = tuple(True for _ in layer.attention_weights)
        masks[layer.name] = layer_masks
    return masks


def _mask_by_importance(
    weights: Sequence[float],
    gradients: Sequence[float],
    pruning_ratio: float,
) -> tuple[bool, ...]:
    if not weights:
        return ()
    prune_count = int(ceil(len(weights) * pruning_ratio))
    if prune_count == 0:
        return tuple(True for _ in weights)
    if gradients and len(gradients) != len(weights):
        raise ValueError("gradient length must match weight length")

    scores = []
    for index, weight in enumerate(weights):
        gradient = abs(gradients[index]) if gradients else 1.0
        scores.append((abs(weight) * gradient, index))
    pruned_indices = {index for _, index in sorted(scores)[:prune_count]}
    return tuple(index not in pruned_indices for index in range(len(weights)))


def _estimate_remaining_parameters(
    layers: Sequence[LayerSpec],
    depth_mask: Mapping[str, bool],
    width_masks: Mapping[str, Mapping[str, Sequence[bool]]],
) -> int:
    remaining = 0
    for layer in layers:
        if not depth_mask[layer.name]:
            continue
        masks = width_masks[layer.name]
        unit_count = len(masks.get("ffn", ())) + len(masks.get("attention", ()))
        kept_count = sum(masks.get("ffn", ())) + sum(masks.get("attention", ()))
        if unit_count == 0:
            remaining += layer.parameter_count
        else:
            remaining += int(round(layer.parameter_count * (kept_count / unit_count)))
    return remaining


def _regime(depth_count: int, width_ratio: float) -> str:
    has_depth = depth_count > 0
    has_width = width_ratio > 0
    if has_depth and has_width:
        return "joint"
    if has_depth:
        return "depth-only"
    if has_width:
        return "width-only"
    return "no-op"
