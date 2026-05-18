"""LoRA fine-tuning primitives for the Epic 2 optimization loop."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .kd import build_pytorchjob_manifest
from .pruning import ArtifactConvention


@dataclass(frozen=True)
class LoRAConfig:
    """Configuration for PEFT-compatible LoRA adapter training."""

    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    learning_rate: float = 0.1
    training_steps: int = 16
    target_quality_drop: float = 0.02
    artifact_root: str = "s3://mlflow/artifacts/slm-optimizer"
    experiment_name: str = "slm-optimizer"
    run_id: str = "local"

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank


@dataclass(frozen=True)
class LoRAExample:
    features: tuple[float, ...]
    label: int


@dataclass(frozen=True)
class BaseLinearModel:
    weights: tuple[tuple[float, ...], ...]
    bias: tuple[float, ...]
    modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    @classmethod
    def zeros(cls, feature_count: int, class_count: int) -> "BaseLinearModel":
        return cls(
            weights=tuple(tuple(0.0 for _ in range(feature_count)) for _ in range(class_count)),
            bias=tuple(0.0 for _ in range(class_count)),
        )

    def logits(self, features: Sequence[float]) -> tuple[float, ...]:
        return tuple(
            self.bias[class_index]
            + sum(weight * value for weight, value in zip(self.weights[class_index], features))
            for class_index in range(len(self.bias))
        )


@dataclass
class LoRAAdapter:
    config: LoRAConfig
    target_modules: tuple[str, ...]
    delta_weights: list[list[float]]
    delta_bias: list[float]

    @classmethod
    def zeros(cls, config: LoRAConfig, target_modules: Sequence[str], feature_count: int, class_count: int) -> "LoRAAdapter":
        return cls(
            config=config,
            target_modules=tuple(target_modules),
            delta_weights=[[0.0 for _ in range(feature_count)] for _ in range(class_count)],
            delta_bias=[0.0 for _ in range(class_count)],
        )


@dataclass(frozen=True)
class LoRAMetadata:
    target_modules: tuple[str, ...]
    rank: int
    alpha: float
    dropout: float
    learning_rate: float
    training_steps: int
    adapter_artifact_uri: str
    merged_model_artifact_uri: str
    metrics: Mapping[str, float]

    def mlflow_metrics(self) -> dict[str, float]:
        return dict(self.metrics)

    def mlflow_params(self) -> dict[str, str]:
        return {
            "lora_target_modules": ",".join(self.target_modules),
            "lora_rank": str(self.rank),
            "lora_alpha": str(self.alpha),
            "lora_dropout": str(self.dropout),
            "lora_learning_rate": str(self.learning_rate),
            "lora_training_steps": str(self.training_steps),
            "adapter_artifact_uri": self.adapter_artifact_uri,
            "merged_model_artifact_uri": self.merged_model_artifact_uri,
        }


@dataclass(frozen=True)
class LoRATrainingResult:
    adapter: LoRAAdapter
    metadata: LoRAMetadata
    loss_curve: tuple[float, ...]
    quality_curve: tuple[float, ...]
    merged_model: BaseLinearModel


def create_peft_lora_config(config: LoRAConfig):
    """Create a real PEFT LoraConfig when PEFT is installed."""

    _validate_config(config)
    try:
        from peft import LoraConfig
    except ModuleNotFoundError as exc:
        raise RuntimeError("install the lora optional dependencies to create a PEFT LoRA config") from exc

    return LoraConfig(
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=list(config.target_modules),
        bias="none",
    )


def inject_peft_lora_adapter(model, config: LoRAConfig):
    """Inject a PEFT LoRA adapter into a Hugging Face model when PEFT is installed."""

    try:
        from peft import get_peft_model
    except ModuleNotFoundError as exc:
        raise RuntimeError("install the lora optional dependencies to inject PEFT adapters") from exc
    return get_peft_model(model, create_peft_lora_config(config))


def inject_lora_adapter(model: BaseLinearModel, config: LoRAConfig) -> LoRAAdapter:
    """Create a trainable LoRA adapter for supported target modules."""

    _validate_config(config)
    unsupported = set(config.target_modules).difference(model.modules)
    if unsupported:
        raise ValueError(f"target modules are not supported by the selected architecture: {sorted(unsupported)}")
    feature_count = len(model.weights[0]) if model.weights else 0
    class_count = len(model.weights)
    return LoRAAdapter.zeros(config, config.target_modules, feature_count, class_count)


def train_lora_adapter(
    model: BaseLinearModel,
    adapter: LoRAAdapter,
    examples: Sequence[LoRAExample],
    *,
    baseline_quality: float | None = None,
) -> LoRATrainingResult:
    """Run a small deterministic adapter-only training loop."""

    if not examples:
        raise ValueError("LoRA training requires at least one example")
    config = adapter.config
    _validate_config(config)
    loss_curve: list[float] = []
    quality_curve: list[float] = []

    for _ in range(config.training_steps):
        total_loss = 0.0
        for example in examples:
            logits = _logits_with_adapter(model, adapter, example.features)
            probs = _softmax(logits)
            target = _one_hot(example.label, len(probs))
            grad = [predicted - expected for predicted, expected in zip(probs, target)]
            for class_index, class_grad in enumerate(grad):
                adapter.delta_bias[class_index] -= config.learning_rate * class_grad * config.scaling
                for feature_index, value in enumerate(example.features):
                    adapter.delta_weights[class_index][feature_index] -= (
                        config.learning_rate * class_grad * value * config.scaling
                    )
            total_loss += _cross_entropy(target, probs)
        loss_curve.append(total_loss / len(examples))
        quality_curve.append(_accuracy(model, adapter, examples))

    merged_model = merge_lora_adapter(model, adapter)
    adapter_uri = ArtifactConvention(config.artifact_root, config.experiment_name, config.run_id, stage="lora").uri_for(
        "adapter-checkpoint"
    )
    merged_uri = ArtifactConvention(config.artifact_root, config.experiment_name, config.run_id, stage="lora").uri_for(
        "merged-model"
    )
    baseline = baseline_quality if baseline_quality is not None else quality_curve[0]
    final_quality = quality_curve[-1]
    regression = max(0.0, baseline - final_quality)
    metadata = LoRAMetadata(
        target_modules=adapter.target_modules,
        rank=config.rank,
        alpha=config.alpha,
        dropout=config.dropout,
        learning_rate=config.learning_rate,
        training_steps=config.training_steps,
        adapter_artifact_uri=adapter_uri,
        merged_model_artifact_uri=merged_uri,
        metrics={
            "lora_loss_initial": loss_curve[0],
            "lora_loss_final": loss_curve[-1],
            "benchmark_score": final_quality,
            "benchmark_regression": regression,
            "merge_regression_acceptable": float(regression <= config.target_quality_drop),
        },
    )
    return LoRATrainingResult(
        adapter=adapter,
        metadata=metadata,
        loss_curve=tuple(loss_curve),
        quality_curve=tuple(quality_curve),
        merged_model=merged_model,
    )


def save_lora_adapter(adapter: LoRAAdapter, path: Path) -> None:
    payload = {
        "config": {
            "target_modules": list(adapter.config.target_modules),
            "rank": adapter.config.rank,
            "alpha": adapter.config.alpha,
            "dropout": adapter.config.dropout,
            "learning_rate": adapter.config.learning_rate,
            "training_steps": adapter.config.training_steps,
            "target_quality_drop": adapter.config.target_quality_drop,
            "artifact_root": adapter.config.artifact_root,
            "experiment_name": adapter.config.experiment_name,
            "run_id": adapter.config.run_id,
        },
        "target_modules": list(adapter.target_modules),
        "delta_weights": adapter.delta_weights,
        "delta_bias": adapter.delta_bias,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_lora_adapter(path: Path) -> LoRAAdapter:
    payload = json.loads(path.read_text(encoding="utf-8"))
    config_payload = payload["config"]
    config = LoRAConfig(
        target_modules=tuple(config_payload["target_modules"]),
        rank=int(config_payload["rank"]),
        alpha=float(config_payload["alpha"]),
        dropout=float(config_payload["dropout"]),
        learning_rate=float(config_payload["learning_rate"]),
        training_steps=int(config_payload["training_steps"]),
        target_quality_drop=float(config_payload["target_quality_drop"]),
        artifact_root=str(config_payload["artifact_root"]),
        experiment_name=str(config_payload["experiment_name"]),
        run_id=str(config_payload["run_id"]),
    )
    return LoRAAdapter(
        config=config,
        target_modules=tuple(payload["target_modules"]),
        delta_weights=[list(map(float, row)) for row in payload["delta_weights"]],
        delta_bias=list(map(float, payload["delta_bias"])),
    )


def merge_lora_adapter(model: BaseLinearModel, adapter: LoRAAdapter) -> BaseLinearModel:
    weights = []
    for class_index, row in enumerate(model.weights):
        weights.append(
            tuple(weight + adapter.delta_weights[class_index][feature_index] for feature_index, weight in enumerate(row))
        )
    bias = tuple(value + adapter.delta_bias[index] for index, value in enumerate(model.bias))
    return BaseLinearModel(weights=tuple(weights), bias=bias, modules=model.modules)


def build_lora_pytorchjob_manifest(
    *,
    name: str = "lora-smoke",
    image: str = "registry.local/slm-optimizer:dev",
    command: Sequence[str] = ("python", "-m", "slm_optimizer.optimization.lora"),
) -> dict:
    return build_pytorchjob_manifest(name=name, image=image, command=command)


def _validate_config(config: LoRAConfig) -> None:
    if config.rank <= 0:
        raise ValueError("LoRA rank must be positive")
    if config.alpha <= 0:
        raise ValueError("LoRA alpha must be positive")
    if not 0.0 <= config.dropout < 1.0:
        raise ValueError("LoRA dropout must be in [0, 1)")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if config.training_steps <= 0:
        raise ValueError("training_steps must be positive")
    if not config.target_modules:
        raise ValueError("at least one target module is required")


def _logits_with_adapter(model: BaseLinearModel, adapter: LoRAAdapter, features: Sequence[float]) -> tuple[float, ...]:
    base = model.logits(features)
    return tuple(
        base[class_index]
        + adapter.delta_bias[class_index]
        + sum(weight * value for weight, value in zip(adapter.delta_weights[class_index], features))
        for class_index in range(len(base))
    )


def _accuracy(model: BaseLinearModel, adapter: LoRAAdapter, examples: Sequence[LoRAExample]) -> float:
    correct = 0
    for example in examples:
        logits = _logits_with_adapter(model, adapter, example.features)
        prediction = max(range(len(logits)), key=lambda index: logits[index])
        correct += int(prediction == example.label)
    return correct / len(examples)


def _softmax(values: Sequence[float]) -> list[float]:
    from math import exp

    shifted = [value - max(values) for value in values]
    exps = [exp(value) for value in shifted]
    total = sum(exps)
    return [value / total for value in exps]


def _one_hot(label: int, size: int) -> list[float]:
    if not 0 <= label < size:
        raise ValueError("label is outside the class range")
    values = [0.0 for _ in range(size)]
    values[label] = 1.0
    return values


def _cross_entropy(target: Sequence[float], predicted: Sequence[float]) -> float:
    from math import log

    return -sum(target_value * log(max(pred_value, 1e-12)) for target_value, pred_value in zip(target, predicted))
