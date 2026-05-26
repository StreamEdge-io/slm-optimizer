"""Knowledge distillation primitives for the Epic 2 optimization loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import exp, log
import time
from typing import Mapping, Sequence

from .pruning import ArtifactConvention, PruningMetadata

KD_TRAIN_LOSS_METRIC = "kd.train_loss"
KD_LOSS_CURVE_ARTIFACT = "kd-loss-curve.json"
KD_MLFLOW_LOG_INTERVAL_MAX = 1000


class KDLossConfig(str, Enum):
    LOGIT_ONLY = "logit_only"
    COMPOUND_KD = "compound_kd"
    FLEX_KD = "flex_kd"
    LRC = "lrc"
    SELF_DATA = "self_data"


@dataclass(frozen=True)
class KDConfig:
    kd_temperature: float = 4.0
    kd_alpha: float = 0.0
    kd_beta: float = 0.0
    kd_gamma: float = 0.0
    learning_rate: float = 0.1
    epochs: int = 8
    target_quality: float = 0.95
    kd_loss_config: KDLossConfig | None = None
    enable_lrc: bool = False
    enable_self_data: bool = False
    artifact_root: str = "s3://mlflow/artifacts/slm-optimizer"
    experiment_name: str = "slm-optimizer"
    run_id: str = "local"


@dataclass(frozen=True)
class DistillationExample:
    features: tuple[float, ...]
    label: int


@dataclass(frozen=True)
class FrozenTeacher:
    logits_by_example: tuple[tuple[float, ...], ...]

    def logits(self, index: int) -> tuple[float, ...]:
        return self.logits_by_example[index]


@dataclass
class LinearStudent:
    weights: list[list[float]]
    bias: list[float]

    @classmethod
    def zeros(cls, feature_count: int, class_count: int) -> "LinearStudent":
        return cls(
            weights=[[0.0 for _ in range(feature_count)] for _ in range(class_count)],
            bias=[0.0 for _ in range(class_count)],
        )

    def logits(self, features: Sequence[float]) -> tuple[float, ...]:
        return tuple(
            self.bias[class_index]
            + sum(weight * value for weight, value in zip(self.weights[class_index], features))
            for class_index in range(len(self.bias))
        )


@dataclass(frozen=True)
class KDMetadata:
    loss_config: str
    pruning_regime: str
    teacher_frozen: bool
    target_quality: float
    final_quality: float
    quality_gap: float
    artifact_uri: str
    metrics: Mapping[str, float]

    def mlflow_metrics(self) -> dict[str, float]:
        return dict(self.metrics)

    def mlflow_params(self) -> dict[str, str]:
        return {
            "kd_loss_config": self.loss_config,
            "pruning_regime": self.pruning_regime,
            "teacher_frozen": str(self.teacher_frozen).lower(),
            "target_quality": str(self.target_quality),
            "artifact_uri": self.artifact_uri,
        }

    def optuna_report(self) -> dict[str, float]:
        return {
            "benchmark_score": self.final_quality,
            "accuracy_delta": self.quality_gap,
            "final_kd_loss": self.metrics["kd_loss_final"],
        }


@dataclass(frozen=True)
class KDTrainingResult:
    metadata: KDMetadata
    loss_curve: tuple[float, ...]
    quality_curve: tuple[float, ...]
    epoch_duration_curve: tuple[float, ...]
    student: LinearStudent = field(repr=False)


def kd_loss_curve_points(loss_curve: Sequence[float], log_interval: int) -> tuple[dict[str, float | int], ...]:
    if log_interval <= 0:
        raise ValueError("kd mlflow log interval must be positive")
    if log_interval > KD_MLFLOW_LOG_INTERVAL_MAX:
        raise ValueError(f"kd mlflow log interval cannot exceed {KD_MLFLOW_LOG_INTERVAL_MAX}")
    final_epoch = len(loss_curve)
    return tuple(
        {"epoch": epoch, "loss": float(loss)}
        for epoch, loss in enumerate(loss_curve, start=1)
        if epoch % log_interval == 0 or epoch == final_epoch
    )


def kd_loss_curve_payload(
    *,
    run_id: str,
    mode: str,
    loss_curve: Sequence[float],
    log_interval: int,
    quality_curve: Sequence[float] = (),
    metric_history_error: str = "",
    artifact_error: str = "",
) -> dict[str, object]:
    points = kd_loss_curve_points(loss_curve, log_interval)
    logged_epochs = {int(point["epoch"]) for point in points}
    quality_points = tuple(
        {"epoch": epoch, "quality": float(quality)}
        for epoch, quality in enumerate(quality_curve, start=1)
        if epoch in logged_epochs
    )
    return {
        "schema_version": "kd-loss-curve-v1",
        "run_id": run_id,
        "mode": mode,
        "metric_name": KD_TRAIN_LOSS_METRIC,
        "log_interval": log_interval,
        "total_epochs": len(loss_curve),
        "logged_point_count": len(points),
        "points": list(points),
        "quality_points": list(quality_points),
        "metric_history_error": metric_history_error,
        "artifact_error": artifact_error,
    }


def log_kd_loss_curve_to_mlflow(
    *,
    mlflow,
    run_id: str,
    mode: str,
    loss_curve: Sequence[float],
    log_interval: int,
    quality_curve: Sequence[float] = (),
) -> dict[str, object]:
    """Log KD loss curve to MLflow without making tracking failures fatal."""

    if not loss_curve:
        return {
            "metric_name": KD_TRAIN_LOSS_METRIC,
            "artifact_path": KD_LOSS_CURVE_ARTIFACT,
            "point_count": 0,
            "metric_history_logged": False,
            "artifact_logged": False,
            "metric_history_error": "",
            "artifact_error": "",
        }

    points = kd_loss_curve_points(loss_curve, log_interval)
    status: dict[str, object] = {
        "metric_name": KD_TRAIN_LOSS_METRIC,
        "artifact_path": KD_LOSS_CURVE_ARTIFACT,
        "point_count": len(points),
        "metric_history_logged": False,
        "artifact_logged": False,
        "metric_history_error": "",
        "artifact_error": "",
    }

    try:
        from mlflow.entities import Metric

        timestamp_ms = int(time.time() * 1000)
        metrics = [
            Metric(KD_TRAIN_LOSS_METRIC, float(point["loss"]), timestamp_ms, int(point["epoch"]))
            for point in points
        ]
        client = mlflow.tracking.MlflowClient()
        client.log_batch(run_id, metrics=metrics, synchronous=False)
        status["metric_history_logged"] = True
    except Exception as exc:  # pragma: no cover - exercised by tests with fake MLflow clients
        status["metric_history_error"] = str(exc)

    payload = kd_loss_curve_payload(
        run_id=run_id,
        mode=mode,
        loss_curve=loss_curve,
        log_interval=log_interval,
        quality_curve=quality_curve,
        metric_history_error=str(status["metric_history_error"]),
    )
    try:
        mlflow.log_dict(payload, KD_LOSS_CURVE_ARTIFACT)
        status["artifact_logged"] = True
    except Exception as exc:  # pragma: no cover - exercised by tests with fake MLflow clients
        status["artifact_error"] = str(exc)

    return status


def select_loss_config(
    pruning: PruningMetadata,
    *,
    low_data: bool = False,
    requested: KDLossConfig | None = None,
) -> KDLossConfig:
    if requested is not None:
        if requested == KDLossConfig.LRC and not low_data:
            raise ValueError("lrc loss config must be explicitly enabled for low-data scenarios")
        return requested
    if low_data:
        return KDLossConfig.LRC
    if pruning.regime == "width-only" and pruning.width_pruning_ratio < 0.25:
        return KDLossConfig.LOGIT_ONLY
    if pruning.regime == "joint":
        return KDLossConfig.FLEX_KD
    if pruning.regime == "depth-only":
        return KDLossConfig.COMPOUND_KD
    return KDLossConfig.LOGIT_ONLY


def run_distillation(
    teacher: FrozenTeacher,
    student: LinearStudent,
    examples: Sequence[DistillationExample],
    config: KDConfig,
    pruning: PruningMetadata,
) -> KDTrainingResult:
    if not examples:
        raise ValueError("distillation requires at least one example")
    if config.kd_temperature <= 0:
        raise ValueError("kd_temperature must be positive")
    if not 0.0 <= config.kd_alpha <= 1.0:
        raise ValueError("kd_alpha must be between 0 and 1")
    if config.epochs <= 0:
        raise ValueError("epochs must be positive")

    teacher_before = teacher.logits_by_example
    loss_config = select_loss_config(
        pruning,
        low_data=config.enable_lrc or config.enable_self_data,
        requested=config.kd_loss_config,
    )
    if loss_config == KDLossConfig.LRC and not config.enable_lrc:
        raise ValueError("lrc is feature-flagged; set enable_lrc=True")
    if loss_config == KDLossConfig.SELF_DATA and not config.enable_self_data:
        raise ValueError("self-data distillation is feature-flagged; set enable_self_data=True")

    loss_curve: list[float] = []
    quality_curve: list[float] = []
    epoch_duration_curve: list[float] = []
    stage_start = time.monotonic()
    for _ in range(config.epochs):
        epoch_start = time.monotonic()
        total_loss = 0.0
        for index, example in enumerate(examples):
            teacher_logits = teacher.logits(index)
            student_logits = student.logits(example.features)
            grad, loss = _loss_gradient(student_logits, teacher_logits, example.label, config, loss_config)
            _apply_gradient(student, example.features, grad, config.learning_rate)
            total_loss += loss
        loss_curve.append(total_loss / len(examples))
        quality_curve.append(_accuracy(student, examples))
        epoch_duration_curve.append(round(time.monotonic() - epoch_start, 6))
    stage_duration = round(time.monotonic() - stage_start, 6)

    teacher_frozen = teacher.logits_by_example == teacher_before
    final_quality = quality_curve[-1]
    quality_gap = max(0.0, config.target_quality - final_quality)
    initial_loss = loss_curve[0]
    final_loss = loss_curve[-1]
    artifact_uri = ArtifactConvention(
        config.artifact_root,
        config.experiment_name,
        config.run_id,
        stage="kd",
    ).uri_for("student-checkpoint")
    metadata = KDMetadata(
        loss_config=loss_config.value,
        pruning_regime=pruning.regime,
        teacher_frozen=teacher_frozen,
        target_quality=config.target_quality,
        final_quality=final_quality,
        quality_gap=quality_gap,
        artifact_uri=artifact_uri,
        metrics={
            "kd.epoch.total": float(config.epochs),
            "kd.epoch.completed": float(len(loss_curve)),
            "kd.progress.percent": round(len(loss_curve) / config.epochs * 100.0, 6),
            "kd.epoch.duration_seconds_p95": _percentile(epoch_duration_curve, 0.95),
            "kd.stage.duration_seconds_p95": _percentile([stage_duration], 0.95),
            "kd.examples.count": float(len(examples)),
            "kd.loss.initial": initial_loss,
            "kd.loss.final": final_loss,
            "kd.loss.delta": final_loss - initial_loss,
            "kd.quality.final": final_quality,
            "kd.quality.target": config.target_quality,
            "kd.quality.gap": quality_gap,
            "kd_loss_initial": initial_loss,
            "kd_loss_final": final_loss,
            "benchmark_score": final_quality,
            "accuracy_delta": quality_gap,
        },
    )
    return KDTrainingResult(
        metadata=metadata,
        loss_curve=tuple(loss_curve),
        quality_curve=tuple(quality_curve),
        epoch_duration_curve=tuple(epoch_duration_curve),
        student=student,
    )


def build_pytorchjob_manifest(
    *,
    name: str,
    image: str,
    command: Sequence[str],
    namespace: str = "slm-training",
    queue_name: str = "kfp-training",
    gpu_count: int = 1,
) -> dict:
    """Build a PyTorchJob-compatible manifest for k3s/Kueue execution."""

    return {
        "apiVersion": "kubeflow.org/v1",
        "kind": "PyTorchJob",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": {"kueue.x-k8s.io/queue-name": queue_name},
        },
        "spec": {
            "pytorchReplicaSpecs": {
                "Master": {
                    "replicas": 1,
                    "restartPolicy": "Never",
                    "template": {
                        "spec": {
                            "runtimeClassName": "nvidia",
                            "containers": [
                                {
                                    "name": "pytorch",
                                    "image": image,
                                    "command": list(command),
                                    "resources": {"limits": {"nvidia.com/gpu": gpu_count}},
                                }
                            ],
                        }
                    },
                }
            }
        },
    }


def _loss_gradient(
    student_logits: Sequence[float],
    teacher_logits: Sequence[float],
    label: int,
    config: KDConfig,
    loss_config: KDLossConfig,
) -> tuple[list[float], float]:
    temperature = config.kd_temperature
    teacher_probs = _softmax([value / temperature for value in teacher_logits])
    student_probs = _softmax([value / temperature for value in student_logits])
    hard_probs = _one_hot(label, len(student_logits))

    kd_alpha = config.kd_alpha
    if loss_config == KDLossConfig.LOGIT_ONLY:
        kd_alpha = 1.0
    elif loss_config == KDLossConfig.COMPOUND_KD:
        kd_alpha = max(kd_alpha, 0.1)
    elif loss_config == KDLossConfig.FLEX_KD:
        kd_alpha = max(kd_alpha, 0.1)
        teacher_probs, student_probs = _flex_subspace(teacher_probs, student_probs)

    kd_grad = [(student - teacher) * temperature for student, teacher in zip(student_probs, teacher_probs)]
    ce_grad = [student - target for student, target in zip(_softmax(student_logits), hard_probs)]
    grad = [kd_alpha * kd + (1 - kd_alpha) * ce for kd, ce in zip(kd_grad, ce_grad)]
    loss = kd_alpha * (temperature**2) * _kl_divergence(teacher_probs, student_probs)
    if kd_alpha < 1:
        loss += (1 - kd_alpha) * _cross_entropy(hard_probs, _softmax(student_logits))
    return grad, loss


def _apply_gradient(student: LinearStudent, features: Sequence[float], grad: Sequence[float], learning_rate: float) -> None:
    for class_index, class_grad in enumerate(grad):
        student.bias[class_index] -= learning_rate * class_grad
        for feature_index, value in enumerate(features):
            student.weights[class_index][feature_index] -= learning_rate * class_grad * value


def _softmax(values: Sequence[float]) -> list[float]:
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


def _kl_divergence(target: Sequence[float], predicted: Sequence[float]) -> float:
    return sum(target_value * log(target_value / max(pred_value, 1e-12)) for target_value, pred_value in zip(target, predicted))


def _cross_entropy(target: Sequence[float], predicted: Sequence[float]) -> float:
    return -sum(target_value * log(max(pred_value, 1e-12)) for target_value, pred_value in zip(target, predicted))


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ranked = sorted(values)
    index = min(len(ranked) - 1, max(0, int(round((len(ranked) - 1) * percentile))))
    return round(ranked[index], 6)


def _flex_subspace(
    teacher_probs: Sequence[float],
    student_probs: Sequence[float],
) -> tuple[list[float], list[float]]:
    size = min(len(teacher_probs), len(student_probs))
    ranked = sorted(range(len(teacher_probs)), key=lambda index: teacher_probs[index], reverse=True)[:size]
    teacher = [teacher_probs[index] for index in ranked]
    student = [student_probs[index] for index in ranked]
    teacher_total = sum(teacher)
    student_total = sum(student)
    return [value / teacher_total for value in teacher], [value / student_total for value in student]


def _accuracy(student: LinearStudent, examples: Sequence[DistillationExample]) -> float:
    correct = 0
    for example in examples:
        logits = student.logits(example.features)
        prediction = max(range(len(logits)), key=lambda index: logits[index])
        correct += int(prediction == example.label)
    return correct / len(examples)
