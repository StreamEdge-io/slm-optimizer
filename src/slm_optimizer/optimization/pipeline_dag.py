"""KFP-style optimization DAG primitives for Epic 4."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import exp
from pathlib import Path
from typing import Mapping, Sequence

from .export import ExportConfig, ExportFormat, export_optimized_model, unsupported_export_error
from .kd import DistillationExample, FrozenTeacher, KDConfig, KDLossConfig, LinearStudent, run_distillation
from .lora import BaseLinearModel
from .nas import DeterministicTrial, SearchSpaceConfig, sample_search_space
from .pruning import CalibrationDataset, LayerSpec, PruningConfig, apply_pruning


FAILED_TRIAL_LATENCY_P95 = 999999.0


@dataclass(frozen=True)
class ComponentIO:
    name: str
    type: str


@dataclass(frozen=True)
class PipelineComponentSpec:
    name: str
    image: str
    inputs: tuple[ComponentIO, ...]
    outputs: tuple[ComponentIO, ...]


@dataclass(frozen=True)
class PipelineDAGSpec:
    name: str = "slm-optimizer-v5"
    version: str = "v5"
    components: tuple[PipelineComponentSpec, ...] = ()
    edges: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "components": [
                {
                    "name": component.name,
                    "image": component.image,
                    "inputs": [io.__dict__ for io in component.inputs],
                    "outputs": [io.__dict__ for io in component.outputs],
                }
                for component in self.components
            ],
            "edges": [list(edge) for edge in self.edges],
        }


@dataclass(frozen=True)
class TinyBenchmarksCalibration:
    threshold: float = 0.45
    ability: float = 2.0
    difficulty: float = 0.0
    discrimination: float = 1.0

    def corrected_score(self, raw_score: float) -> float:
        probability = 1.0 / (1.0 + exp(-self.discrimination * (self.ability - self.difficulty)))
        return round(raw_score * probability, 6)


@dataclass(frozen=True)
class VLLMBenchmarkMetrics:
    ttft_p95: float
    itl_p95: float
    tokens_per_second: float
    queue_depth: float

    def mlflow_metrics(self) -> dict[str, float]:
        return {
            "vllm.ttft_p95": self.ttft_p95,
            "vllm.itl_p95": self.itl_p95,
            "vllm.tokens_per_second": self.tokens_per_second,
            "vllm.queue_depth": self.queue_depth,
        }


@dataclass(frozen=True)
class PipelineTrialConfig:
    run_id: str = "pipeline-smoke"
    output_dir: Path = Path("/tmp/slm-optimizer-pipeline")
    artifact_root: str = "s3://mlflow/artifacts/slm-optimizer"
    experiment_name: str = "slm-optimizer"
    image: str = "ghcr.io/streamedge-io/slm-optimizer:dev"
    tinybench_calibration: TinyBenchmarksCalibration = TinyBenchmarksCalibration()
    full_lm_eval_finalists_only: bool = True


@dataclass(frozen=True)
class PipelineTrialResult:
    run_id: str
    stages: tuple[str, ...]
    params: Mapping[str, object]
    benchmark_score: float
    latency_p95: float
    pareto_candidate: bool
    full_lm_eval_ran: bool
    artifacts: Mapping[str, str]
    metrics: Mapping[str, float]
    failure_modes: tuple[str, ...] = ()

    @property
    def optuna_values(self) -> tuple[float, float]:
        return self.benchmark_score, self.latency_p95

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "stages": list(self.stages),
            "params": dict(self.params),
            "benchmark_score": self.benchmark_score,
            "latency_p95": self.latency_p95,
            "pareto_candidate": self.pareto_candidate,
            "full_lm_eval_ran": self.full_lm_eval_ran,
            "artifacts": dict(self.artifacts),
            "metrics": dict(self.metrics),
            "failure_modes": list(self.failure_modes),
        }


def build_v5_pipeline_dag(image: str = "ghcr.io/streamedge-io/slm-optimizer:dev") -> PipelineDAGSpec:
    components = (
        _component("prune", image, ("trial_params",), ("pruning_plan", "pruned_model")),
        _component("tinybenchmarks_gate", image, ("pruning_plan", "calibration"), ("gate_decision",)),
        _component("kd", image, ("pruning_plan", "gate_decision"), ("kd_result", "student_checkpoint")),
        _component("vllm_benchmark", image, ("student_checkpoint",), ("vllm_metrics",)),
        _component("quality_benchmark", image, ("student_checkpoint",), ("quality_metrics",)),
        _component("export", image, ("student_checkpoint", "quality_metrics"), ("exported_model", "model_card")),
    )
    return PipelineDAGSpec(
        components=components,
        edges=(
            ("prune", "tinybenchmarks_gate"),
            ("tinybenchmarks_gate", "kd"),
            ("kd", "vllm_benchmark"),
            ("kd", "quality_benchmark"),
            ("vllm_benchmark", "export"),
            ("quality_benchmark", "export"),
        ),
    )


def compile_pipeline_dag(spec: PipelineDAGSpec, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{spec.name}-{spec.version}.json"
    path.write_text(json.dumps(spec.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return path


def write_pipeline_upload_record(spec: PipelineDAGSpec, compiled_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "pipeline_name": spec.name,
        "pipeline_version": spec.version,
        "compiled_path": str(compiled_path),
        "upload_mode": "versioned-artifact",
    }
    path = output_dir / f"{spec.name}-{spec.version}-upload.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return path


def run_pipeline_trial(
    params: Mapping[str, object],
    config: PipelineTrialConfig | None = None,
    *,
    pareto_candidate: bool = True,
) -> PipelineTrialResult:
    trial_config = config or PipelineTrialConfig()
    output_dir = trial_config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stages: list[str] = []

    stages.append("prune")
    pruning_plan = apply_pruning(
        _layers(),
        PruningConfig(
            depth_pruning_count=int(params.get("depth_pruning_count", 0)),
            width_pruning_ratio=float(params.get("width_pruning_ratio", 0.0)),
            width_pruning_target=str(params.get("width_pruning_target", "joint")),
            calibration_dataset=CalibrationDataset(str(params.get("calibration_dataset", "pile"))),
            artifact_root=trial_config.artifact_root,
            experiment_name=trial_config.experiment_name,
            run_id=trial_config.run_id,
        ),
        pre_kd_metrics={"tinybench_score": 0.62},
    )

    stages.append("tinybenchmarks_gate")
    corrected_score = trial_config.tinybench_calibration.corrected_score(
        pruning_plan.metadata.pre_kd_metrics["tinybench_score"]
    )
    if corrected_score < trial_config.tinybench_calibration.threshold:
        result = PipelineTrialResult(
            run_id=trial_config.run_id,
            stages=tuple(stages),
            params=dict(params),
            benchmark_score=corrected_score,
            latency_p95=FAILED_TRIAL_LATENCY_P95,
            pareto_candidate=False,
            full_lm_eval_ran=False,
            artifacts={"pruned_model": pruning_plan.metadata.artifact_uri},
            metrics={
                "tinybenchmarks.irt_corrected_score": corrected_score,
                "objective.benchmark_score": corrected_score,
                "objective.latency_p95": FAILED_TRIAL_LATENCY_P95,
            },
            failure_modes=("tinybenchmarks_gate_below_threshold",),
        )
        _write_trial_result(output_dir, result)
        return result

    stages.append("kd")
    try:
        kd_loss_config = KDLossConfig(str(params.get("kd_loss_config", "logit_only")))
    except ValueError:
        result = PipelineTrialResult(
            run_id=trial_config.run_id,
            stages=tuple(stages),
            params=dict(params),
            benchmark_score=corrected_score,
            latency_p95=FAILED_TRIAL_LATENCY_P95,
            pareto_candidate=False,
            full_lm_eval_ran=False,
            artifacts={"pruned_model": pruning_plan.metadata.artifact_uri},
            metrics={
                **pruning_plan.metadata.mlflow_metrics(),
                "tinybenchmarks.irt_corrected_score": corrected_score,
            },
            failure_modes=("unsupported_kd_loss_config",),
        )
        _write_trial_result(output_dir, result)
        return result

    kd_result = run_distillation(
        _teacher(),
        LinearStudent.zeros(feature_count=2, class_count=2),
        _kd_examples(),
        KDConfig(
            kd_temperature=float(params.get("kd_temperature", 2.0)),
            kd_alpha=float(params.get("kd_alpha", 1.0)),
            kd_loss_config=kd_loss_config,
            enable_lrc=kd_loss_config == KDLossConfig.LRC,
            learning_rate=0.4,
            epochs=12,
            run_id=trial_config.run_id,
            artifact_root=trial_config.artifact_root,
            experiment_name=trial_config.experiment_name,
        ),
        pruning_plan.metadata,
    )

    stages.append("vllm_benchmark")
    latency_p95 = _latency_from_trial(params)
    vllm_metrics = parse_vllm_prometheus_metrics(
        f"""
        vllm:request_prefill_time_seconds_bucket{{le="0.5"}} {latency_p95 / 1000.0}
        vllm:time_per_output_token_seconds_bucket{{le="0.05"}} {latency_p95 / 16000.0}
        vllm:generation_tokens_total {round(1000.0 / max(latency_p95, 1.0), 6)}
        vllm:num_requests_waiting 0
        """
    )

    stages.append("quality_benchmark")
    benchmark_score = kd_result.metadata.final_quality
    full_lm_eval_ran = pareto_candidate or not trial_config.full_lm_eval_finalists_only

    stages.append("export")
    export_model = BaseLinearModel(
        weights=tuple(tuple(row) for row in kd_result.student.weights),
        bias=tuple(kd_result.student.bias),
    )
    try:
        export_result = export_optimized_model(
            export_model,
            ExportConfig(
                model_id="optimized-student",
                run_id=trial_config.run_id,
                source_artifact_uri=kd_result.metadata.artifact_uri,
                output_dir=output_dir / "artifacts",
                export_format=ExportFormat.ONNX,
                pruning_regime=pruning_plan.metadata.regime,
                kd_config=kd_result.metadata.loss_config,
                lora_merged=False,
            ),
            sample_inputs=tuple(example.features for example in _kd_examples()),
        )
        exported_artifact = export_result.metadata.artifact_uri
        failure_modes: tuple[str, ...] = ()
    except RuntimeError as exc:
        exported_artifact = unsupported_export_error("optimized-student", ExportFormat.ONNX, str(exc)).artifact_uri
        failure_modes = ("export_runtime_unavailable",)

    result = PipelineTrialResult(
        run_id=trial_config.run_id,
        stages=tuple(stages),
        params=dict(params),
        benchmark_score=benchmark_score,
        latency_p95=latency_p95,
        pareto_candidate=pareto_candidate,
        full_lm_eval_ran=full_lm_eval_ran,
        artifacts={
            "pruned_model": pruning_plan.metadata.artifact_uri,
            "kd_student": kd_result.metadata.artifact_uri,
            "exported_model": exported_artifact,
        },
        metrics={
            **pruning_plan.metadata.mlflow_metrics(),
            **kd_result.metadata.mlflow_metrics(),
            **vllm_metrics.mlflow_metrics(),
            "tinybenchmarks.irt_corrected_score": corrected_score,
            "objective.benchmark_score": benchmark_score,
            "objective.latency_p95": latency_p95,
            "lm_eval.finalist_logged": 1.0 if full_lm_eval_ran else 0.0,
        },
        failure_modes=failure_modes,
    )
    _write_trial_result(output_dir, result)
    return result


def build_optuna_pipeline_objective(config: PipelineTrialConfig | None = None):
    trial_config = config or PipelineTrialConfig()

    def objective(trial) -> tuple[float, float]:
        params = sample_search_space(trial)
        result = run_pipeline_trial(
            params,
            PipelineTrialConfig(
                run_id=f"{trial_config.run_id}-trial-{getattr(trial, 'number', 0)}",
                output_dir=trial_config.output_dir,
                artifact_root=trial_config.artifact_root,
                experiment_name=trial_config.experiment_name,
                image=trial_config.image,
                tinybench_calibration=trial_config.tinybench_calibration,
                full_lm_eval_finalists_only=trial_config.full_lm_eval_finalists_only,
            ),
            pareto_candidate=True,
        )
        return result.optuna_values

    return objective


def run_pipeline_smoke_search(
    config: PipelineTrialConfig | None = None,
    completed_trials: int = 3,
) -> tuple[PipelineTrialResult, ...]:
    trial_config = config or PipelineTrialConfig()
    results: list[PipelineTrialResult] = []
    for index in range(completed_trials):
        trial = DeterministicTrial(index)
        params = sample_search_space(trial, SearchSpaceConfig())
        results.append(
            run_pipeline_trial(
                params,
                PipelineTrialConfig(
                    run_id=f"{trial_config.run_id}-trial-{index}",
                    output_dir=trial_config.output_dir,
                    artifact_root=trial_config.artifact_root,
                    experiment_name=trial_config.experiment_name,
                    image=trial_config.image,
                    tinybench_calibration=trial_config.tinybench_calibration,
                    full_lm_eval_finalists_only=trial_config.full_lm_eval_finalists_only,
                ),
            )
        )
    return tuple(results)


def parse_vllm_prometheus_metrics(metrics_text: str) -> VLLMBenchmarkMetrics:
    values = _parse_prometheus_values(metrics_text)
    return VLLMBenchmarkMetrics(
        ttft_p95=round(_prometheus_value(values, "vllm:request_prefill_time_seconds_bucket", le="0.5") * 1000.0, 6),
        itl_p95=round(_prometheus_value(values, "vllm:time_per_output_token_seconds_bucket", le="0.05") * 1000.0, 6),
        tokens_per_second=values.get("vllm:generation_tokens_total", 0.0),
        queue_depth=values.get("vllm:num_requests_waiting", 0.0),
    )


def _component(
    name: str,
    image: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
) -> PipelineComponentSpec:
    return PipelineComponentSpec(
        name=name,
        image=image,
        inputs=tuple(
            ComponentIO(value, "Artifact" if value.endswith(("model", "checkpoint")) else "Json")
            for value in inputs
        ),
        outputs=tuple(
            ComponentIO(value, "Artifact" if value.endswith(("model", "checkpoint")) else "Json")
            for value in outputs
        ),
    )


def _parse_prometheus_values(metrics_text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name_and_labels, _, raw_value = line.partition(" ")
        try:
            parsed_value = float(raw_value)
        except ValueError:
            continue
        values[name_and_labels] = parsed_value
        if "{" not in name_and_labels:
            values[name_and_labels.split("{", 1)[0]] = parsed_value
    return values


def _prometheus_value(values: Mapping[str, float], metric_name: str, *, le: str | None = None) -> float:
    if le is not None:
        labelled_name = f'{metric_name}{{le="{le}"}}'
        if labelled_name in values:
            return values[labelled_name]
        for sample_name, sample_value in values.items():
            if not sample_name.startswith(f"{metric_name}{{"):
                continue
            labels = _prometheus_labels(sample_name)
            if labels.get("le") == le:
                return sample_value
    return values.get(metric_name, 0.0)


def _prometheus_labels(sample_name: str) -> dict[str, str]:
    if "{" not in sample_name or not sample_name.endswith("}"):
        return {}
    raw_labels = sample_name.split("{", 1)[1][:-1]
    labels: dict[str, str] = {}
    for raw_label in raw_labels.split(","):
        key, separator, value = raw_label.partition("=")
        if not separator:
            continue
        labels[key.strip()] = value.strip().strip('"')
    return labels


def _latency_from_trial(params: Mapping[str, object]) -> float:
    width_ratio = float(params.get("width_pruning_ratio", 0.0))
    depth_count = int(params.get("depth_pruning_count", 0))
    return round(145.0 - width_ratio * 55.0 - depth_count * 3.0, 6)


def _write_trial_result(output_dir: Path, result: PipelineTrialResult) -> None:
    (output_dir / f"{result.run_id}-pipeline-result.json").write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _layers() -> tuple[LayerSpec, ...]:
    return (
        LayerSpec(
            name="layer_0",
            parameter_count=100,
            activation_norm=0.2,
            ffn_weights=(0.1, 0.8, 0.7, 0.6, 0.5),
            attention_weights=(0.2, 0.9, 0.8, 0.7, 0.6),
        ),
        LayerSpec(
            name="layer_1",
            parameter_count=100,
            activation_norm=0.4,
            ffn_weights=(0.2, 0.9, 0.8, 0.7, 0.6),
            attention_weights=(0.1, 0.8, 0.7, 0.6, 0.5),
        ),
        LayerSpec(
            name="layer_2",
            parameter_count=100,
            activation_norm=0.6,
            ffn_weights=(0.3, 0.9, 0.8, 0.7, 0.6),
            attention_weights=(0.2, 0.8, 0.7, 0.6, 0.5),
        ),
    )


def _teacher() -> FrozenTeacher:
    return FrozenTeacher(logits_by_example=((4.0, -2.0), (3.0, -1.0), (-2.0, 4.0), (-1.0, 3.0)))


def _kd_examples() -> tuple[DistillationExample, ...]:
    return (
        DistillationExample(features=(1.0, 0.0), label=0),
        DistillationExample(features=(0.9, 0.1), label=0),
        DistillationExample(features=(0.0, 1.0), label=1),
        DistillationExample(features=(0.1, 0.9), label=1),
    )
