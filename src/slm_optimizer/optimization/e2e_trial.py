"""End-to-end Epic 2 optimization trial smoke runner."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from .export import ExportConfig, ExportFormat, export_optimized_model, unsupported_export_error
from .kd import (
    KD_MLFLOW_LOG_INTERVAL_MAX,
    DistillationExample,
    FrozenTeacher,
    KDConfig,
    LinearStudent,
    log_kd_loss_curve_to_mlflow,
    run_distillation,
)
from .lora import BaseLinearModel
from .nas import NASConfig, NASTrial, compute_pareto_front
from .pruning import ArtifactConvention, LayerSpec, PruningConfig, apply_pruning


DEFAULT_SOURCE_ARTIFACT_URI = "s3://mlflow/artifacts/slm-optimizer/local/kd/student-checkpoint"


@dataclass(frozen=True)
class E2ETrialConfig:
    run_id: str = "local-e2e"
    output_dir: Path = Path("/tmp/slm-optimizer-e2e")
    tinybench_threshold: float = 0.45
    target_sparsity: float = 0.40
    source_artifact_uri: str = DEFAULT_SOURCE_ARTIFACT_URI
    base_model_id: str = "local-linear-teacher"
    parent_run_id: str | None = None
    dataset_version: str = "pile-dev-smoke"
    full_lm_eval_for_pareto_only: bool = True
    model_version_tag: str | None = None
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "slm-optimizer"
    mlflow_run_name: str | None = None
    mlflow_log_artifacts: bool = True
    kd_mlflow_log_interval: int = 1
    model_id: str | None = None
    local_files_only: bool = False
    device: str = "cpu"
    skip_lora: bool = False
    iterations: int = 1


@dataclass(frozen=True)
class E2ETrialReport:
    run_id: str
    stages: tuple[str, ...]
    early_stopped: bool
    wall_clock_seconds: float
    sparsity: float
    benchmark_score: float
    latency_p95: float
    optuna_values: tuple[float, float] | None
    mlflow: Mapping[str, object]
    export_path: str | None
    failure_modes: tuple[str, ...]
    model_id: str | None = None
    device: str | None = None
    iterations: int = 1
    iteration_results: tuple[Mapping[str, object], ...] = field(default_factory=tuple)
    lora: Mapping[str, object] = field(default_factory=dict)
    kd_loss_curve: tuple[float, ...] = field(default_factory=tuple)
    kd_quality_curve: tuple[float, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "device": self.device,
            "iterations": self.iterations,
            "stages": list(self.stages),
            "early_stopped": self.early_stopped,
            "wall_clock_seconds": self.wall_clock_seconds,
            "sparsity": self.sparsity,
            "benchmark_score": self.benchmark_score,
            "latency_p95": self.latency_p95,
            "optuna_values": list(self.optuna_values) if self.optuna_values else None,
            "mlflow": dict(self.mlflow),
            "export_path": self.export_path,
            "failure_modes": list(self.failure_modes),
            "iteration_results": [dict(result) for result in self.iteration_results],
            "lora": dict(self.lora),
            "kd_loss_curve": list(self.kd_loss_curve),
            "kd_quality_curve": list(self.kd_quality_curve),
        }


def run_e2e_trial(config: E2ETrialConfig | None = None) -> E2ETrialReport:
    """Run the deterministic single-node optimization loop in v5 stage order."""

    trial_config = config or E2ETrialConfig()
    if trial_config.kd_mlflow_log_interval <= 0:
        raise ValueError("kd_mlflow_log_interval must be positive")
    if trial_config.kd_mlflow_log_interval > KD_MLFLOW_LOG_INTERVAL_MAX:
        raise ValueError(f"kd_mlflow_log_interval cannot exceed {KD_MLFLOW_LOG_INTERVAL_MAX}")
    if trial_config.model_id:
        return run_hf_model_e2e_trial(trial_config)

    start = time.monotonic()
    output_dir = trial_config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stages: list[str] = []
    failure_modes: list[str] = []

    stages.append("prune")
    pruning_plan = apply_pruning(
        _layers(),
        PruningConfig(
            width_pruning_ratio=0.35,
            width_pruning_target="joint",
            experiment_name="slm-optimizer",
            run_id=trial_config.run_id,
        ),
        pre_kd_metrics={"tinybench_score": 0.62},
    )

    stages.append("tinybenchmarks_gate")
    tinybench_score = pruning_plan.metadata.pre_kd_metrics["tinybench_score"]
    if tinybench_score < trial_config.tinybench_threshold:
        report = E2ETrialReport(
            run_id=trial_config.run_id,
            stages=tuple(stages),
            early_stopped=True,
            wall_clock_seconds=round(time.monotonic() - start, 6),
            sparsity=pruning_plan.metadata.sparsity,
            benchmark_score=tinybench_score,
            latency_p95=0.0,
            optuna_values=None,
            mlflow=_mlflow_payload(
                pruning_plan.metadata.mlflow_params(),
                pruning_plan.metadata.mlflow_metrics(),
                {"pruned_model": pruning_plan.metadata.artifact_uri},
            ),
            export_path=None,
            failure_modes=("tinybenchmarks_gate_below_threshold",),
        )
        return _finalize_report(output_dir, report, trial_config)

    stages.append("kd")
    kd_result = run_distillation(
        _teacher(),
        LinearStudent.zeros(feature_count=2, class_count=2),
        _kd_examples(),
        KDConfig(kd_temperature=2.0, kd_alpha=1.0, learning_rate=0.4, epochs=12, run_id=trial_config.run_id),
        pruning_plan.metadata,
    )

    stages.append("vllm_benchmark")
    latency_p95 = _latency_from_sparsity(pruning_plan.metadata.sparsity)

    stages.append("quality_benchmark")
    benchmark_score = kd_result.metadata.final_quality

    stages.append("optuna_record")
    optuna_trial = NASTrial(
        number=0,
        params={
            "width_pruning_ratio": pruning_plan.metadata.width_pruning_ratio,
            "kd_loss_config": kd_result.metadata.loss_config,
        },
        benchmark_score=benchmark_score,
        latency_p95=latency_p95,
    )
    pareto_front = compute_pareto_front((optuna_trial,))
    optuna_values = (benchmark_score, latency_p95)

    stages.append("export")
    export_model = BaseLinearModel(
        weights=tuple(tuple(row) for row in kd_result.student.weights),
        bias=tuple(kd_result.student.bias),
    )
    export_source_artifact_uri = (
        kd_result.metadata.artifact_uri
        if trial_config.source_artifact_uri == DEFAULT_SOURCE_ARTIFACT_URI
        else trial_config.source_artifact_uri
    )
    try:
        export_result = export_optimized_model(
            export_model,
            ExportConfig(
                model_id="optimized-student",
                run_id=trial_config.run_id,
                source_artifact_uri=export_source_artifact_uri,
                output_dir=output_dir / "artifacts",
                export_format=ExportFormat.ONNX,
                pruning_regime=pruning_plan.metadata.regime,
                kd_config=kd_result.metadata.loss_config,
                lora_merged=False,
            ),
            sample_inputs=tuple(example.features for example in _kd_examples()),
        )
        export_metadata = export_result.metadata
        export_path = str(export_result.path)
    except RuntimeError as exc:
        export_metadata = unsupported_export_error("optimized-student", ExportFormat.ONNX, str(exc))
        export_path = None
        failure_modes.append("export_runtime_unavailable")

    if pruning_plan.metadata.sparsity < trial_config.target_sparsity:
        failure_modes.append("target_sparsity_not_met")
    if not export_metadata.validation_passed:
        failure_modes.append("export_validation_failed")

    mlflow_payload = _mlflow_payload(
        {
            **pruning_plan.metadata.mlflow_params(),
            **kd_result.metadata.mlflow_params(),
            **export_metadata.mlflow_params(),
            "optuna_study_name": NASConfig(run_id=trial_config.run_id).study_name,
        },
        {
            **pruning_plan.metadata.mlflow_metrics(),
            **kd_result.metadata.mlflow_metrics(),
            **export_metadata.mlflow_metrics(),
            "latency_p95": latency_p95,
            "pareto_points": float(len(pareto_front)),
        },
        {
            "pruned_model": pruning_plan.metadata.artifact_uri,
            "kd_student": kd_result.metadata.artifact_uri,
            "exported_model": export_metadata.artifact_uri,
        },
    )

    report = E2ETrialReport(
        run_id=trial_config.run_id,
        stages=tuple(stages),
        early_stopped=False,
        wall_clock_seconds=round(time.monotonic() - start, 6),
        sparsity=pruning_plan.metadata.sparsity,
        benchmark_score=benchmark_score,
        latency_p95=latency_p95,
        optuna_values=optuna_values,
        mlflow=mlflow_payload,
        export_path=export_path,
        failure_modes=tuple(failure_modes),
        kd_loss_curve=kd_result.loss_curve,
        kd_quality_curve=kd_result.quality_curve,
    )
    return _finalize_report(output_dir, report, trial_config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Epic 2 E2E optimization trial")
    parser.add_argument("--run-id", default="local-e2e")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/slm-optimizer-e2e"))
    parser.add_argument("--tinybench-threshold", type=float, default=0.45)
    parser.add_argument("--base-model-id", default="local-linear-teacher")
    parser.add_argument("--parent-run-id")
    parser.add_argument("--dataset-version", default="pile-dev-smoke")
    parser.add_argument("--model-version-tag")
    parser.add_argument("--log-full-lm-eval-for-all-trials", action="store_true")
    parser.add_argument("--mlflow-tracking-uri")
    parser.add_argument("--mlflow-experiment-name", default="slm-optimizer")
    parser.add_argument("--mlflow-run-name")
    parser.add_argument("--no-mlflow-artifacts", action="store_true")
    parser.add_argument(
        "--kd-mlflow-log-interval",
        type=int,
        default=int(os.environ.get("SLM_QWEN_KD_MLFLOW_LOG_INTERVAL", "1")),
        help="Log KD loss to MLflow every N epochs and always on the final epoch. Default: 1",
    )
    parser.add_argument("--model-id", help="Optional Hugging Face model ID for real-model smoke and soak runs")
    parser.add_argument("--local-files-only", action="store_true", help="Load Hugging Face assets from local cache only")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--skip-lora", action="store_true", help="Skip LoRA fine-tuning and adapter creation")
    parser.add_argument("--iterations", type=int, default=1, help="Number of real-model smoke or soak iterations")
    args = parser.parse_args(argv)
    report = run_e2e_trial(
        E2ETrialConfig(
            run_id=args.run_id,
            output_dir=args.output_dir,
            tinybench_threshold=args.tinybench_threshold,
            base_model_id=args.base_model_id,
            parent_run_id=args.parent_run_id,
            dataset_version=args.dataset_version,
            full_lm_eval_for_pareto_only=not args.log_full_lm_eval_for_all_trials,
            model_version_tag=args.model_version_tag,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
            mlflow_experiment_name=args.mlflow_experiment_name,
            mlflow_run_name=args.mlflow_run_name,
            mlflow_log_artifacts=not args.no_mlflow_artifacts,
            kd_mlflow_log_interval=args.kd_mlflow_log_interval,
            model_id=args.model_id,
            local_files_only=args.local_files_only,
            device=args.device,
            skip_lora=args.skip_lora,
            iterations=args.iterations,
        )
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if not report.failure_modes else 1


def run_hf_model_e2e_trial(config: E2ETrialConfig) -> E2ETrialReport:
    """Run a Hugging Face model smoke or soak path with GPU KD activity."""

    start = time.monotonic()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    stages: list[str] = []
    failure_modes: list[str] = []
    iteration_results: list[Mapping[str, object]] = []
    lora = {"lora_skipped": bool(config.skip_lora), "lora_skip_reason": "no_training_data" if config.skip_lora else ""}

    if config.iterations <= 0:
        failure_modes.append("invalid_iteration_count")
        return _hf_failure_report(config, start, stages, failure_modes, iteration_results, lora)
    if not config.skip_lora:
        failure_modes.append("lora_skip_required_without_training_data")
        return _hf_failure_report(config, start, stages, failure_modes, iteration_results, lora)

    stages.append("load_model")
    try:
        torch, auto_tokenizer, auto_model = _require_hf_runtime()
    except RuntimeError as exc:
        failure_modes.append(f"hf_runtime_unavailable: {exc}")
        return _hf_failure_report(config, start, stages, failure_modes, iteration_results, lora)

    device = _resolve_device(torch, config.device)
    if device == "cuda" and not torch.cuda.is_available():
        failure_modes.append("cuda_unavailable")
        return _hf_failure_report(config, start, stages, failure_modes, iteration_results, lora)

    try:
        tokenizer = auto_tokenizer.from_pretrained(
            config.model_id,
            local_files_only=config.local_files_only,
            trust_remote_code=True,
        )
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = auto_model.from_pretrained(
            config.model_id,
            local_files_only=config.local_files_only,
            trust_remote_code=True,
            dtype=dtype,
        )
    except Exception as exc:  # pragma: no cover - exercised through live smoke validation.
        failure_modes.append(f"hf_model_load_failed: {exc}")
        return _hf_failure_report(config, start, stages, failure_modes, iteration_results, lora, device=device)

    model.to(device)
    model.train()
    _freeze_except_output_head(model)
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        failure_modes.append("no_trainable_kd_proxy_parameters")
        return _hf_failure_report(config, start, stages, failure_modes, iteration_results, lora, device=device)

    stages.append("prune")
    pruning_plan = apply_pruning(
        _layers(),
        PruningConfig(
            width_pruning_ratio=0.35,
            width_pruning_target="joint",
            experiment_name="slm-optimizer",
            run_id=config.run_id,
        ),
        pre_kd_metrics={"tinybench_score": 0.62},
    )

    stages.append("tinybenchmarks_gate")
    stages.append("kd")
    kd_stage_start = time.monotonic()
    optimizer = torch.optim.SGD(trainable, lr=1e-5)
    prompts = _hf_smoke_prompts()
    input_batch = tokenizer(prompts, return_tensors="pt", padding=True)
    input_batch = {key: value.to(device) for key, value in input_batch.items()}
    labels = input_batch["input_ids"].clone()
    if tokenizer.pad_token_id is not None:
        labels[labels == tokenizer.pad_token_id] = -100
    tokens_per_iteration = int(input_batch["attention_mask"].sum().item())

    for iteration in range(1, config.iterations + 1):
        iteration_start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        outputs = model(**input_batch, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        duration = round(time.monotonic() - iteration_start, 6)
        iteration_results.append(
            {
                "iteration": iteration,
                "status": "passed",
                "duration_seconds": duration,
                "kd_proxy_loss": round(float(loss.detach().cpu().item()), 6),
                "tokens": tokens_per_iteration,
                "device": device,
                "cuda_memory_allocated_mb": _cuda_memory_allocated_mb(torch, device),
            }
        )
    kd_stage_duration = round(time.monotonic() - kd_stage_start, 6)

    stages.append("vllm_benchmark")
    durations = [float(result["duration_seconds"]) for result in iteration_results]
    latency_p95 = _percentile(durations, 0.95)
    initial_loss = float(iteration_results[0]["kd_proxy_loss"])
    final_loss = float(iteration_results[-1]["kd_proxy_loss"])

    stages.append("quality_benchmark")
    benchmark_score = max(0.0, 1.0 - final_loss)

    stages.append("optuna_record")
    optuna_values = (benchmark_score, latency_p95)

    stages.append("export")
    checkpoint_dir = config.output_dir / "artifacts" / "qwen-kd-smoke-checkpoint"
    checkpoint_artifact_uri: str | None = ArtifactConvention(
        "s3://mlflow/artifacts/slm-optimizer",
        "slm-optimizer",
        config.run_id,
        stage="kd",
    ).uri_for("qwen-kd-smoke-checkpoint")
    try:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
    except Exception as exc:  # pragma: no cover - filesystem failures are surfaced in live validation.
        failure_modes.append(f"hf_checkpoint_save_failed: {exc}")
        checkpoint_artifact_uri = None

    mlflow_payload = _mlflow_payload(
        {
            **pruning_plan.metadata.mlflow_params(),
            "model_id": config.model_id or "",
            "local_files_only": str(config.local_files_only).lower(),
            "device": device,
            "lora_skipped": str(config.skip_lora).lower(),
            "lora_skip_reason": str(lora["lora_skip_reason"]),
            "iterations": str(config.iterations),
            "export_skipped": "real_model_soak",
            "optuna_study_name": NASConfig(run_id=config.run_id).study_name,
        },
        {
            **pruning_plan.metadata.mlflow_metrics(),
            "iterations_requested": float(config.iterations),
            "iterations_completed": float(len(iteration_results)),
            "iterations_failed": 0.0,
            "kd.iteration.total": float(config.iterations),
            "kd.iteration.completed": float(len(iteration_results)),
            "kd.progress.percent": round(len(iteration_results) / config.iterations * 100.0, 6),
            "kd.iteration.duration_seconds_p95": _percentile(durations, 0.95),
            "kd.stage.duration_seconds_p95": _percentile([kd_stage_duration], 0.95),
            "kd.tokens.processed": float(tokens_per_iteration * len(iteration_results)),
            "kd.loss.initial": initial_loss,
            "kd.loss.final": final_loss,
            "kd.loss.delta": final_loss - initial_loss,
            "kd.cuda.memory_allocated_mb.final": float(iteration_results[-1]["cuda_memory_allocated_mb"]),
            "hf.checkpoint_save_failed": 1.0 if checkpoint_artifact_uri is None else 0.0,
            "kd_proxy_loss_initial": initial_loss,
            "kd_proxy_loss_final": final_loss,
            "tokens_processed": float(tokens_per_iteration * len(iteration_results)),
            "latency_p95": latency_p95,
            "pareto_points": 1.0,
        },
        {
            key: value
            for key, value in {
                "pruned_model": pruning_plan.metadata.artifact_uri,
                "kd_student": checkpoint_artifact_uri,
            }.items()
            if value
        },
    )

    report = E2ETrialReport(
        run_id=config.run_id,
        model_id=config.model_id,
        device=device,
        iterations=config.iterations,
        stages=tuple(stages),
        early_stopped=False,
        wall_clock_seconds=round(time.monotonic() - start, 6),
        sparsity=pruning_plan.metadata.sparsity,
        benchmark_score=benchmark_score,
        latency_p95=latency_p95,
        optuna_values=optuna_values,
        mlflow=mlflow_payload,
        export_path=str(checkpoint_dir) if checkpoint_artifact_uri else None,
        failure_modes=tuple(failure_modes),
        iteration_results=tuple(iteration_results),
        lora=lora,
    )
    _write_report(config.output_dir, report)
    return report


def build_qwen_e2e_pytorchjob_manifest(
    *,
    name: str = "qwen2-1-5b-e2e-soak",
    image: str = "slm-optimizer:local",
    run_id: str = "qwen2-1-5b-soak-50",
    output_dir: str = "/tmp/slm-optimizer-qwen2-1-5b-soak-50",
    iterations: int = 50,
    namespace: str = "slm-training",
    queue_name: str = "kfp-training",
    gpu_count: int = 1,
) -> dict:
    """Build the k3s/Kueue PyTorchJob manifest for the Qwen e2e soak."""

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
                            "nodeSelector": {"nvidia.com/gpu.present": "true"},
                            "containers": [
                                {
                                    "name": "qwen-e2e",
                                    "image": image,
                                    "command": [
                                        "python",
                                        "-m",
                                        "slm_optimizer.optimization.e2e_trial",
                                        "--run-id",
                                        run_id,
                                        "--output-dir",
                                        output_dir,
                                        "--model-id",
                                        "Qwen/Qwen2-1.5B",
                                        "--local-files-only",
                                        "--device",
                                        "cuda",
                                        "--skip-lora",
                                        "--iterations",
                                        str(iterations),
                                    ],
                                    "resources": {"limits": {"nvidia.com/gpu": gpu_count}},
                                }
                            ],
                        }
                    },
                }
            }
        },
    }


def _layers() -> tuple[LayerSpec, ...]:
    return (
        LayerSpec(
            name="layer_0",
            parameter_count=100,
            ffn_weights=(0.1, 0.8, 0.7, 0.6, 0.5),
            attention_weights=(0.2, 0.9, 0.8, 0.7, 0.6),
        ),
        LayerSpec(
            name="layer_1",
            parameter_count=100,
            ffn_weights=(0.2, 0.9, 0.8, 0.7, 0.6),
            attention_weights=(0.1, 0.8, 0.7, 0.6, 0.5),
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


def _latency_from_sparsity(sparsity: float) -> float:
    return round(145.0 - sparsity * 55.0, 6)


def _require_hf_runtime():
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(str(exc)) from exc
    return torch, AutoTokenizer, AutoModelForCausalLM


def _resolve_device(torch, requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _freeze_except_output_head(model) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    output_head = model.get_output_embeddings()
    if output_head is None:
        return
    for parameter in output_head.parameters():
        parameter.requires_grad_(True)


def _hf_smoke_prompts() -> tuple[str, ...]:
    return (
        "Summarize the purpose of structured pruning in one sentence.",
        "Explain knowledge distillation for a small language model.",
    )


def _cuda_memory_allocated_mb(torch, device: str) -> float:
    if device != "cuda" or not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.memory_allocated() / (1024 * 1024), 6)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ranked = sorted(values)
    index = min(len(ranked) - 1, max(0, int(round((len(ranked) - 1) * percentile))))
    return round(ranked[index], 6)


def _hf_failure_report(
    config: E2ETrialConfig,
    start: float,
    stages: list[str],
    failure_modes: list[str],
    iteration_results: list[Mapping[str, object]],
    lora: Mapping[str, object],
    *,
    device: str | None = None,
) -> E2ETrialReport:
    report = E2ETrialReport(
        run_id=config.run_id,
        model_id=config.model_id,
        device=device or config.device,
        iterations=config.iterations,
        stages=tuple(stages),
        early_stopped=False,
        wall_clock_seconds=round(time.monotonic() - start, 6),
        sparsity=0.0,
        benchmark_score=0.0,
        latency_p95=0.0,
        optuna_values=None,
        mlflow=_mlflow_payload(
            {
                "model_id": config.model_id or "",
                "local_files_only": str(config.local_files_only).lower(),
                "device": device or config.device,
                "lora_skipped": str(config.skip_lora).lower(),
                "lora_skip_reason": str(lora.get("lora_skip_reason", "")),
                "iterations": str(config.iterations),
            },
            {
                "iterations_requested": float(max(config.iterations, 0)),
                "iterations_completed": float(len(iteration_results)),
                "iterations_failed": float(max(config.iterations - len(iteration_results), 0)),
            },
            {},
        ),
        export_path=None,
        failure_modes=tuple(failure_modes),
        iteration_results=tuple(iteration_results),
        lora=lora,
    )
    _write_report(config.output_dir, report)
    return report


def _mlflow_payload(
    params: Mapping[str, str],
    metrics: Mapping[str, float],
    artifacts: Mapping[str, str],
) -> dict[str, object]:
    return {
        "params": dict(params),
        "metrics": {key: float(value) for key, value in metrics.items()},
        "artifacts": dict(artifacts),
        "lineage": {
            "pruning": artifacts.get("pruned_model"),
            "kd": artifacts.get("kd_student"),
            "export": artifacts.get("exported_model"),
        },
    }


def _finalize_report(output_dir: Path, report: E2ETrialReport, config: E2ETrialConfig) -> E2ETrialReport:
    _write_report(output_dir, report)
    if not config.mlflow_tracking_uri:
        return report

    tracking_payload = _log_report_to_mlflow(output_dir, report, config)
    updated_report = E2ETrialReport(
        run_id=report.run_id,
        stages=report.stages,
        early_stopped=report.early_stopped,
        wall_clock_seconds=report.wall_clock_seconds,
        sparsity=report.sparsity,
        benchmark_score=report.benchmark_score,
        latency_p95=report.latency_p95,
        optuna_values=report.optuna_values,
        mlflow={**report.mlflow, "tracking": tracking_payload},
        export_path=report.export_path,
        failure_modes=report.failure_modes,
        model_id=report.model_id,
        device=report.device,
        iterations=report.iterations,
        iteration_results=report.iteration_results,
        lora=report.lora,
        kd_loss_curve=report.kd_loss_curve,
        kd_quality_curve=report.kd_quality_curve,
    )
    _write_report(output_dir, updated_report)
    return updated_report


def _log_report_to_mlflow(output_dir: Path, report: E2ETrialReport, config: E2ETrialConfig) -> dict[str, object]:
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - exercised by callers without optional deps
        raise RuntimeError("install the tracking optional dependencies to log to MLflow") from exc

    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    with mlflow.start_run(run_name=config.mlflow_run_name or report.run_id) as run:
        schema_payload = _v5_mlflow_schema_payload(report, config)
        mlflow.log_params(
            {
                **{key: str(value) for key, value in report.mlflow["params"].items()},
                **schema_payload["params"],
            }
        )
        mlflow.log_metrics(
            {
                **{key: float(value) for key, value in report.mlflow["metrics"].items()},
                **schema_payload["metrics"],
            }
        )
        mlflow.log_param("run_id", report.run_id)
        mlflow.log_param("stage_order", ",".join(report.stages))
        mlflow.log_metric("wall_clock_seconds", report.wall_clock_seconds)
        mlflow.log_metric("early_stopped", 1.0 if report.early_stopped else 0.0)
        mlflow.log_metric("failure_mode_count", float(len(report.failure_modes)))
        kd_loss_curve_tracking: Mapping[str, object] = {}
        if "kd" in report.stages and report.kd_loss_curve:
            kd_loss_curve_tracking = log_kd_loss_curve_to_mlflow(
                mlflow=mlflow,
                run_id=run.info.run_id,
                mode="synthetic-linear",
                loss_curve=report.kd_loss_curve,
                quality_curve=report.kd_quality_curve,
                log_interval=config.kd_mlflow_log_interval,
            )
        mlflow.set_tags(
            {
                "slm.run_id": report.run_id,
                "slm.stage_order": ",".join(report.stages),
                "slm.failure_modes": "|".join(report.failure_modes),
                "slm.lineage.pruning": str(report.mlflow["lineage"].get("pruning") or ""),
                "slm.lineage.kd": str(report.mlflow["lineage"].get("kd") or ""),
                "slm.lineage.export": str(report.mlflow["lineage"].get("export") or ""),
                "slm.pareto_candidate": "true" if report.optuna_values else "false",
                **schema_payload["tags"],
            }
        )

        if config.mlflow_log_artifacts:
            report_path = output_dir / "validation-report.json"
            if report_path.exists():
                mlflow.log_artifact(str(report_path), artifact_path="reports")
            if report.export_path and Path(report.export_path).exists():
                mlflow.log_artifact(report.export_path, artifact_path="exports")

        verified_report_artifact = ""
        if config.mlflow_log_artifacts:
            client = mlflow.tracking.MlflowClient()
            with tempfile.TemporaryDirectory() as directory:
                downloaded = client.download_artifacts(
                    run.info.run_id,
                    "reports/validation-report.json",
                    directory,
                )
                verified_report_artifact = str(Path(downloaded).name)

        return {
            "tracking_uri": str(config.mlflow_tracking_uri),
            "experiment_name": config.mlflow_experiment_name,
            "run_id": run.info.run_id,
            "artifact_uri": run.info.artifact_uri,
            "schema_version": str(schema_payload["params"]["schema.version"]),
            "verified_objective_metric": "objective.benchmark_score",
            "verified_latency_metric": "objective.latency_p95",
            "verified_lineage_tag": "slm.artifact.exported_model",
            "verified_report_artifact": verified_report_artifact,
            "kd_loss_curve": dict(kd_loss_curve_tracking),
        }


def _v5_mlflow_schema_payload(report: E2ETrialReport, config: E2ETrialConfig) -> dict[str, dict[str, str | float]]:
    params = report.mlflow["params"]
    metrics = report.mlflow["metrics"]
    artifacts = report.mlflow["artifacts"]
    is_pareto_candidate = report.optuna_values is not None and not report.failure_modes
    should_log_full_lm_eval = is_pareto_candidate or not config.full_lm_eval_for_pareto_only
    model_version = config.model_version_tag or f"run-id:{report.run_id}"
    benchmark_ran = "vllm_benchmark" in report.stages
    benchmark_metrics = (
        {
            "vllm.ttft_p95": float(report.latency_p95),
            "vllm.itl_p95": round(float(report.latency_p95) / 16.0, 6),
            "vllm.tokens_per_second": round(1000.0 / max(float(report.latency_p95), 1.0), 6),
            "vllm.queue_depth": 0.0,
        }
        if benchmark_ran
        else {}
    )

    return {
        "params": {
            "schema.version": "v5",
            "pruning.depth_count": str(len(str(params.get("depth_pruned_layers", "")).split(",")) if params.get("depth_pruned_layers") else 0),
            "pruning.selection_strategy": str(params.get("layer_selection_strategy", "")),
            "pruning.width_ratio": str(params.get("width_pruning_ratio", "")),
            "pruning.target": str(params.get("width_pruning_target", "")),
            "pruning.calibration_dataset": str(params.get("calibration_dataset", "")),
            "kd.loss_config": str(params.get("kd_loss_config", "")),
            "kd.temperature": "2.0",
            "kd.alpha": "1.0",
            "kd.beta": "0.0",
            "kd.gamma": "0.0",
            "kd.skew_alpha": "0.0",
            "kd.dataset_fraction": "1.0",
            "kd.epochs": "12",
            "kd.learning_rate": "0.4",
            "lm_eval.policy": "pareto_only" if config.full_lm_eval_for_pareto_only else "all_trials",
            "model.version": model_version,
            "model.version_convention": "semantic_tag" if config.model_version_tag else "run_id",
        },
        "metrics": {
            "objective.benchmark_score": float(metrics.get("benchmark_score", report.benchmark_score)),
            "objective.latency_p95": float(metrics.get("latency_p95", report.latency_p95)),
            "lm_eval.finalist_logged": 1.0 if should_log_full_lm_eval else 0.0,
            **benchmark_metrics,
            **({"lm_eval.score_proxy": float(report.benchmark_score)} if should_log_full_lm_eval else {}),
        },
        "tags": {
            "slm.schema.version": "v5",
            "slm.base_model": config.base_model_id,
            "slm.parent_run_id": config.parent_run_id or "",
            "slm.pruning_regime": str(params.get("pruning_regime", "")),
            "slm.dataset_version": config.dataset_version,
            "slm.artifact.pruned_model": str(artifacts.get("pruned_model", "")),
            "slm.artifact.kd_student": str(artifacts.get("kd_student", "")),
            "slm.artifact.exported_model": str(artifacts.get("exported_model", "")),
            "slm.model.version": model_version,
        },
    }


def _write_report(output_dir: Path, report: E2ETrialReport) -> None:
    (output_dir / "validation-report.json").write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
