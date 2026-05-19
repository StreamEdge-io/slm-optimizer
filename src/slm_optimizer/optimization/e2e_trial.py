"""End-to-end Epic 2 optimization trial smoke runner."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .export import ExportConfig, ExportFormat, export_optimized_model, unsupported_export_error
from .kd import DistillationExample, FrozenTeacher, KDConfig, LinearStudent, run_distillation
from .lora import BaseLinearModel
from .nas import NASConfig, NASTrial, compute_pareto_front
from .pruning import LayerSpec, PruningConfig, apply_pruning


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

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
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
        }


def run_e2e_trial(config: E2ETrialConfig | None = None) -> E2ETrialReport:
    """Run the deterministic single-node optimization loop in v5 stage order."""

    trial_config = config or E2ETrialConfig()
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
            mlflow=_mlflow_payload(pruning_plan.metadata.mlflow_params(), pruning_plan.metadata.mlflow_metrics(), {}),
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
    )
    return _finalize_report(output_dir, report, trial_config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Epic 2 deterministic E2E optimization trial")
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
        )
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if not report.failure_modes else 1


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
        mlflow.set_tags(
            {
                "slm.run_id": report.run_id,
                "slm.stage_order": ",".join(report.stages),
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
        }


def _v5_mlflow_schema_payload(report: E2ETrialReport, config: E2ETrialConfig) -> dict[str, dict[str, str | float]]:
    params = report.mlflow["params"]
    metrics = report.mlflow["metrics"]
    artifacts = report.mlflow["artifacts"]
    is_pareto_candidate = report.optuna_values is not None and not report.failure_modes
    should_log_full_lm_eval = is_pareto_candidate or not config.full_lm_eval_for_pareto_only
    model_version = config.model_version_tag or f"run-id:{report.run_id}"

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
            "vllm.ttft_p95": float(report.latency_p95),
            "vllm.itl_p95": round(float(report.latency_p95) / 16.0, 6),
            "vllm.tokens_per_second": round(1000.0 / max(float(report.latency_p95), 1.0), 6),
            "vllm.queue_depth": 0.0,
            "lm_eval.finalist_logged": 1.0 if should_log_full_lm_eval else 0.0,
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
