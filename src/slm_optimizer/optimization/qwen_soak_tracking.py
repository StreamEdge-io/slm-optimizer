"""MLflow tracking payloads for Qwen smoke and soak experiments."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class QwenSoakTrackingConfig:
    run_id: str
    output_dir: Path
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "qwen-soak"
    quality_report_path: Path | None = None
    materialization_report_path: Path | None = None
    benchmark_report_path: Path | None = None


@dataclass(frozen=True)
class QwenSoakCandidateRecord:
    candidate_id: str
    params: Mapping[str, str]
    metrics: Mapping[str, float]
    tags: Mapping[str, str]
    artifact_uri: str
    existing_mlflow_run_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "params": dict(self.params),
            "metrics": dict(self.metrics),
            "tags": dict(self.tags),
            "artifact_uri": self.artifact_uri,
            "existing_mlflow_run_id": self.existing_mlflow_run_id,
        }


@dataclass(frozen=True)
class QwenSoakTrackingPayload:
    run_id: str
    mlflow_experiment_name: str
    candidates: tuple[QwenSoakCandidateRecord, ...]
    aggregate_artifact_dir: Path
    aggregate_artifacts: Mapping[str, str]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "qwen-soak-tracking-payload-v1",
            "run_id": self.run_id,
            "mlflow_experiment_name": self.mlflow_experiment_name,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "aggregate_artifact_dir": str(self.aggregate_artifact_dir),
            "aggregate_artifacts": dict(self.aggregate_artifacts),
        }


def build_qwen_soak_tracking_payload(config: QwenSoakTrackingConfig) -> QwenSoakTrackingPayload:
    """Merge Qwen quality/materialization/benchmark reports into candidate MLflow payloads."""

    config.output_dir.mkdir(parents=True, exist_ok=True)
    quality = _load_optional(config.quality_report_path)
    materialization = _load_optional(config.materialization_report_path)
    benchmark = _load_optional(config.benchmark_report_path)
    records = _candidate_records(quality, materialization, benchmark)
    aggregate_dir = config.output_dir / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    artifacts = _write_aggregate_artifacts(aggregate_dir, records, quality, materialization, benchmark)
    payload = QwenSoakTrackingPayload(
        run_id=config.run_id,
        mlflow_experiment_name=config.mlflow_experiment_name,
        candidates=tuple(records),
        aggregate_artifact_dir=aggregate_dir,
        aggregate_artifacts=artifacts,
    )
    (config.output_dir / "qwen-soak-tracking-payload.json").write_text(
        json.dumps(payload.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return payload


def log_qwen_soak_to_mlflow(config: QwenSoakTrackingConfig) -> QwenSoakTrackingPayload:
    """Log one MLflow run per optimized candidate and attach aggregate soak artifacts."""

    payload = build_qwen_soak_tracking_payload(config)
    if not config.mlflow_tracking_uri:
        return payload
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install tracking optional dependencies to log Qwen soak payloads") from exc
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    for candidate in payload.candidates:
        run_kwargs = {"run_name": f"{config.run_id}-{candidate.candidate_id}"}
        if candidate.existing_mlflow_run_id:
            run_kwargs["run_id"] = candidate.existing_mlflow_run_id
        with mlflow.start_run(**run_kwargs):
            mlflow.log_params(dict(candidate.params))
            mlflow.log_metrics(dict(candidate.metrics))
            mlflow.set_tags(dict(candidate.tags))
            mlflow.log_artifacts(str(payload.aggregate_artifact_dir), artifact_path="soak")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Log Qwen soak experiment payloads to MLflow")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mlflow-tracking-uri")
    parser.add_argument("--mlflow-experiment-name", default="qwen-soak")
    parser.add_argument("--quality-report-path", type=Path)
    parser.add_argument("--materialization-report-path", type=Path)
    parser.add_argument("--benchmark-report-path", type=Path)
    args = parser.parse_args(argv)
    payload = log_qwen_soak_to_mlflow(
        QwenSoakTrackingConfig(
            run_id=args.run_id,
            output_dir=args.output_dir,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
            mlflow_experiment_name=args.mlflow_experiment_name,
            quality_report_path=args.quality_report_path,
            materialization_report_path=args.materialization_report_path,
            benchmark_report_path=args.benchmark_report_path,
        )
    )
    print(json.dumps(payload.to_dict(), indent=2, sort_keys=True))
    return 0


def _candidate_records(
    quality: Mapping[str, object],
    materialization: Mapping[str, object],
    benchmark: Mapping[str, object],
) -> list[QwenSoakCandidateRecord]:
    merged: dict[str, dict[str, object]] = {}
    for candidate in quality.get("candidates", ()):
        candidate_id = str(candidate["candidate_id"])
        merged.setdefault(candidate_id, {})["quality"] = candidate
        merged[candidate_id]["base_model_id"] = quality.get("model_id", "")
        merged[candidate_id]["quality_run_id"] = quality.get("run_id", "")
    for candidate in materialization.get("candidates", ()):
        candidate_id = str(candidate["candidate_id"])
        merged.setdefault(candidate_id, {})["materialization"] = candidate
        merged[candidate_id]["materialization_run_id"] = materialization.get("run_id", "")
    for candidate in benchmark.get("candidates", ()):
        candidate_id = str(candidate["candidate_id"])
        merged.setdefault(candidate_id, {})["benchmark"] = candidate
        merged[candidate_id]["benchmark_run_id"] = benchmark.get("run_id", "")

    records = []
    for candidate_id, parts in sorted(merged.items()):
        quality_part = dict(parts.get("quality", {}))
        materialization_part = dict(parts.get("materialization", {}))
        benchmark_part = dict(parts.get("benchmark", {}))
        artifact_uri = str(
            benchmark_part.get("artifact_uri")
            or materialization_part.get("artifact_uri")
            or dict(quality_part.get("mlflow", {})).get("artifact_uri", "")
        )
        existing_run_id = str(
            dict(benchmark_part.get("mlflow", {})).get("run_id")
            or dict(materialization_part.get("mlflow", {})).get("run_id")
            or dict(quality_part.get("mlflow", {})).get("run_id")
            or ""
        )
        params = _candidate_params(candidate_id, parts, quality_part, materialization_part, benchmark_part, artifact_uri)
        metrics = _candidate_metrics(quality_part, materialization_part, benchmark_part)
        tags = _candidate_tags(candidate_id, parts, artifact_uri)
        records.append(
            QwenSoakCandidateRecord(
                candidate_id=candidate_id,
                params=params,
                metrics=metrics,
                tags=tags,
                artifact_uri=artifact_uri,
                existing_mlflow_run_id=existing_run_id or None,
            )
        )
    return records


def _candidate_params(
    candidate_id: str,
    parts: Mapping[str, object],
    quality: Mapping[str, object],
    materialization: Mapping[str, object],
    benchmark: Mapping[str, object],
    artifact_uri: str,
) -> dict[str, str]:
    pruning = dict(materialization.get("pruning", {}))
    return {
        "soak.schema.version": "qwen-soak-tracking-v1",
        "candidate_id": candidate_id,
        "soak.base_model_id": str(parts.get("base_model_id", "")),
        "soak.quality_run_id": str(parts.get("quality_run_id", "")),
        "soak.materialization_run_id": str(parts.get("materialization_run_id", "")),
        "soak.benchmark_run_id": str(parts.get("benchmark_run_id", "")),
        "soak.artifact_uri": artifact_uri,
        "depth_layers": ",".join(str(index) for index in quality.get("depth_layers", pruning.get("depth_layers", ()))),
        "width_keep_ratio": str(quality.get("width_keep_ratio", pruning.get("width_keep_ratio", ""))),
        "soak.candidate_dir": str(benchmark.get("candidate_dir") or materialization.get("candidate_dir", "")),
        "soak.candidate_rank": str(benchmark.get("rank", "")),
        "soak.failure_modes": "|".join(str(mode) for mode in benchmark.get("failure_modes", ())),
    }


def _candidate_metrics(
    quality: Mapping[str, object],
    materialization: Mapping[str, object],
    benchmark: Mapping[str, object],
) -> dict[str, float]:
    materialization_validation = dict(materialization.get("validation", {}))
    return {
        "quality.heldout_loss": _float(quality.get("heldout_loss") or dict(materialization.get("quality", {})).get("heldout_loss")),
        "quality.perplexity": _float(quality.get("perplexity") or dict(materialization.get("quality", {})).get("perplexity")),
        "quality.loss_regression": _float(
            quality.get("loss_regression") or dict(materialization.get("quality", {})).get("loss_regression")
        ),
        "benchmark.latency_p50_seconds": _float(benchmark.get("latency_p50_seconds")),
        "benchmark.latency_p95_seconds": _float(benchmark.get("latency_p95_seconds")),
        "benchmark.tokens_per_second": _float(benchmark.get("tokens_per_second")),
        "benchmark.gpu_memory_allocated_mb": _float(benchmark.get("gpu_memory_allocated_mb")),
        "benchmark.gpu_memory_peak_mb": _float(benchmark.get("gpu_memory_peak_mb")),
        "benchmark.load_time_seconds": _float(benchmark.get("load_time_seconds")),
        "candidate.rank": _float(benchmark.get("rank")),
        "candidate.quality_gate_passed": _float(bool(quality.get("accepted", materialization_validation.get("accepted", False)))),
        "candidate.benchmark_passed": _float(bool(benchmark.get("benchmark_passed", False))),
        "artifact.required_files_present": _float(bool(materialization_validation.get("required_files_present", False))),
    }


def _candidate_tags(candidate_id: str, parts: Mapping[str, object], artifact_uri: str) -> dict[str, str]:
    return {
        "slm.schema.version": "qwen-soak-tracking-v1",
        "slm.stage": "qwen_soak",
        "slm.candidate_id": candidate_id,
        "slm.base_model": str(parts.get("base_model_id", "")),
        "slm.artifact.candidate": artifact_uri,
    }


def _write_aggregate_artifacts(
    aggregate_dir: Path,
    records: list[QwenSoakCandidateRecord],
    quality: Mapping[str, object],
    materialization: Mapping[str, object],
    benchmark: Mapping[str, object],
) -> dict[str, str]:
    candidate_table = [record.to_dict() for record in records]
    (aggregate_dir / "candidate-table.json").write_text(json.dumps(candidate_table, indent=2, sort_keys=True), encoding="utf-8")
    with (aggregate_dir / "candidate-table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("candidate_id", "rank", "heldout_loss", "loss_regression", "latency_p95", "tokens_per_second", "artifact_uri", "passed"),
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "candidate_id": record.candidate_id,
                    "rank": record.params.get("soak.candidate_rank", ""),
                    "heldout_loss": record.metrics.get("quality.heldout_loss", 0.0),
                    "loss_regression": record.metrics.get("quality.loss_regression", 0.0),
                    "latency_p95": record.metrics.get("benchmark.latency_p95_seconds", 0.0),
                    "tokens_per_second": record.metrics.get("benchmark.tokens_per_second", 0.0),
                    "artifact_uri": record.artifact_uri,
                    "passed": bool(record.metrics.get("candidate.benchmark_passed", 0.0)),
                }
            )
    pareto = _pareto_records(records)
    (aggregate_dir / "tradeoff-report.json").write_text(json.dumps(pareto, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "quality_run_id": quality.get("run_id", ""),
        "materialization_run_id": materialization.get("run_id", ""),
        "benchmark_run_id": benchmark.get("run_id", ""),
        "candidate_count": len(records),
        "passed_count": sum(1 for record in records if record.metrics.get("candidate.benchmark_passed", 0.0)),
    }
    (aggregate_dir / "soak-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    failures = [
        {"candidate_id": record.candidate_id, "failure_modes": record.params.get("soak.failure_modes", "")}
        for record in records
        if not record.metrics.get("candidate.benchmark_passed", 0.0)
    ]
    (aggregate_dir / "failure-summary.json").write_text(json.dumps(failures, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "candidate_table_json": str(aggregate_dir / "candidate-table.json"),
        "candidate_table_csv": str(aggregate_dir / "candidate-table.csv"),
        "tradeoff_report": str(aggregate_dir / "tradeoff-report.json"),
        "soak_summary": str(aggregate_dir / "soak-summary.json"),
        "failure_summary": str(aggregate_dir / "failure-summary.json"),
    }


def _pareto_records(records: list[QwenSoakCandidateRecord]) -> list[dict[str, object]]:
    passed = [record for record in records if record.metrics.get("candidate.benchmark_passed", 0.0)]
    ordered = sorted(
        passed,
        key=lambda record: (
            record.metrics.get("quality.loss_regression", 1.0),
            record.metrics.get("benchmark.latency_p95_seconds", 0.0),
            -record.metrics.get("benchmark.tokens_per_second", 0.0),
        ),
    )
    return [
        {
            "candidate_id": record.candidate_id,
            "rank": index,
            "loss_regression": record.metrics.get("quality.loss_regression", 0.0),
            "latency_p95_seconds": record.metrics.get("benchmark.latency_p95_seconds", 0.0),
            "tokens_per_second": record.metrics.get("benchmark.tokens_per_second", 0.0),
            "artifact_uri": record.artifact_uri,
        }
        for index, record in enumerate(ordered, start=1)
    ]


def _load_optional(path: Path | None) -> Mapping[str, object]:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _float(value: object) -> float:
    if value is None or value == "":
        return 0.0
    return float(value)


if __name__ == "__main__":
    raise SystemExit(main())
