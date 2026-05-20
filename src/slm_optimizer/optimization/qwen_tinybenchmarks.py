"""tinyBenchmarks execution and parsing for Qwen candidate scoring."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence


DEFAULT_TINYBENCHMARK_TASKS = ("tinyBenchmarks",)


@dataclass(frozen=True)
class TinyBenchmarksConfig:
    """Configuration for running tinyBenchmarks through lm-eval."""

    run_id: str
    model_path: str
    output_dir: Path
    tasks: tuple[str, ...] = DEFAULT_TINYBENCHMARK_TASKS
    device: str = "cuda"
    batch_size: str = "auto"
    local_files_only: bool = True
    limit: int | None = None
    num_fewshot: int | None = None
    extra_model_args: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TinyBenchmarksTaskScore:
    task: str
    score: float
    metrics: Mapping[str, float]

    def to_dict(self) -> dict[str, object]:
        return {"task": self.task, "score": self.score, "metrics": dict(self.metrics)}


@dataclass(frozen=True)
class TinyBenchmarksReport:
    run_id: str
    model_path: str
    tasks: tuple[str, ...]
    benchmark_score: float
    task_scores: tuple[TinyBenchmarksTaskScore, ...]
    raw_results_path: str
    failure_modes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "qwen-tinybenchmarks-report-v1",
            "run_id": self.run_id,
            "model_path": self.model_path,
            "tasks": list(self.tasks),
            "benchmark_score": self.benchmark_score,
            "task_scores": [score.to_dict() for score in self.task_scores],
            "raw_results_path": self.raw_results_path,
            "failure_modes": list(self.failure_modes),
        }

    def mlflow_metrics(self) -> dict[str, float]:
        metrics = {
            "tinybenchmarks.composite_score": self.benchmark_score,
            "objective.benchmark_score": self.benchmark_score,
        }
        for score in self.task_scores:
            safe_task = _safe_metric_key(score.task)
            metrics[f"tinybenchmarks.{safe_task}.score"] = score.score
            for name, value in score.metrics.items():
                metrics[f"tinybenchmarks.{safe_task}.{_safe_metric_key(name)}"] = value
        return metrics


def run_tinybenchmarks(config: TinyBenchmarksConfig) -> TinyBenchmarksReport:
    """Run tinyBenchmarks through lm-eval and return a normalized report."""

    _validate_config(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    raw_results_path = config.output_dir / "qwen-tinybenchmarks-raw-results.json"
    stdout_path = config.output_dir / "qwen-tinybenchmarks-stdout.log"
    stderr_path = config.output_dir / "qwen-tinybenchmarks-stderr.log"
    hf_home = config.output_dir / "hf-cache"
    hf_home.mkdir(parents=True, exist_ok=True)
    command = build_tinybenchmarks_command(config, raw_results_path)
    try:
        completed = subprocess.run(
            command,
            check=True,
            text=True,
            capture_output=True,
            env={
                **os.environ,
                "HF_HOME": os.environ.get("HF_HOME", str(hf_home)),
                "HF_DATASETS_CACHE": os.environ.get("HF_DATASETS_CACHE", str(hf_home / "datasets")),
            },
        )
        stdout_path.write_text(completed.stdout or "", encoding="utf-8")
        stderr_path.write_text(completed.stderr or "", encoding="utf-8")
    except FileNotFoundError as exc:
        raise RuntimeError("install benchmark optional dependencies to run lm-eval tinyBenchmarks") from exc
    except subprocess.CalledProcessError as exc:
        stdout_path.write_text(exc.stdout or "", encoding="utf-8")
        stderr_path.write_text(exc.stderr or "", encoding="utf-8")
        stderr = (exc.stderr or exc.stdout or "").strip()
        failure = f"tinybenchmarks_failed: see {stderr_path}; tail: {stderr[-500:]}"
        report = TinyBenchmarksReport(
            run_id=config.run_id,
            model_path=config.model_path,
            tasks=config.tasks,
            benchmark_score=0.0,
            task_scores=(),
            raw_results_path=str(raw_results_path),
            failure_modes=(failure,),
        )
        _write_report(config.output_dir, report)
        return report

    resolved_results_path = _resolve_results_path(raw_results_path)
    if resolved_results_path is None:
        raise FileNotFoundError(f"lm-eval did not write a JSON result under {config.output_dir}")
    payload = json.loads(resolved_results_path.read_text(encoding="utf-8"))
    report = parse_tinybenchmarks_results(payload, config, resolved_results_path)
    _write_report(config.output_dir, report)
    return report


def build_tinybenchmarks_command(config: TinyBenchmarksConfig, raw_results_path: Path) -> list[str]:
    """Build the lm-eval command used to execute tinyBenchmarks."""

    model_args = {
        "pretrained": config.model_path,
        "trust_remote_code": "True",
        "local_files_only": str(config.local_files_only),
    }
    model_args.update(config.extra_model_args)
    command = [
        sys.executable,
        "-m",
        "lm_eval",
        "run",
        "--model",
        "hf",
        "--model_args",
        ",".join(f"{key}={value}" for key, value in model_args.items()),
        "--tasks",
        ",".join(config.tasks),
        "--device",
        config.device,
        "--batch_size",
        config.batch_size,
        "--output_path",
        str(raw_results_path),
    ]
    if config.limit is not None:
        command.extend(("--limit", str(config.limit)))
    if config.num_fewshot is not None:
        command.extend(("--num_fewshot", str(config.num_fewshot)))
    return command


def parse_tinybenchmarks_results(
    payload: Mapping[str, object],
    config: TinyBenchmarksConfig,
    raw_results_path: Path,
) -> TinyBenchmarksReport:
    """Normalize lm-eval tinyBenchmarks JSON into objective metrics."""

    raw_results = dict(payload.get("results", {}))
    group_results = payload.get("groups", {})
    group_subtasks = payload.get("group_subtasks", {})
    task_scores: list[TinyBenchmarksTaskScore] = []
    for task, raw_metrics in raw_results.items():
        if not isinstance(raw_metrics, Mapping):
            continue
        metrics = _numeric_metrics(raw_metrics)
        score = _select_task_score(metrics)
        if score is None:
            continue
        task_scores.append(TinyBenchmarksTaskScore(task=str(task), score=round(score, 6), metrics=metrics))

    if not task_scores:
        raise ValueError("tinyBenchmarks results did not contain any usable numeric task score")

    objective_scores = _objective_scores(config.tasks, task_scores, group_results, group_subtasks)
    if not objective_scores:
        requested = ", ".join(config.tasks)
        available = ", ".join(sorted(score.task for score in task_scores))
        raise ValueError(f"tinyBenchmarks results did not contain objective scores for requested tasks: {requested}; available: {available}")

    composite = sum(objective_scores) / len(objective_scores)
    return TinyBenchmarksReport(
        run_id=config.run_id,
        model_path=config.model_path,
        tasks=config.tasks,
        benchmark_score=round(composite, 6),
        task_scores=tuple(sorted(task_scores, key=lambda item: item.task)),
        raw_results_path=str(raw_results_path),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run tinyBenchmarks for a Qwen candidate")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", default=",".join(DEFAULT_TINYBENCHMARK_TASKS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", default="auto")
    parser.add_argument("--allow-downloads", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-fewshot", type=int)
    args = parser.parse_args(argv)
    report = run_tinybenchmarks(
        TinyBenchmarksConfig(
            run_id=args.run_id,
            model_path=args.model_path,
            output_dir=args.output_dir,
            tasks=tuple(task.strip() for task in args.tasks.split(",") if task.strip()),
            device=args.device,
            batch_size=args.batch_size,
            local_files_only=not args.allow_downloads,
            limit=args.limit,
            num_fewshot=args.num_fewshot,
        )
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if not report.failure_modes else 1


def _numeric_metrics(raw_metrics: Mapping[str, object]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in raw_metrics.items():
        metric_name = str(key)
        if _is_stderr_metric(metric_name):
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            metrics[metric_name] = float(value)
    return metrics


def _validate_config(config: TinyBenchmarksConfig) -> None:
    if not config.tasks:
        raise ValueError("tasks cannot be empty")
    if config.limit is not None and any(task.lower().startswith("tiny") for task in config.tasks):
        raise ValueError("tinyBenchmarks IRT aggregation requires the full selected item set; do not use --limit")


def _select_task_score(metrics: Mapping[str, float]) -> float | None:
    preferred = (
        "irt_score",
        "irt_score,none",
        "acc_norm,none",
        "acc_norm",
        "acc,none",
        "acc",
        "exact_match,none",
        "exact_match",
    )
    for key in preferred:
        if key in metrics:
            return float(metrics[key])
    score_like = [value for key, value in metrics.items() if "score" in key.lower()]
    if score_like:
        return float(score_like[0])
    return None


def _objective_scores(
    requested_tasks: Sequence[str],
    task_scores: Sequence[TinyBenchmarksTaskScore],
    group_results: object,
    group_subtasks: object,
) -> list[float]:
    by_task = {score.task: score for score in task_scores}
    objective_scores: list[float] = []
    for requested in requested_tasks:
        if requested in by_task:
            objective_scores.append(by_task[requested].score)
            continue
        group_score = _group_score(requested, group_results)
        if group_score is not None:
            objective_scores.append(round(group_score, 6))
            continue
        subtasks = _group_subtasks(requested, group_subtasks)
        subtask_scores = [by_task[subtask].score for subtask in subtasks if subtask in by_task]
        if subtask_scores:
            objective_scores.append(round(sum(subtask_scores) / len(subtask_scores), 6))
    return objective_scores


def _group_score(requested: str, group_results: object) -> float | None:
    if not isinstance(group_results, Mapping):
        return None
    raw_group_metrics = group_results.get(requested)
    if not isinstance(raw_group_metrics, Mapping):
        return None
    metrics = _numeric_metrics(raw_group_metrics)
    score = _select_task_score(metrics)
    return round(score, 6) if score is not None else None


def _group_subtasks(requested: str, group_subtasks: object) -> tuple[str, ...]:
    if not isinstance(group_subtasks, Mapping):
        return ()
    raw_subtasks = group_subtasks.get(requested)
    if not isinstance(raw_subtasks, Sequence) or isinstance(raw_subtasks, (str, bytes)):
        return ()
    return tuple(str(task) for task in raw_subtasks)


def _is_stderr_metric(metric_name: str) -> bool:
    metric_parts = metric_name.split(",", 1)
    base_name = metric_parts[0]
    return base_name.endswith("_stderr") or metric_name.endswith(",stderr")


def _safe_metric_key(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value).strip("_").lower()


def _write_report(output_dir: Path, report: TinyBenchmarksReport) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qwen-tinybenchmarks-report.json").write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _resolve_results_path(requested_path: Path) -> Path | None:
    if requested_path.exists():
        return requested_path
    parent = requested_path.parent
    prefix = requested_path.stem
    candidates = sorted(parent.glob(f"{prefix}*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


if __name__ == "__main__":
    raise SystemExit(main())
