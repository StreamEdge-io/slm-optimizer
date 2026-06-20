"""Benchmark materialized Qwen candidates for latency and throughput."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_BENCHMARK_PROMPTS = (
    "Summarize how pruning affects transformer inference latency.",
    "Explain why heldout perplexity is useful during model optimization.",
)
MLFLOW_LOGGING_STANDALONE = "standalone"
MLFLOW_LOGGING_CALLER_OWNED = "caller-owned"
MLFLOW_LOGGING_MODES = (MLFLOW_LOGGING_STANDALONE, MLFLOW_LOGGING_CALLER_OWNED)
BENCHMARK_TORCH_DTYPES = ("auto", "default", "float16", "bfloat16", "float32")
BENCHMARK_DATA_SHARDING_SPLIT = "split"
BENCHMARK_DATA_SHARDING_REPLICATE = "replicate"
BENCHMARK_DATA_SHARDING_MODES = (BENCHMARK_DATA_SHARDING_SPLIT, BENCHMARK_DATA_SHARDING_REPLICATE)


@dataclass(frozen=True)
class QwenCandidateBenchmarkConfig:
    run_id: str
    materialization_report_path: Path
    output_dir: Path
    device: str = "cuda"
    prompts: tuple[str, ...] = DEFAULT_BENCHMARK_PROMPTS
    max_new_tokens: int = 16
    prompt_batch_size: int = field(
        default_factory=lambda: int(os.environ.get("SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE", "1"))
    )
    warmup_iterations: int = 1
    benchmark_iterations: int = 3
    local_files_only: bool = True
    torch_dtype: str = "auto"
    benchmark_data_sharding_mode: str = BENCHMARK_DATA_SHARDING_REPLICATE
    prompt_indexes: tuple[int, ...] = ()
    full_prompt_hash: str = ""
    shard_index: int = 0
    shard_count: int = 1
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "qwen-candidate-benchmark"
    mlflow_logging_mode: str = MLFLOW_LOGGING_STANDALONE


@dataclass(frozen=True)
class QwenCandidateBenchmarkResult:
    candidate_id: str
    candidate_dir: str
    artifact_uri: str
    passed_quality_gate: bool
    benchmark_passed: bool
    latency_p50_seconds: float
    latency_p95_seconds: float
    tokens_per_second: float
    generated_tokens: int
    prompt_batch_size: int
    prompt_batch_count: int
    max_prompt_tokens: int
    gpu_memory_allocated_mb: float
    gpu_memory_peak_mb: float
    gpu_memory_model_loaded_mb: float
    gpu_memory_model_load_delta_mb: float
    gpu_memory_generation_peak_delta_mb: float
    gpu_memory_reserved_mb: float
    gpu_memory_peak_scope: str
    load_time_seconds: float
    requested_torch_dtype: str
    resolved_torch_dtype: str
    device: str
    quality: Mapping[str, object]
    rank: int | None = None
    mlflow: Mapping[str, object] = field(default_factory=dict)
    benchmark_contract: Mapping[str, object] = field(default_factory=dict)
    failure_modes: tuple[str, ...] = ()
    latency_samples_seconds: tuple[float, ...] = ()
    measured_latency_seconds: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_dir": self.candidate_dir,
            "artifact_uri": self.artifact_uri,
            "passed_quality_gate": self.passed_quality_gate,
            "benchmark_passed": self.benchmark_passed,
            "latency_p50_seconds": self.latency_p50_seconds,
            "latency_p95_seconds": self.latency_p95_seconds,
            "tokens_per_second": self.tokens_per_second,
            "generated_tokens": self.generated_tokens,
            "prompt_batch_size": self.prompt_batch_size,
            "prompt_batch_count": self.prompt_batch_count,
            "max_prompt_tokens": self.max_prompt_tokens,
            "gpu_memory_allocated_mb": self.gpu_memory_allocated_mb,
            "gpu_memory_peak_mb": self.gpu_memory_peak_mb,
            "gpu_memory_model_loaded_mb": self.gpu_memory_model_loaded_mb,
            "gpu_memory_model_load_delta_mb": self.gpu_memory_model_load_delta_mb,
            "gpu_memory_generation_peak_delta_mb": self.gpu_memory_generation_peak_delta_mb,
            "gpu_memory_reserved_mb": self.gpu_memory_reserved_mb,
            "gpu_memory_peak_scope": self.gpu_memory_peak_scope,
            "load_time_seconds": self.load_time_seconds,
            "requested_torch_dtype": self.requested_torch_dtype,
            "resolved_torch_dtype": self.resolved_torch_dtype,
            "device": self.device,
            "quality": dict(self.quality),
            "rank": self.rank,
            "mlflow": dict(self.mlflow),
            "benchmark_contract": dict(self.benchmark_contract),
            "failure_modes": list(self.failure_modes),
            "latency_samples_seconds": list(self.latency_samples_seconds),
            "measured_latency_seconds": self.measured_latency_seconds,
        }


@dataclass(frozen=True)
class QwenCandidateBenchmarkReport:
    run_id: str
    materialization_run_id: str
    benchmarked_count: int
    failed_count: int
    skipped_count: int
    wall_clock_seconds: float
    candidates: tuple[QwenCandidateBenchmarkResult, ...]
    skipped_candidates: tuple[Mapping[str, object], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "qwen-candidate-benchmark-report-v1",
            "run_id": self.run_id,
            "materialization_run_id": self.materialization_run_id,
            "benchmarked_count": self.benchmarked_count,
            "failed_count": self.failed_count,
            "skipped_count": self.skipped_count,
            "wall_clock_seconds": self.wall_clock_seconds,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "skipped_candidates": [dict(candidate) for candidate in self.skipped_candidates],
        }


@dataclass(frozen=True)
class QwenGenerationBatchStats:
    prompt_batch_size: int
    prompt_batch_count: int
    prompt_count: int
    max_prompt_tokens: int


def benchmark_qwen_candidates(
    config: QwenCandidateBenchmarkConfig,
    *,
    tokenizer_cls: Any | None = None,
    model_cls: Any | None = None,
    torch_module: Any | None = None,
) -> QwenCandidateBenchmarkReport:
    """Benchmark materialized candidates and write a ranked trade-off report."""

    _validate_config(config)
    start = time.monotonic()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    materialization_report = json.loads(config.materialization_report_path.read_text(encoding="utf-8"))
    tokenizer_runtime, model_runtime, torch_runtime = _resolve_runtime(tokenizer_cls, model_cls, torch_module)
    candidates, skipped = _eligible_candidates(materialization_report)
    results: list[QwenCandidateBenchmarkResult] = []

    for candidate in candidates:
        result = _benchmark_one_candidate(
            config,
            candidate,
            tokenizer_cls=tokenizer_runtime,
            model_cls=model_runtime,
            torch=torch_runtime,
        )
        results.append(result)

    ranked = _rank_candidates(results)
    report = QwenCandidateBenchmarkReport(
        run_id=config.run_id,
        materialization_run_id=str(materialization_report["run_id"]),
        benchmarked_count=sum(1 for result in ranked if result.benchmark_passed),
        failed_count=sum(1 for result in ranked if not result.benchmark_passed),
        skipped_count=len(skipped),
        wall_clock_seconds=round(time.monotonic() - start, 6),
        candidates=tuple(ranked),
        skipped_candidates=tuple(skipped),
    )
    _write_reports(config.output_dir, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark materialized Qwen candidates")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--materialization-report-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument(
        "--benchmark-prompt-batch-size",
        type=int,
        default=int(os.environ.get("SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE", "1")),
    )
    parser.add_argument("--warmup-iterations", type=int, default=1)
    parser.add_argument("--benchmark-iterations", type=int, default=3)
    parser.add_argument("--allow-downloads", action="store_true")
    parser.add_argument(
        "--torch-dtype",
        choices=BENCHMARK_TORCH_DTYPES,
        default="auto",
        help="Torch dtype for benchmark model loading: auto, default, float16, bfloat16, or float32.",
    )
    parser.add_argument("--mlflow-tracking-uri")
    parser.add_argument("--mlflow-experiment-name", default="qwen-candidate-benchmark")
    args = parser.parse_args(argv)
    report = benchmark_qwen_candidates(
        QwenCandidateBenchmarkConfig(
            run_id=args.run_id,
            materialization_report_path=args.materialization_report_path,
            output_dir=args.output_dir,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            prompt_batch_size=args.benchmark_prompt_batch_size,
            warmup_iterations=args.warmup_iterations,
            benchmark_iterations=args.benchmark_iterations,
            local_files_only=not args.allow_downloads,
            torch_dtype=args.torch_dtype,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
            mlflow_experiment_name=args.mlflow_experiment_name,
        )
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if report.failed_count == 0 else 1


def _benchmark_one_candidate(
    config: QwenCandidateBenchmarkConfig,
    candidate: Mapping[str, object],
    *,
    tokenizer_cls: Any,
    model_cls: Any,
    torch: Any,
) -> QwenCandidateBenchmarkResult:
    candidate_id = str(candidate["candidate_id"])
    candidate_dir = str(candidate["candidate_dir"])
    artifact_uri = str(candidate["artifact_uri"])
    quality = dict(candidate.get("quality", {}))
    load_start = time.monotonic()
    try:
        device = _resolve_device(torch, config.device)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        dtype, requested_dtype = _resolve_torch_dtype(torch, config.torch_dtype, device)
        model_kwargs = {"dtype": dtype} if dtype is not None else {}
        before_load_allocated, _before_load_peak = _gpu_memory_mb(torch, device)
        tokenizer = _load_tokenizer(tokenizer_cls, candidate_dir, config.local_files_only)
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = "left"
        from .qwen_candidate_materialization import load_materialized_qwen_candidate_model

        model = load_materialized_qwen_candidate_model(
            candidate_dir,
            model_cls=model_cls,
            local_files_only=config.local_files_only,
            model_kwargs=model_kwargs,
        )
        model.to(device)
        model.eval()
        _synchronize(torch, device)
        model_loaded_allocated, _model_loaded_peak = _gpu_memory_mb(torch, device)
        load_time = time.monotonic() - load_start
        latencies, generated_tokens, generation_start_allocated, batch_stats = _run_generate_benchmark(
            torch, model, tokenizer, config, device
        )
        memory_allocated, memory_peak = _gpu_memory_mb(torch, device)
        memory_reserved = _gpu_memory_reserved_mb(torch, device)
        resolved_dtype = _model_parameter_dtype(model)
        benchmark_contract = _benchmark_contract(
            config,
            tokenizer=tokenizer,
            device=device,
            requested_torch_dtype=requested_dtype,
            resolved_torch_dtype=resolved_dtype,
            generated_tokens=generated_tokens,
            batch_stats=batch_stats,
        )
        result = QwenCandidateBenchmarkResult(
            candidate_id=candidate_id,
            candidate_dir=candidate_dir,
            artifact_uri=artifact_uri,
            passed_quality_gate=True,
            benchmark_passed=True,
            latency_p50_seconds=round(_percentile(latencies, 50), 6),
            latency_p95_seconds=round(_percentile(latencies, 95), 6),
            tokens_per_second=round(generated_tokens / sum(latencies), 6) if sum(latencies) else 0.0,
            generated_tokens=int(generated_tokens),
            latency_samples_seconds=tuple(round(float(latency), 9) for latency in latencies),
            measured_latency_seconds=round(sum(latencies), 9),
            prompt_batch_size=batch_stats.prompt_batch_size,
            prompt_batch_count=batch_stats.prompt_batch_count,
            max_prompt_tokens=batch_stats.max_prompt_tokens,
            gpu_memory_allocated_mb=round(memory_allocated, 6),
            gpu_memory_peak_mb=round(memory_peak, 6),
            gpu_memory_model_loaded_mb=round(model_loaded_allocated, 6),
            gpu_memory_model_load_delta_mb=round(max(0.0, model_loaded_allocated - before_load_allocated), 6),
            gpu_memory_generation_peak_delta_mb=round(max(0.0, memory_peak - generation_start_allocated), 6),
            gpu_memory_reserved_mb=round(memory_reserved, 6),
            gpu_memory_peak_scope="generation_allocator_after_reset",
            load_time_seconds=round(load_time, 6),
            requested_torch_dtype=requested_dtype,
            resolved_torch_dtype=resolved_dtype,
            device=device,
            quality=quality,
            benchmark_contract=benchmark_contract,
        )
    except Exception as exc:  # pragma: no cover - exercised with fake failure paths
        result = QwenCandidateBenchmarkResult(
            candidate_id=candidate_id,
            candidate_dir=candidate_dir,
            artifact_uri=artifact_uri,
            passed_quality_gate=True,
            benchmark_passed=False,
            latency_p50_seconds=0.0,
            latency_p95_seconds=0.0,
            tokens_per_second=0.0,
            generated_tokens=0,
            latency_samples_seconds=(),
            measured_latency_seconds=0.0,
            prompt_batch_size=int(config.prompt_batch_size),
            prompt_batch_count=0,
            max_prompt_tokens=0,
            gpu_memory_allocated_mb=0.0,
            gpu_memory_peak_mb=0.0,
            gpu_memory_model_loaded_mb=0.0,
            gpu_memory_model_load_delta_mb=0.0,
            gpu_memory_generation_peak_delta_mb=0.0,
            gpu_memory_reserved_mb=0.0,
            gpu_memory_peak_scope="generation_allocator_after_reset",
            load_time_seconds=round(time.monotonic() - load_start, 6),
            requested_torch_dtype=config.torch_dtype,
            resolved_torch_dtype="unknown",
            device=config.device,
            quality=quality,
            benchmark_contract=_benchmark_contract(
                config,
                tokenizer=None,
                device=config.device,
                requested_torch_dtype=config.torch_dtype,
                resolved_torch_dtype="unknown",
                generated_tokens=0,
                batch_stats=_empty_generation_batch_stats(config),
            ),
            failure_modes=(str(exc),),
        )
    mlflow_payload = _log_benchmark_metrics(config, result, candidate)
    if mlflow_payload:
        result = QwenCandidateBenchmarkResult(
            candidate_id=result.candidate_id,
            candidate_dir=result.candidate_dir,
            artifact_uri=result.artifact_uri,
            passed_quality_gate=result.passed_quality_gate,
            benchmark_passed=result.benchmark_passed,
            latency_p50_seconds=result.latency_p50_seconds,
            latency_p95_seconds=result.latency_p95_seconds,
            tokens_per_second=result.tokens_per_second,
            generated_tokens=result.generated_tokens,
            prompt_batch_size=result.prompt_batch_size,
            prompt_batch_count=result.prompt_batch_count,
            max_prompt_tokens=result.max_prompt_tokens,
            gpu_memory_allocated_mb=result.gpu_memory_allocated_mb,
            gpu_memory_peak_mb=result.gpu_memory_peak_mb,
            gpu_memory_model_loaded_mb=result.gpu_memory_model_loaded_mb,
            gpu_memory_model_load_delta_mb=result.gpu_memory_model_load_delta_mb,
            gpu_memory_generation_peak_delta_mb=result.gpu_memory_generation_peak_delta_mb,
            gpu_memory_reserved_mb=result.gpu_memory_reserved_mb,
            gpu_memory_peak_scope=result.gpu_memory_peak_scope,
            load_time_seconds=result.load_time_seconds,
            requested_torch_dtype=result.requested_torch_dtype,
            resolved_torch_dtype=result.resolved_torch_dtype,
            device=result.device,
            quality=result.quality,
            rank=result.rank,
            mlflow=mlflow_payload,
            benchmark_contract=result.benchmark_contract,
            failure_modes=result.failure_modes,
            latency_samples_seconds=result.latency_samples_seconds,
            measured_latency_seconds=result.measured_latency_seconds,
        )
    return result


def _load_tokenizer(tokenizer_cls: Any, candidate_dir: str, local_files_only: bool) -> Any:
    kwargs = {"local_files_only": local_files_only, "fix_mistral_regex": True}
    try:
        return tokenizer_cls.from_pretrained(candidate_dir, **kwargs)
    except TypeError:
        kwargs.pop("fix_mistral_regex")
        return tokenizer_cls.from_pretrained(candidate_dir, **kwargs)


def _run_generate_benchmark(
    torch: Any,
    model: Any,
    tokenizer: Any,
    config: QwenCandidateBenchmarkConfig,
    device: str,
    prepared_batch: Mapping[str, Any] | None = None,
    prepared_batches: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[float], int, float, QwenGenerationBatchStats]:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if prepared_batches is not None:
        batches = tuple(dict(batch) for batch in prepared_batches)
    elif prepared_batch is not None:
        batches = (dict(prepared_batch),)
    else:
        batches = tuple(
            _tokenize_prompt_batch(tokenizer, chunk, device)
            for chunk in _chunk_prompts(tuple(config.prompts), int(config.prompt_batch_size))
        )
    generation_start_allocated, _generation_start_reserved = _gpu_memory_mb(torch, device)
    latencies: list[float] = []
    generated_tokens = 0
    prompt_count = 0
    max_prompt_tokens = 0
    for batch in batches:
        prompt_count += _input_batch_size(batch.get("input_ids"))
        max_prompt_tokens = max(max_prompt_tokens, _input_token_length(batch.get("input_ids")))
        for _ in range(config.warmup_iterations):
            with torch.no_grad():
                model.generate(**batch, max_new_tokens=config.max_new_tokens, **_generation_kwargs(tokenizer))
            _synchronize(torch, device)
        for _ in range(config.benchmark_iterations):
            started = time.perf_counter()
            with torch.no_grad():
                outputs = model.generate(**batch, max_new_tokens=config.max_new_tokens, **_generation_kwargs(tokenizer))
            _synchronize(torch, device)
            elapsed = time.perf_counter() - started
            latencies.append(elapsed)
            generated_tokens += _generated_token_count(outputs, batch["input_ids"])
    batch_stats = QwenGenerationBatchStats(
        prompt_batch_size=int(config.prompt_batch_size),
        prompt_batch_count=len(batches),
        prompt_count=prompt_count,
        max_prompt_tokens=max_prompt_tokens,
    )
    return latencies, generated_tokens, generation_start_allocated, batch_stats


def _chunk_prompts(prompts: Sequence[str], batch_size: int) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(prompts[index : index + batch_size]) for index in range(0, len(prompts), batch_size))


def _tokenize_prompt_batch(tokenizer: Any, prompts: Sequence[str], device: str) -> Mapping[str, Any]:
    batch = tokenizer(tuple(prompts), return_tensors="pt", padding=True)
    return {key: value.to(device) for key, value in batch.items()}


def _input_token_length(input_ids: Any) -> int:
    if input_ids is None:
        return 0
    shape = getattr(input_ids, "shape", None)
    if shape is not None and len(shape) > 1:
        return int(shape[-1])
    try:
        return len(input_ids[0])
    except (IndexError, TypeError):
        return 0


def _input_batch_size(input_ids: Any) -> int:
    if input_ids is None:
        return 0
    shape = getattr(input_ids, "shape", None)
    if shape is not None and len(shape) > 1:
        return int(shape[0])
    try:
        return len(input_ids)
    except TypeError:
        return 1


def _empty_generation_batch_stats(config: QwenCandidateBenchmarkConfig) -> QwenGenerationBatchStats:
    return QwenGenerationBatchStats(
        prompt_batch_size=int(config.prompt_batch_size),
        prompt_batch_count=0,
        prompt_count=len(tuple(config.prompts)),
        max_prompt_tokens=0,
    )

def _generation_kwargs(tokenizer: Any) -> dict[str, int]:
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is not None:
        return {"pad_token_id": int(pad_token_id)}
    if eos_token_id is not None:
        return {"pad_token_id": int(eos_token_id)}
    return {}


def _benchmark_contract(
    config: QwenCandidateBenchmarkConfig,
    *,
    tokenizer: Any | None,
    device: str,
    requested_torch_dtype: str,
    resolved_torch_dtype: str,
    generated_tokens: int,
    batch_stats: QwenGenerationBatchStats,
) -> dict[str, object]:
    prompts = tuple(str(prompt) for prompt in config.prompts)
    prompt_hash = _prompt_hash(prompts)
    prompt_indexes = tuple(config.prompt_indexes) or tuple(range(len(prompts)))
    full_prompt_hash = config.full_prompt_hash or prompt_hash
    return {
        "schema_version": "qwen-generation-benchmark-contract-v1",
        "benchmark_helper": "qwen_candidate_benchmark",
        "benchmark_report_schema_version": "qwen-candidate-benchmark-report-v1",
        "prompt_hash": prompt_hash,
        "full_prompt_hash": full_prompt_hash,
        "prompt_indexes": list(prompt_indexes),
        "prompt_count": len(prompts),
        "prompt_batch_size": int(batch_stats.prompt_batch_size),
        "prompt_batch_count": int(batch_stats.prompt_batch_count),
        "max_prompt_tokens": int(batch_stats.max_prompt_tokens),
        "max_new_tokens": int(config.max_new_tokens),
        "warmup_iterations": int(config.warmup_iterations),
        "benchmark_iterations": int(config.benchmark_iterations),
        "requested_torch_dtype": str(requested_torch_dtype),
        "resolved_torch_dtype": str(resolved_torch_dtype),
        "device": str(device),
        "tokenizer_padding_side": str(getattr(tokenizer, "padding_side", "")) if tokenizer is not None else "",
        "generation_kwargs": dict(_generation_kwargs(tokenizer)) if tokenizer is not None else {},
        "generated_tokens": int(generated_tokens),
        "benchmark_data_sharding_mode": str(config.benchmark_data_sharding_mode),
        "shard_index": int(config.shard_index),
        "shard_count": int(config.shard_count),
        "latency_semantics": "per_prompt_generation_complete"
        if int(batch_stats.prompt_batch_size) <= 1
        else "per_microbatch_generation_complete",
    }


def _prompt_hash(prompts: Sequence[str]) -> str:
    prompt_payload = json.dumps(list(prompts), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(prompt_payload.encode("utf-8")).hexdigest()


def benchmark_result_from_dict(payload: Mapping[str, object]) -> QwenCandidateBenchmarkResult:
    return QwenCandidateBenchmarkResult(
        candidate_id=str(payload.get("candidate_id", "")),
        candidate_dir=str(payload.get("candidate_dir", "")),
        artifact_uri=str(payload.get("artifact_uri", "")),
        passed_quality_gate=bool(payload.get("passed_quality_gate", False)),
        benchmark_passed=bool(payload.get("benchmark_passed", False)),
        latency_p50_seconds=float(payload.get("latency_p50_seconds", 0.0) or 0.0),
        latency_p95_seconds=float(payload.get("latency_p95_seconds", 0.0) or 0.0),
        tokens_per_second=float(payload.get("tokens_per_second", 0.0) or 0.0),
        generated_tokens=int(payload.get("generated_tokens", 0) or 0),
        prompt_batch_size=int(payload.get("prompt_batch_size", 0) or 0),
        prompt_batch_count=int(payload.get("prompt_batch_count", 0) or 0),
        max_prompt_tokens=int(payload.get("max_prompt_tokens", 0) or 0),
        gpu_memory_allocated_mb=float(payload.get("gpu_memory_allocated_mb", 0.0) or 0.0),
        gpu_memory_peak_mb=float(payload.get("gpu_memory_peak_mb", 0.0) or 0.0),
        gpu_memory_model_loaded_mb=float(payload.get("gpu_memory_model_loaded_mb", 0.0) or 0.0),
        gpu_memory_model_load_delta_mb=float(payload.get("gpu_memory_model_load_delta_mb", 0.0) or 0.0),
        gpu_memory_generation_peak_delta_mb=float(payload.get("gpu_memory_generation_peak_delta_mb", 0.0) or 0.0),
        gpu_memory_reserved_mb=float(payload.get("gpu_memory_reserved_mb", 0.0) or 0.0),
        gpu_memory_peak_scope=str(payload.get("gpu_memory_peak_scope", "")),
        load_time_seconds=float(payload.get("load_time_seconds", 0.0) or 0.0),
        requested_torch_dtype=str(payload.get("requested_torch_dtype", "")),
        resolved_torch_dtype=str(payload.get("resolved_torch_dtype", "")),
        device=str(payload.get("device", "")),
        quality=dict(payload.get("quality", {}) or {}),
        rank=int(payload["rank"]) if payload.get("rank") is not None else None,
        mlflow=dict(payload.get("mlflow", {}) or {}),
        benchmark_contract=dict(payload.get("benchmark_contract", {}) or {}),
        failure_modes=tuple(str(value) for value in payload.get("failure_modes", ()) or ()),
        latency_samples_seconds=tuple(float(value) for value in payload.get("latency_samples_seconds", ()) or ()),
        measured_latency_seconds=float(payload.get("measured_latency_seconds", 0.0) or 0.0),
    )


def merge_sharded_benchmark_results(results: Sequence[QwenCandidateBenchmarkResult]) -> QwenCandidateBenchmarkResult:
    shards = tuple(results)
    if not shards:
        raise ValueError("cannot merge an empty benchmark shard set")
    base = shards[0]
    failure_modes: list[str] = []
    for index, shard in enumerate(shards):
        if shard.candidate_id != base.candidate_id:
            failure_modes.append(f"shard_{index}_candidate_id_mismatch")
        if not shard.benchmark_passed:
            failure_modes.extend(f"shard_{index}:{mode}" for mode in shard.failure_modes or ("benchmark_failed",))
    base_contract = dict(base.benchmark_contract)
    compatibility_fields = (
        "full_prompt_hash",
        "max_new_tokens",
        "warmup_iterations",
        "benchmark_iterations",
        "prompt_batch_size",
        "requested_torch_dtype",
        "resolved_torch_dtype",
        "latency_semantics",
    )
    for index, shard in enumerate(shards[1:], start=1):
        contract = dict(shard.benchmark_contract)
        for field in compatibility_fields:
            if contract.get(field) != base_contract.get(field):
                failure_modes.append(f"shard_{index}_{field}_mismatch")
    latency_samples = tuple(float(latency) for shard in shards for latency in shard.latency_samples_seconds)
    measured_latency = sum(float(shard.measured_latency_seconds or sum(shard.latency_samples_seconds)) for shard in shards)
    generated_tokens = sum(int(shard.generated_tokens) for shard in shards)
    prompt_batch_count = sum(int(shard.prompt_batch_count) for shard in shards)
    max_prompt_tokens = max(int(shard.max_prompt_tokens) for shard in shards)
    prompt_indexes = tuple(
        int(prompt_index)
        for shard in shards
        for prompt_index in dict(shard.benchmark_contract).get("prompt_indexes", ()) or ()
    )
    if len(prompt_indexes) != len(set(prompt_indexes)):
        failure_modes.append("shard_prompt_indexes_overlap")
    if not latency_samples:
        failure_modes.append("missing_latency_samples")
    if measured_latency <= 0.0:
        failure_modes.append("missing_measured_latency")
    contract = dict(base_contract)
    contract.update(
        {
            "prompt_hash": str(base_contract.get("full_prompt_hash", base_contract.get("prompt_hash", ""))),
            "prompt_indexes": sorted(prompt_indexes),
            "prompt_count": len(prompt_indexes),
            "prompt_batch_count": prompt_batch_count,
            "max_prompt_tokens": max_prompt_tokens,
            "generated_tokens": generated_tokens,
            "benchmark_data_sharding_mode": BENCHMARK_DATA_SHARDING_SPLIT,
            "shard_index": 0,
            "shard_count": len(shards),
            "shards": [dict(shard.benchmark_contract) for shard in shards],
        }
    )
    benchmark_passed = not failure_modes
    return QwenCandidateBenchmarkResult(
        candidate_id=base.candidate_id,
        candidate_dir=base.candidate_dir,
        artifact_uri=base.artifact_uri,
        passed_quality_gate=all(shard.passed_quality_gate for shard in shards),
        benchmark_passed=benchmark_passed,
        latency_p50_seconds=round(_percentile(latency_samples, 50), 6) if latency_samples else 0.0,
        latency_p95_seconds=round(_percentile(latency_samples, 95), 6) if latency_samples else 0.0,
        tokens_per_second=round(generated_tokens / measured_latency, 6) if measured_latency > 0.0 else 0.0,
        generated_tokens=generated_tokens,
        prompt_batch_size=base.prompt_batch_size,
        prompt_batch_count=prompt_batch_count,
        max_prompt_tokens=max_prompt_tokens,
        gpu_memory_allocated_mb=round(max(float(shard.gpu_memory_allocated_mb) for shard in shards), 6),
        gpu_memory_peak_mb=round(max(float(shard.gpu_memory_peak_mb) for shard in shards), 6),
        gpu_memory_model_loaded_mb=round(max(float(shard.gpu_memory_model_loaded_mb) for shard in shards), 6),
        gpu_memory_model_load_delta_mb=round(max(float(shard.gpu_memory_model_load_delta_mb) for shard in shards), 6),
        gpu_memory_generation_peak_delta_mb=round(
            max(float(shard.gpu_memory_generation_peak_delta_mb) for shard in shards),
            6,
        ),
        gpu_memory_reserved_mb=round(max(float(shard.gpu_memory_reserved_mb) for shard in shards), 6),
        gpu_memory_peak_scope="generation_allocator_after_reset_sharded_max",
        load_time_seconds=round(max(float(shard.load_time_seconds) for shard in shards), 6),
        requested_torch_dtype=base.requested_torch_dtype,
        resolved_torch_dtype=base.resolved_torch_dtype,
        device=",".join(str(shard.device) for shard in shards),
        quality=base.quality,
        rank=base.rank,
        mlflow=base.mlflow,
        benchmark_contract=contract,
        failure_modes=tuple(failure_modes),
        latency_samples_seconds=tuple(round(float(latency), 9) for latency in latency_samples),
        measured_latency_seconds=round(measured_latency, 9),
    )


def _eligible_candidates(report: Mapping[str, object]) -> tuple[list[Mapping[str, object]], list[Mapping[str, object]]]:
    candidates: list[Mapping[str, object]] = []
    skipped: list[Mapping[str, object]] = []
    for candidate in report.get("candidates", ()):
        validation = dict(candidate.get("validation", {}))
        if not validation.get("accepted", False):
            skipped.append({"candidate_id": candidate.get("candidate_id"), "reason": "quality_gate_failed"})
            continue
        if not validation.get("required_files_present", False):
            skipped.append({"candidate_id": candidate.get("candidate_id"), "reason": "candidate_artifact_incomplete"})
            continue
        candidates.append(candidate)
    return candidates, skipped


def _rank_candidates(results: Sequence[QwenCandidateBenchmarkResult]) -> list[QwenCandidateBenchmarkResult]:
    ordered = sorted(
        results,
        key=lambda result: (
            not result.benchmark_passed,
            float(dict(result.quality).get("loss_regression", 1.0)),
            result.latency_p95_seconds or float("inf"),
            -result.tokens_per_second,
        ),
    )
    ranked: list[QwenCandidateBenchmarkResult] = []
    for index, result in enumerate(ordered, start=1):
        rank = index if result.benchmark_passed else None
        ranked.append(
            QwenCandidateBenchmarkResult(
                candidate_id=result.candidate_id,
                candidate_dir=result.candidate_dir,
                artifact_uri=result.artifact_uri,
                passed_quality_gate=result.passed_quality_gate,
                benchmark_passed=result.benchmark_passed,
                latency_p50_seconds=result.latency_p50_seconds,
                latency_p95_seconds=result.latency_p95_seconds,
                tokens_per_second=result.tokens_per_second,
                generated_tokens=result.generated_tokens,
                prompt_batch_size=result.prompt_batch_size,
                prompt_batch_count=result.prompt_batch_count,
                max_prompt_tokens=result.max_prompt_tokens,
                gpu_memory_allocated_mb=result.gpu_memory_allocated_mb,
                gpu_memory_peak_mb=result.gpu_memory_peak_mb,
                gpu_memory_model_loaded_mb=result.gpu_memory_model_loaded_mb,
                gpu_memory_model_load_delta_mb=result.gpu_memory_model_load_delta_mb,
                gpu_memory_generation_peak_delta_mb=result.gpu_memory_generation_peak_delta_mb,
                gpu_memory_reserved_mb=result.gpu_memory_reserved_mb,
                gpu_memory_peak_scope=result.gpu_memory_peak_scope,
                load_time_seconds=result.load_time_seconds,
                requested_torch_dtype=result.requested_torch_dtype,
                resolved_torch_dtype=result.resolved_torch_dtype,
                device=result.device,
                quality=result.quality,
                rank=rank,
                mlflow=result.mlflow,
                benchmark_contract=result.benchmark_contract,
                failure_modes=result.failure_modes,
                latency_samples_seconds=result.latency_samples_seconds,
                measured_latency_seconds=result.measured_latency_seconds,
            )
        )
    return ranked


def _write_reports(output_dir: Path, report: QwenCandidateBenchmarkReport) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict()
    (output_dir / "qwen-candidate-benchmark-report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    rows = [
        "rank,candidate_id,heldout_loss,loss_regression,latency_p50_seconds,latency_p95_seconds,"
        "tokens_per_second,generated_tokens,gpu_memory_peak_mb,gpu_memory_model_loaded_mb,"
        "gpu_memory_model_load_delta_mb,gpu_memory_generation_peak_delta_mb,gpu_memory_reserved_mb,"
        "gpu_memory_peak_scope,requested_torch_dtype,resolved_torch_dtype,device,load_time_seconds,"
        "benchmark_contract_prompt_hash,benchmark_contract_prompt_count,benchmark_contract_prompt_batch_size,"
        "benchmark_contract_prompt_batch_count,benchmark_contract_max_prompt_tokens,"
        "benchmark_contract_max_new_tokens,benchmark_contract_iterations,"
        "benchmark_contract_warmup_iterations,benchmark_contract_latency_semantics,"
        "benchmark_contract_data_sharding_mode,benchmark_contract_shard_count,"
        "benchmark_contract_shard_index,benchmark_contract_full_prompt_hash,"
        "artifact_uri,benchmark_passed,failure_modes"
    ]
    for candidate in report.candidates:
        quality = dict(candidate.quality)
        contract = dict(candidate.benchmark_contract)
        rows.append(
            ",".join(
                (
                    "" if candidate.rank is None else str(candidate.rank),
                    candidate.candidate_id,
                    str(quality.get("heldout_loss", "")),
                    str(quality.get("loss_regression", "")),
                    str(candidate.latency_p50_seconds),
                    str(candidate.latency_p95_seconds),
                    str(candidate.tokens_per_second),
                    str(candidate.generated_tokens),
                    str(candidate.gpu_memory_peak_mb),
                    str(candidate.gpu_memory_model_loaded_mb),
                    str(candidate.gpu_memory_model_load_delta_mb),
                    str(candidate.gpu_memory_generation_peak_delta_mb),
                    str(candidate.gpu_memory_reserved_mb),
                    candidate.gpu_memory_peak_scope,
                    candidate.requested_torch_dtype,
                    candidate.resolved_torch_dtype,
                    candidate.device,
                    str(candidate.load_time_seconds),
                    str(contract.get("prompt_hash", "")),
                    str(contract.get("prompt_count", "")),
                    str(contract.get("prompt_batch_size", "")),
                    str(contract.get("prompt_batch_count", "")),
                    str(contract.get("max_prompt_tokens", "")),
                    str(contract.get("max_new_tokens", "")),
                    str(contract.get("benchmark_iterations", "")),
                    str(contract.get("warmup_iterations", "")),
                    str(contract.get("latency_semantics", "")),
                    str(contract.get("benchmark_data_sharding_mode", "")),
                    str(contract.get("shard_count", "")),
                    str(contract.get("shard_index", "")),
                    str(contract.get("full_prompt_hash", "")),
                    candidate.artifact_uri,
                    str(candidate.benchmark_passed).lower(),
                    "|".join(candidate.failure_modes),
                )
            )
        )
    (output_dir / "qwen-candidate-tradeoff-table.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _log_benchmark_metrics(
    config: QwenCandidateBenchmarkConfig,
    result: QwenCandidateBenchmarkResult,
    candidate: Mapping[str, object],
) -> Mapping[str, object]:
    if not config.mlflow_tracking_uri:
        return {
            "tracking_enabled": False,
            "artifact_uri": result.artifact_uri,
            "candidate_run_id": dict(candidate.get("mlflow", {})).get("run_id"),
        }
    if config.mlflow_logging_mode == MLFLOW_LOGGING_CALLER_OWNED:
        return {
            "tracking_enabled": False,
            "caller_owned": True,
            "artifact_uri": result.artifact_uri,
            "candidate_run_id": dict(candidate.get("mlflow", {})).get("run_id"),
        }
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install tracking optional dependencies to log Qwen benchmark metrics") from exc
    candidate_run_id = dict(candidate.get("mlflow", {})).get("run_id")
    contract = dict(result.benchmark_contract)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    with mlflow.start_run(run_id=candidate_run_id, run_name=f"{config.run_id}-{result.candidate_id}") as run:
        mlflow.log_params(
            {
                "benchmark.run_id": config.run_id,
                "benchmark.candidate_id": result.candidate_id,
                "benchmark.artifact_uri": result.artifact_uri,
            }
        )
        mlflow.log_metrics(
            {
                "benchmark.latency_p50_seconds": result.latency_p50_seconds,
                "benchmark.latency_p95_seconds": result.latency_p95_seconds,
                "benchmark.tokens_per_second": result.tokens_per_second,
                "benchmark.generated_tokens": float(result.generated_tokens),
                "benchmark.measured_latency_seconds": result.measured_latency_seconds,
                "benchmark.latency_sample_count": float(len(result.latency_samples_seconds)),
                "benchmark.prompt_batch_size": float(result.prompt_batch_size),
                "benchmark.prompt_batch_count": float(result.prompt_batch_count),
                "benchmark.max_prompt_tokens": float(result.max_prompt_tokens),
                "benchmark.gpu_memory_allocated_mb": result.gpu_memory_allocated_mb,
                "benchmark.gpu_memory_peak_mb": result.gpu_memory_peak_mb,
                "benchmark.gpu_memory_model_loaded_mb": result.gpu_memory_model_loaded_mb,
                "benchmark.gpu_memory_model_load_delta_mb": result.gpu_memory_model_load_delta_mb,
                "benchmark.gpu_memory_generation_peak_delta_mb": result.gpu_memory_generation_peak_delta_mb,
                "benchmark.gpu_memory_reserved_mb": result.gpu_memory_reserved_mb,
                "benchmark.load_time_seconds": result.load_time_seconds,
                "benchmark.passed": float(result.benchmark_passed),
            }
        )
        mlflow.log_params(
            {
                "benchmark.requested_torch_dtype": result.requested_torch_dtype,
                "benchmark.resolved_torch_dtype": result.resolved_torch_dtype,
                "benchmark.device": result.device,
                "benchmark.gpu_memory_peak_scope": result.gpu_memory_peak_scope,
                "benchmark.contract.schema_version": str(contract.get("schema_version", "")),
                "benchmark.contract.prompt_hash": str(contract.get("prompt_hash", "")),
                "benchmark.contract.full_prompt_hash": str(contract.get("full_prompt_hash", "")),
                "benchmark.contract.prompt_count": str(contract.get("prompt_count", "")),
                "benchmark.contract.prompt_batch_size": str(contract.get("prompt_batch_size", "")),
                "benchmark.contract.prompt_batch_count": str(contract.get("prompt_batch_count", "")),
                "benchmark.contract.max_prompt_tokens": str(contract.get("max_prompt_tokens", "")),
                "benchmark.contract.max_new_tokens": str(contract.get("max_new_tokens", "")),
                "benchmark.contract.iterations": str(contract.get("benchmark_iterations", "")),
                "benchmark.contract.warmup_iterations": str(contract.get("warmup_iterations", "")),
                "benchmark.contract.latency_semantics": str(contract.get("latency_semantics", "")),
                "benchmark.contract.data_sharding_mode": str(contract.get("benchmark_data_sharding_mode", "")),
                "benchmark.contract.shard_index": str(contract.get("shard_index", "")),
                "benchmark.contract.shard_count": str(contract.get("shard_count", "")),
            }
        )
        mlflow.set_tags(
            {
                "slm.stage": "qwen_candidate_benchmark",
                "slm.candidate_id": result.candidate_id,
                "slm.artifact.candidate": result.artifact_uri,
            }
        )
        return {
            "tracking_enabled": True,
            "tracking_uri": config.mlflow_tracking_uri,
            "experiment_name": config.mlflow_experiment_name,
            "run_id": run.info.run_id,
            "artifact_uri": result.artifact_uri,
        }


def _resolve_runtime(tokenizer_cls: Any | None, model_cls: Any | None, torch_module: Any | None) -> tuple[Any, Any, Any]:
    if tokenizer_cls is not None and model_cls is not None and torch_module is not None:
        return tokenizer_cls, model_cls, torch_module
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError("install torch and transformers to benchmark Qwen candidates") from exc
    return tokenizer_cls or AutoTokenizer, model_cls or AutoModelForCausalLM, torch_module or torch


def _resolve_device(torch: Any, requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _gpu_memory_mb(torch: Any, device: str) -> tuple[float, float]:
    if device != "cuda":
        return 0.0, 0.0
    return torch.cuda.memory_allocated() / 1048576.0, torch.cuda.max_memory_allocated() / 1048576.0


def _gpu_memory_reserved_mb(torch: Any, device: str) -> float:
    if device != "cuda":
        return 0.0
    reserved = getattr(torch.cuda, "memory_reserved", None)
    if callable(reserved):
        return reserved() / 1048576.0
    return 0.0


def _resolve_torch_dtype(torch: Any, requested: str, device: str) -> tuple[Any | None, str]:
    normalized = requested.strip().lower()
    if normalized == "default":
        return None, "default"
    if normalized == "auto":
        normalized = "float16" if device == "cuda" else "float32"
    dtype = getattr(torch, normalized, None)
    if dtype is None:
        raise ValueError(f"unknown torch_dtype: {requested}")
    return dtype, normalized


def _model_parameter_dtype(model: Any) -> str:
    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return "unknown"
    try:
        first_parameter = next(iter(parameters()))
    except StopIteration:
        return "unknown"
    except TypeError:
        return "unknown"
    return str(getattr(first_parameter, "dtype", "unknown")).replace("torch.", "")


def _synchronize(torch: Any, device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _generated_token_count(outputs: Any, input_ids: Any) -> int:
    output_tokens = int(outputs.shape[-1]) if hasattr(outputs, "shape") else len(outputs[0])
    input_tokens = int(input_ids.shape[-1]) if hasattr(input_ids, "shape") else len(input_ids[0])
    batch_size = int(outputs.shape[0]) if hasattr(outputs, "shape") and len(outputs.shape) > 1 else len(outputs)
    return max(0, output_tokens - input_tokens) * batch_size


def _percentile(values: Sequence[float], percentile: int) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    if percentile == 50:
        return statistics.median(values)
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile / 100
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _validate_config(config: QwenCandidateBenchmarkConfig) -> None:
    if config.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if config.prompt_batch_size <= 0:
        raise ValueError("prompt_batch_size must be positive")
    if config.warmup_iterations < 0:
        raise ValueError("warmup_iterations must be non-negative")
    if config.benchmark_iterations <= 0:
        raise ValueError("benchmark_iterations must be positive")
    if not config.prompts:
        raise ValueError("prompts cannot be empty")
    if config.mlflow_logging_mode not in MLFLOW_LOGGING_MODES:
        raise ValueError(f"mlflow_logging_mode must be one of {', '.join(MLFLOW_LOGGING_MODES)}")
    if config.torch_dtype not in BENCHMARK_TORCH_DTYPES:
        raise ValueError(f"torch_dtype must be one of {', '.join(BENCHMARK_TORCH_DTYPES)}")
    if config.benchmark_data_sharding_mode not in BENCHMARK_DATA_SHARDING_MODES:
        raise ValueError(f"benchmark_data_sharding_mode must be one of {', '.join(BENCHMARK_DATA_SHARDING_MODES)}")
    if config.shard_count <= 0:
        raise ValueError("shard_count must be positive")
    if config.shard_index < 0 or config.shard_index >= config.shard_count:
        raise ValueError("shard_index must be within shard_count")


if __name__ == "__main__":
    raise SystemExit(main())
