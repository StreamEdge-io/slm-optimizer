import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization.qwen_candidate_benchmark import (
    BENCHMARK_DATA_SHARDING_SPLIT,
    QwenCandidateBenchmarkResult,
    QwenCandidateBenchmarkConfig,
    _percentile,
    benchmark_qwen_candidates,
    merge_sharded_benchmark_results,
)


class FakeTensor:
    def __init__(self, rows=1, columns=4):
        self.shape = (rows, columns)

    def to(self, device):
        return self


class FakeTokenizer:
    instances = []
    load_kwargs = []
    call_sizes = []

    @classmethod
    def from_pretrained(cls, candidate_dir, **kwargs):
        cls.load_kwargs.append(kwargs)
        cls.call_sizes = []
        tokenizer = cls()
        tokenizer.padding_side = "right"
        tokenizer.eos_token_id = 151643
        cls.instances.append(tokenizer)
        return tokenizer

    def __call__(self, prompts, return_tensors, padding):
        self.__class__.call_sizes.append(len(tuple(prompts)))
        return {"input_ids": FakeTensor(rows=len(prompts), columns=4)}


class FakeModel:
    load_calls = []
    load_kwargs = []

    @classmethod
    def from_pretrained(cls, candidate_dir, **kwargs):
        cls.load_calls.append(candidate_dir)
        cls.load_kwargs.append(kwargs)
        return cls()

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, **kwargs):
        return FakeTensor(rows=kwargs["input_ids"].shape[0], columns=10)

    def parameters(self):
        return iter((types.SimpleNamespace(dtype="torch.float16"),))


class FailingModel(FakeModel):
    @classmethod
    def from_pretrained(cls, candidate_dir, **kwargs):
        raise RuntimeError("load_failed")


class FakeNoGrad:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return None


class FakeCuda:
    def is_available(self):
        return True

    def reset_peak_memory_stats(self):
        return None

    def synchronize(self):
        return None

    def memory_allocated(self):
        return 64 * 1048576

    def max_memory_allocated(self):
        return 128 * 1048576

    def memory_reserved(self):
        return 256 * 1048576


class FakeTorch:
    cuda = FakeCuda()
    float16 = "torch.float16"
    bfloat16 = "torch.bfloat16"
    float32 = "torch.float32"

    def no_grad(self):
        return FakeNoGrad()


def write_materialization_report(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "run_id": "materialize-run-138",
                "candidates": [
                    {
                        "candidate_id": "fast",
                        "candidate_dir": "/tmp/fast",
                        "artifact_uri": "s3://mlflow/artifacts/fast",
                        "quality": {"heldout_loss": 5.0, "loss_regression": 0.01, "perplexity": 148.4},
                        "validation": {"accepted": True, "required_files_present": True},
                        "mlflow": {"run_id": "candidate-run-fast"},
                    },
                    {
                        "candidate_id": "incomplete",
                        "candidate_dir": "/tmp/incomplete",
                        "artifact_uri": "s3://mlflow/artifacts/incomplete",
                        "quality": {"heldout_loss": 5.5, "loss_regression": 0.10, "perplexity": 244.7},
                        "validation": {"accepted": True, "required_files_present": False},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )


def benchmark_result_fixture(
    *,
    candidate_id: str = "fast",
    prompt_indexes: tuple[int, ...],
    latency_samples: tuple[float, ...],
    generated_tokens: int,
    shard_index: int,
    shard_count: int,
    full_prompt_hash: str,
    benchmark_passed: bool = True,
    failure_modes: tuple[str, ...] = (),
    max_new_tokens: int = 16,
    peak_memory: float = 1024.0,
    quality: dict[str, float] | None = None,
) -> QwenCandidateBenchmarkResult:
    measured_latency = sum(latency_samples)
    return QwenCandidateBenchmarkResult(
        candidate_id=candidate_id,
        candidate_dir=f"/tmp/{candidate_id}",
        artifact_uri=f"s3://mlflow/artifacts/{candidate_id}",
        passed_quality_gate=True,
        benchmark_passed=benchmark_passed,
        latency_p50_seconds=round(_percentile(latency_samples, 50), 6),
        latency_p95_seconds=round(_percentile(latency_samples, 95), 6),
        tokens_per_second=round(generated_tokens / measured_latency, 6),
        generated_tokens=generated_tokens,
        prompt_batch_size=1,
        prompt_batch_count=len(prompt_indexes),
        max_prompt_tokens=11,
        gpu_memory_allocated_mb=peak_memory / 2,
        gpu_memory_peak_mb=peak_memory,
        gpu_memory_model_loaded_mb=peak_memory / 4,
        gpu_memory_model_load_delta_mb=peak_memory / 5,
        gpu_memory_generation_peak_delta_mb=peak_memory / 6,
        gpu_memory_reserved_mb=peak_memory + 256.0,
        gpu_memory_peak_scope="generation_allocator_after_reset",
        load_time_seconds=1.0 + shard_index,
        requested_torch_dtype="float16",
        resolved_torch_dtype="float16",
        device=f"cuda:{shard_index}",
        quality=quality if quality is not None else {"loss_regression": 0.02},
        benchmark_contract={
            "full_prompt_hash": full_prompt_hash,
            "prompt_hash": full_prompt_hash,
            "prompt_indexes": list(prompt_indexes),
            "prompt_count": len(prompt_indexes),
            "prompt_batch_size": 1,
            "prompt_batch_count": len(prompt_indexes),
            "max_prompt_tokens": 11,
            "max_new_tokens": max_new_tokens,
            "warmup_iterations": 1,
            "benchmark_iterations": 3,
            "requested_torch_dtype": "float16",
            "resolved_torch_dtype": "float16",
            "latency_semantics": "per_prompt_generation_complete",
            "benchmark_data_sharding_mode": BENCHMARK_DATA_SHARDING_SPLIT,
            "shard_index": shard_index,
            "shard_count": shard_count,
        },
        failure_modes=failure_modes,
        latency_samples_seconds=latency_samples,
        measured_latency_seconds=measured_latency,
    )


class QwenCandidateBenchmarkTests(unittest.TestCase):
    def test_benchmarks_only_materialized_quality_passing_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "materialization.json"
            output_dir = Path(directory) / "benchmark"
            write_materialization_report(report_path)

            report = benchmark_qwen_candidates(
                QwenCandidateBenchmarkConfig(
                    run_id="benchmark-138",
                    materialization_report_path=report_path,
                    output_dir=output_dir,
                    benchmark_iterations=2,
                    warmup_iterations=1,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
                torch_module=FakeTorch(),
            )
            payload = json.loads((output_dir / "qwen-candidate-benchmark-report.json").read_text(encoding="utf-8"))
            table = (output_dir / "qwen-candidate-tradeoff-table.csv").read_text(encoding="utf-8")

        self.assertEqual(report.benchmarked_count, 1)
        self.assertEqual(report.skipped_count, 1)
        self.assertEqual(report.candidates[0].candidate_id, "fast")
        self.assertEqual(report.candidates[0].rank, 1)
        self.assertGreater(report.candidates[0].tokens_per_second, 0.0)
        self.assertEqual(report.candidates[0].generated_tokens, 24)
        self.assertEqual(report.candidates[0].gpu_memory_peak_mb, 128.0)
        self.assertEqual(report.candidates[0].gpu_memory_model_loaded_mb, 64.0)
        self.assertEqual(report.candidates[0].gpu_memory_generation_peak_delta_mb, 64.0)
        self.assertEqual(report.candidates[0].gpu_memory_reserved_mb, 256.0)
        self.assertEqual(report.candidates[0].requested_torch_dtype, "float16")
        self.assertEqual(report.candidates[0].resolved_torch_dtype, "float16")
        self.assertEqual(payload["candidates"][0]["artifact_uri"], "s3://mlflow/artifacts/fast")
        self.assertEqual(payload["candidates"][0]["generated_tokens"], 24)
        self.assertEqual(payload["candidates"][0]["gpu_memory_peak_scope"], "generation_allocator_after_reset")
        self.assertEqual(payload["candidates"][0]["resolved_torch_dtype"], "float16")
        contract = payload["candidates"][0]["benchmark_contract"]
        self.assertEqual(contract["schema_version"], "qwen-generation-benchmark-contract-v1")
        self.assertEqual(contract["max_new_tokens"], 16)
        self.assertEqual(contract["benchmark_iterations"], 2)
        self.assertEqual(contract["warmup_iterations"], 1)
        self.assertEqual(contract["prompt_batch_size"], 1)
        self.assertEqual(contract["prompt_batch_count"], 2)
        self.assertEqual(contract["max_prompt_tokens"], 4)
        self.assertEqual(contract["latency_semantics"], "per_prompt_generation_complete")
        self.assertEqual(contract["resolved_torch_dtype"], "float16")
        self.assertEqual(contract["tokenizer_padding_side"], "left")
        self.assertEqual(contract["generation_kwargs"], {"pad_token_id": 151643})
        self.assertEqual(len(contract["prompt_hash"]), 64)
        self.assertEqual(contract["benchmark_data_sharding_mode"], "replicate")
        self.assertEqual(contract["shard_index"], 0)
        self.assertEqual(contract["shard_count"], 1)
        self.assertEqual(contract["prompt_indexes"], [0, 1])
        self.assertEqual(contract["full_prompt_hash"], contract["prompt_hash"])
        self.assertEqual(len(payload["candidates"][0]["latency_samples_seconds"]), 4)
        self.assertGreater(payload["candidates"][0]["measured_latency_seconds"], 0.0)
        self.assertIn("candidate_id", table)
        self.assertIn("generated_tokens", table)
        self.assertIn("gpu_memory_model_loaded_mb", table)
        self.assertIn("resolved_torch_dtype", table)
        self.assertIn("benchmark_contract_prompt_hash", table)
        self.assertIn("benchmark_contract_prompt_batch_size", table)
        self.assertIn("benchmark_contract_latency_semantics", table)
        self.assertIn("fast", table)
        self.assertEqual(FakeModel.load_calls[-1], "/tmp/fast")
        self.assertEqual(FakeModel.load_kwargs[-1]["dtype"], "torch.float16")
        self.assertEqual(FakeTokenizer.instances[-1].padding_side, "left")
        self.assertEqual(FakeTokenizer.load_kwargs[-1]["fix_mistral_regex"], True)

    def test_benchmark_contract_records_prompt_shard_metadata(self):
        prompts = ("a", "b")
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "materialization.json"
            output_dir = Path(directory) / "benchmark"
            write_materialization_report(report_path)

            report = benchmark_qwen_candidates(
                QwenCandidateBenchmarkConfig(
                    run_id="benchmark-shard",
                    materialization_report_path=report_path,
                    output_dir=output_dir,
                    prompts=prompts,
                    benchmark_iterations=1,
                    warmup_iterations=0,
                    benchmark_data_sharding_mode=BENCHMARK_DATA_SHARDING_SPLIT,
                    prompt_indexes=(1, 3),
                    full_prompt_hash="f" * 64,
                    shard_index=1,
                    shard_count=2,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
                torch_module=FakeTorch(),
            )

        contract = dict(report.candidates[0].benchmark_contract)
        self.assertEqual(contract["benchmark_data_sharding_mode"], "split")
        self.assertEqual(contract["prompt_indexes"], [1, 3])
        self.assertEqual(contract["full_prompt_hash"], "f" * 64)
        self.assertEqual(contract["shard_index"], 1)
        self.assertEqual(contract["shard_count"], 2)

    def test_merge_sharded_results_matches_serial_reference_for_uneven_shards(self):
        full_hash = "a" * 64
        serial_samples = (0.11, 0.19, 0.23, 0.41, 0.73)
        serial = benchmark_result_fixture(
            prompt_indexes=(0, 1, 2, 3, 4),
            latency_samples=serial_samples,
            generated_tokens=120,
            shard_index=0,
            shard_count=1,
            full_prompt_hash=full_hash,
            peak_memory=2222.0,
            quality={"loss_regression": 0.015, "heldout_loss": 1.23},
        )
        shard0 = benchmark_result_fixture(
            prompt_indexes=(0, 2, 4),
            latency_samples=(0.11, 0.23, 0.73),
            generated_tokens=70,
            shard_index=0,
            shard_count=2,
            full_prompt_hash=full_hash,
            peak_memory=1900.0,
            quality=serial.quality,
        )
        shard1 = benchmark_result_fixture(
            prompt_indexes=(1, 3),
            latency_samples=(0.19, 0.41),
            generated_tokens=50,
            shard_index=1,
            shard_count=2,
            full_prompt_hash=full_hash,
            peak_memory=2222.0,
            quality=serial.quality,
        )

        merged = merge_sharded_benchmark_results((shard0, shard1))
        worker_p95_average = (shard0.latency_p95_seconds + shard1.latency_p95_seconds) / 2.0

        self.assertTrue(merged.benchmark_passed)
        self.assertAlmostEqual(merged.latency_p50_seconds, serial.latency_p50_seconds, delta=1e-6)
        self.assertAlmostEqual(merged.latency_p95_seconds, serial.latency_p95_seconds, delta=1e-6)
        self.assertNotAlmostEqual(merged.latency_p95_seconds, worker_p95_average, delta=1e-6)
        self.assertAlmostEqual(merged.tokens_per_second, serial.tokens_per_second, delta=1e-6)
        self.assertEqual(merged.generated_tokens, serial.generated_tokens)
        self.assertEqual(merged.prompt_batch_count, serial.prompt_batch_count)
        self.assertEqual(merged.max_prompt_tokens, serial.max_prompt_tokens)
        self.assertEqual(merged.gpu_memory_peak_mb, 2222.0)
        self.assertEqual(merged.quality, serial.quality)
        self.assertEqual(merged.benchmark_contract["prompt_indexes"], [0, 1, 2, 3, 4])
        self.assertEqual(merged.benchmark_contract["prompt_count"], 5)
        self.assertEqual(merged.benchmark_contract["shard_count"], 2)
        self.assertEqual(len(merged.benchmark_contract["shards"]), 2)

    def test_merge_sharded_results_rejects_empty_failed_and_incompatible_shards(self):
        full_hash = "b" * 64
        shard0 = benchmark_result_fixture(
            prompt_indexes=(0,),
            latency_samples=(0.10,),
            generated_tokens=10,
            shard_index=0,
            shard_count=2,
            full_prompt_hash=full_hash,
        )
        failed = benchmark_result_fixture(
            prompt_indexes=(1,),
            latency_samples=(0.12,),
            generated_tokens=10,
            shard_index=1,
            shard_count=2,
            full_prompt_hash=full_hash,
            benchmark_passed=False,
            failure_modes=("cuda_oom",),
        )
        mismatched = benchmark_result_fixture(
            prompt_indexes=(1,),
            latency_samples=(0.12,),
            generated_tokens=10,
            shard_index=1,
            shard_count=2,
            full_prompt_hash=full_hash,
            max_new_tokens=32,
        )

        with self.assertRaises(ValueError):
            merge_sharded_benchmark_results(())

        failed_merge = merge_sharded_benchmark_results((shard0, failed))
        self.assertFalse(failed_merge.benchmark_passed)
        self.assertIn("shard_1:cuda_oom", failed_merge.failure_modes)

        mismatched_merge = merge_sharded_benchmark_results((shard0, mismatched))
        self.assertFalse(mismatched_merge.benchmark_passed)
        self.assertIn("shard_1_max_new_tokens_mismatch", mismatched_merge.failure_modes)

    def test_prompt_microbatching_chunks_prompts_and_aggregates_throughput(self):
        prompts = tuple(f"prompt {index}" for index in range(5))
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "materialization.json"
            output_dir = Path(directory) / "benchmark"
            write_materialization_report(report_path)

            report = benchmark_qwen_candidates(
                QwenCandidateBenchmarkConfig(
                    run_id="benchmark-batched",
                    materialization_report_path=report_path,
                    output_dir=output_dir,
                    prompts=prompts,
                    prompt_batch_size=2,
                    benchmark_iterations=2,
                    warmup_iterations=0,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
                torch_module=FakeTorch(),
            )
            payload = json.loads((output_dir / "qwen-candidate-benchmark-report.json").read_text(encoding="utf-8"))

        candidate = report.candidates[0]
        self.assertEqual(FakeTokenizer.call_sizes, [2, 2, 1])
        self.assertEqual(candidate.generated_tokens, 60)
        self.assertEqual(candidate.prompt_batch_size, 2)
        self.assertEqual(candidate.prompt_batch_count, 3)
        self.assertGreater(candidate.tokens_per_second, 0.0)
        contract = payload["candidates"][0]["benchmark_contract"]
        self.assertEqual(contract["prompt_count"], 5)
        self.assertEqual(contract["prompt_batch_size"], 2)
        self.assertEqual(contract["prompt_batch_count"], 3)
        self.assertEqual(contract["latency_semantics"], "per_microbatch_generation_complete")

    def test_large_prompt_set_is_not_tokenized_as_one_gpu_batch(self):
        prompts = tuple(f"prompt {index}" for index in range(576))
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "materialization.json"
            write_materialization_report(report_path)

            report = benchmark_qwen_candidates(
                QwenCandidateBenchmarkConfig(
                    run_id="benchmark-large-prompt-set",
                    materialization_report_path=report_path,
                    output_dir=Path(directory) / "benchmark",
                    prompts=prompts,
                    prompt_batch_size=64,
                    benchmark_iterations=1,
                    warmup_iterations=0,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
                torch_module=FakeTorch(),
            )

        self.assertNotIn(576, FakeTokenizer.call_sizes)
        self.assertEqual(len(FakeTokenizer.call_sizes), 9)
        self.assertEqual(report.candidates[0].prompt_batch_count, 9)

    def test_records_failure_modes_when_benchmarking_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "materialization.json"
            write_materialization_report(report_path)

            report = benchmark_qwen_candidates(
                QwenCandidateBenchmarkConfig(
                    run_id="benchmark-138",
                    materialization_report_path=report_path,
                    output_dir=Path(directory) / "benchmark",
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FailingModel,
                torch_module=FakeTorch(),
            )

        self.assertEqual(report.failed_count, 1)
        self.assertFalse(report.candidates[0].benchmark_passed)
        self.assertIn("load_failed", report.candidates[0].failure_modes[0])

    def test_logs_metrics_to_candidate_mlflow_run_when_available(self):
        mlflow = mock.MagicMock()
        active_run = types.SimpleNamespace(info=types.SimpleNamespace(run_id="candidate-run-fast"))
        mlflow.start_run.return_value.__enter__.return_value = active_run
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": mlflow}):
            report_path = Path(directory) / "materialization.json"
            write_materialization_report(report_path)

            report = benchmark_qwen_candidates(
                QwenCandidateBenchmarkConfig(
                    run_id="benchmark-138",
                    materialization_report_path=report_path,
                    output_dir=Path(directory) / "benchmark",
                    mlflow_tracking_uri="http://mlflow.example:5000",
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
                torch_module=FakeTorch(),
            )

        self.assertEqual(report.candidates[0].mlflow["run_id"], "candidate-run-fast")
        mlflow.start_run.assert_called()
        self.assertEqual(mlflow.start_run.call_args.kwargs["run_id"], "candidate-run-fast")
        logged_metrics = mlflow.log_metrics.call_args.args[0]
        self.assertIn("benchmark.latency_p95_seconds", logged_metrics)
        self.assertIn("benchmark.tokens_per_second", logged_metrics)
        self.assertIn("benchmark.gpu_memory_model_loaded_mb", logged_metrics)
        self.assertIn("benchmark.gpu_memory_generation_peak_delta_mb", logged_metrics)
        self.assertIn("benchmark.prompt_batch_size", logged_metrics)
        self.assertIn("benchmark.prompt_batch_count", logged_metrics)
        self.assertEqual(logged_metrics["benchmark.generated_tokens"], 36.0)
        logged_params = mlflow.log_params.call_args.args[0]
        self.assertEqual(logged_params["benchmark.requested_torch_dtype"], "float16")
        self.assertEqual(logged_params["benchmark.resolved_torch_dtype"], "float16")
        self.assertEqual(logged_params["benchmark.contract.schema_version"], "qwen-generation-benchmark-contract-v1")
        self.assertEqual(logged_params["benchmark.contract.max_new_tokens"], "16")
        self.assertEqual(logged_params["benchmark.contract.prompt_batch_size"], "1")

    def test_caller_owned_mlflow_mode_returns_metrics_without_stage_run(self):
        mlflow = mock.MagicMock()
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": mlflow}):
            report_path = Path(directory) / "materialization.json"
            write_materialization_report(report_path)

            report = benchmark_qwen_candidates(
                QwenCandidateBenchmarkConfig(
                    run_id="benchmark-138",
                    materialization_report_path=report_path,
                    output_dir=Path(directory) / "benchmark",
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    mlflow_logging_mode="caller-owned",
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
                torch_module=FakeTorch(),
            )

        self.assertTrue(report.candidates[0].mlflow["caller_owned"])
        mlflow.start_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
