import sys
import tempfile
import time
import types
import unittest
import csv
import json
import io
import os
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from slm_optimizer.optimization.qwen_multi_objective import (
    FAILED_TRIAL_LATENCY_P95_SECONDS,
    CHECKPOINT_SELECTION_BEST_SO_FAR,
    CHECKPOINT_SELECTION_INTERVAL_ALIGNED,
    FINALIST_SELECTION_QUALITY_FIRST,
    FINALIST_SELECTION_THROUGHPUT_FIRST,
    KD_DEVICE_STRATEGY_AUTO,
    KD_DEVICE_STRATEGY_SINGLE,
    KD_DEVICE_STRATEGY_SPLIT,
    KD_MODE_DISABLED,
    KD_MODE_PRIMITIVE,
    KD_MODE_QWEN_TEACHER_STUDENT,
    KD_OPTIMIZER_ADAMW,
    KD_OPTIMIZER_SGD,
    MATERIALIZATION_POLICY_LEAN,
    MATERIALIZATION_POLICY_PER_TRIAL,
    OBJECTIVE_PRIORITY_MODE_PARETO,
    OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
    OPTUNA_OBJECTIVE_CONFIG_HASH_ATTR,
    PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED,
    PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DISABLED,
    PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE,
    PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_MATERIALIZED_PROBE,
    PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_SEARCH_PROXY,
    PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY,
    PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED,
    PER_TRIAL_QUALITY_GATE_STAGE_POST_MATERIALIZATION,
    REPLAY_SELECTION_MODE_EXPLICIT,
    REPLAY_SELECTION_MODE_HEURISTIC,
    REPLAY_SOURCE_PRIORITY_JOB_DIR_ONLY,
    REPLAY_SOURCE_PRIORITY_JOB_DIR_THEN_MLFLOW,
    REPLAY_SOURCE_PRIORITY_MLFLOW_THEN_JOB_DIR,
    WIDTH_MATERIALIZATION_POLICY_HF_STRUCTURAL,
    WIDTH_MATERIALIZATION_POLICY_SEARCH_SAFE,
    WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
    WIDTH_GROUP_SEARCH_MODE_STRUCTURED,
    QwenMultiObjectiveConfig,
    QwenMultiObjectiveReport,
    QwenMultiObjectiveSearchSpace,
    QwenMultiObjectiveTrialResult,
    QwenReplayConfig,
    QwenStructuredWidthGroupChoice,
    BENCHMARK_WORKER_THREAD_ENV,
    BENCHMARK_DATA_SHARDING_SPLIT,
    BENCHMARK_DATA_SHARDING_REPLICATE,
    BENCHMARK_ISOLATION_CACHE_CLEAR,
    BENCHMARK_ISOLATION_FULL_UNLOAD,
    BENCHMARK_ISOLATION_NONE,
    _AdaptiveRejectDecision,
    _AdaptiveRejectLearningState,
    _AdaptiveSearchWeightState,
    _ReplaySourceReport,
    _adaptive_reject_distribution_rows,
    _adaptive_reject_learning_summary,
    _adaptive_search_weight_rows,
    _adaptive_search_weights_summary,
    _benchmark_worker_failure_result,
    _baseline_objective_quality_score_for_result,
    _benchmark_prompt_shards,
    _benchmark_deferred_per_trial_candidate,
    _benchmark_deferred_per_trial_candidate_serial,
    _benchmark_equivalence_summary,
    _benchmark_report_failure_modes,
    _benchmark_worker_request_payload,
    _benchmark_worker_results_from_payload,
    _config_from_worker_payload,
    _download_replay_trial_quality_artifacts_from_mlflow,
    _effective_finalist_materialization_parallelism,
    _launch_benchmark_worker_subprocess,
    _launch_materialization_worker_subprocess,
    _latency_calibration_analysis,
    _latency_calibration_pair_rows,
    _materialized_heldout_quality_metrics,
    _quality_calibration_analysis,
    _baseline_worker_task_batches,
    _benchmark_isolation_metrics,
    _CheckpointTrigger,
    _align_qwen_kd_logits_and_mask,
    _apply_per_trial_artifact_retention,
    _checkpoint_selection_for_trigger,
    _classify_trial_failure,
    _compute_pareto_front,
    _objective_config_hash,
    _deployment_benchmark_metrics,
    _effective_benchmark_parallelism,
    _effective_benchmark_shard_parallelism,
    _effective_baseline_parallelism,
    _effective_per_trial_quality_gate_stage,
    _effective_search_parallelism,
    _ensure_quality_report_width_group_map,
    _finalist_performance_summary,
    _global_mlp_selection_metadata,
    _log_baseline_to_mlflow,
    _log_trial_to_mlflow,
    _log_report_summary_to_mlflow,
    _mlflow_param_value,
    _mlflow_params_without_immutable_conflicts,
    _mlflow_summary_params,
    _parse_benchmark_gpu_devices,
    _parse_benchmark_isolation_mode,
    _parse_baseline_gpu_devices,
    _parse_discovery_order,
    _parse_kd_gpu_devices,
    _parse_search_gpu_devices,
    _parse_width_group_caps_by_target,
    _move_batch_to_device,
    _move_teacher_logits_to_student_device,
    _materialize_lean_calibration_candidate_worker_batch,
    _materialization_worker_failure_result,
    _materialization_worker_request_payload,
    _materialization_worker_results_from_payload,
    _materialize_lean_finalists,
    _metrics_with_single_latency_calibration,
    _merge_parallel_baseline_metrics,
    _mlflow_summary_metrics,
    _optimizer_exit_decision,
    _optimizer_exit_code,
    _resolve_kd_devices,
    _release_kd_cuda_memory,
    _run_parameters,
    _run_primitive_kd,
    _run_qwen_teacher_student_kd,
    _reuse_baseline_evaluation,
    _trial_result_from_report_payload,
    _trial_deployment_latency_semantics,
    _validate_kd_memory_mode,
    _validate_or_set_optuna_objective_config,
    _prometheus_metrics,
    _qwen_search_worker_main,
    _prepare_replay_quality_dir,
    _pruning_intervention_summary,
    _rank_trials,
    _record_qwen_recipe,
    _with_objective_scores,
    _with_multi_objective_heldout_prompts,
    _resolve_replay_source_report,
    _ReplaySourceReport,
    _replay_source_output_dir,
    _result_with_adaptive_reject_decision,
    _pruning_intervention_summary_with_channel_counts,
    _structured_width_budget,
    _categorical_width_recipe_bundle_catalog,
    _width_recipe_bundle_catalog_summary,
    _width_search_parameters,
    _validate_categorical_width_recipe_contexts,
    _parse_optional_int_env,
    _parse_str_env,
    _parse_width_keep_ratios_by_target,
    _with_structured_width_group_choices,
    _structured_width_group_choices_from_map,
    _search_space_size,
    _attention_width_viability_summary,
    _uniform_attention_width_group_choices,
    _search_space_efficiency_summary,
    _enforce_search_space_efficiency_strict,
    _search_throughput_summary,
    _select_finalist_trial_numbers,
    _select_replay_trial_numbers,
    _search_worker_gpu_assignments,
    _should_apply_benchmark_isolation,
    _use_parallel_benchmarking,
    _use_parallel_baseline,
    _use_parallel_search,
    _validate_config,
    _write_reports,
    main,
    run_qwen_multi_objective_replay,
    run_qwen_multi_objective_trial,
    run_qwen_multi_objective_optimization,
    sample_qwen_multi_objective_params,
)
from slm_optimizer.optimization.qwen_candidate_benchmark import QwenCandidateBenchmarkResult, merge_sharded_benchmark_results
from slm_optimizer.optimization.qwen_tinybenchmarks import TinyBenchmarksReport, TinyBenchmarksTaskScore, run_tinybenchmarks
from slm_optimizer.optimization.qwen_quality_search import _heldout_prompt_hash
from slm_optimizer.optimization.qwen_width_pruning import (
    DISCOVERY_VERSION,
    QwenWidthPruningGroup,
    QwenWidthPruningGroupMap,
    discover_qwen_width_pruning_groups,
)


class FakeTrial:
    def __init__(self):
        self.number = 3
        self.params = {}

    def suggest_int(self, name, low, high):
        self.params[name] = high
        return self.params[name]

    def suggest_categorical(self, name, choices):
        self.params[name] = choices[0]
        return self.params[name]

    def suggest_float(self, name, low, high):
        self.params[name] = low
        return self.params[name]


class ScriptedTrial(FakeTrial):
    def __init__(self, categorical_choices=None, int_choices=None, float_choices=None):
        super().__init__()
        self._categorical_choices = dict(categorical_choices or {})
        self._int_choices = dict(int_choices or {})
        self._float_choices = dict(float_choices or {})

    def suggest_int(self, name, low, high):
        choice = self._int_choices.get(name, high)
        if choice < low or choice > high:
            raise AssertionError(f"{choice!r} is outside {name}: {low!r}..{high!r}")
        self.params[name] = choice
        return choice

    def suggest_categorical(self, name, choices):
        choice = self._categorical_choices.get(name, choices[0])
        if choice not in choices:
            raise AssertionError(f"{choice!r} is not available for {name}: {choices!r}")
        self.params[name] = choice
        return choice

    def suggest_float(self, name, low, high):
        choice = self._float_choices.get(name, low)
        if choice < low or choice > high:
            raise AssertionError(f"{choice!r} is outside {name}: {low!r}..{high!r}")
        self.params[name] = choice
        return choice


class TinyPreflightLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.q_proj = torch.nn.Linear(4, 4, bias=False)
        self.self_attn.k_proj = torch.nn.Linear(4, 4, bias=False)
        self.self_attn.v_proj = torch.nn.Linear(4, 4, bias=False)
        self.self_attn.o_proj = torch.nn.Linear(4, 4, bias=False)
        self.mlp = torch.nn.Module()
        self.mlp.gate_proj = torch.nn.Linear(4, 4, bias=False)
        self.mlp.up_proj = torch.nn.Linear(4, 4, bias=False)
        self.mlp.down_proj = torch.nn.Linear(4, 4, bias=False)


class TinyPreflightQwen(torch.nn.Module):
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(
            num_attention_heads=2,
            num_key_value_heads=2,
            hidden_size=4,
            intermediate_size=4,
        )
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([TinyPreflightLayer()])


class TinyKDTokenizer:
    pad_token_id = 0
    eos_token = "<eos>"
    pad_token = "<pad>"

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def __call__(self, prompts, return_tensors=None, padding=False):
        return {
            "input_ids": torch.tensor([[1, 2, 3], [1, 3, 0], [2, 3, 0]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 0]], dtype=torch.long),
        }


class TinyKDModel(torch.nn.Module):
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(4, 4)
        self.proj = torch.nn.Linear(4, 4)

    def forward(self, input_ids, attention_mask=None):
        return types.SimpleNamespace(logits=self.proj(self.embedding(input_ids)))

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "tiny-kd-model.txt").write_text("saved", encoding="utf-8")


class FakeLogits:
    def __init__(self, elements=12, element_size=2):
        self.device = "teacher"
        self._elements = elements
        self._element_size = element_size

    def to(self, device, non_blocking=False):
        self.device = device
        self.non_blocking = non_blocking
        return self

    def numel(self):
        return self._elements

    def element_size(self):
        return self._element_size


class FakeMutableBatchEncoding(dict):
    def to(self, device):
        for key, value in self.items():
            if hasattr(value, "to"):
                self[key] = value.to(device)
        return self


class FakeCudaRuntime:
    def __init__(self, available=True, device_count=2):
        self._available = available
        self._device_count = device_count

    def is_available(self):
        return self._available

    def device_count(self):
        return self._device_count


class FakeTorchRuntime:
    def __init__(self, available=True, device_count=2):
        self.cuda = FakeCudaRuntime(available=available, device_count=device_count)


class ResidentLeanTokenizer:
    load_count = 0
    pad_token_id = 0

    def __init__(self):
        self.padding_side = "right"

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.load_count += 1
        return cls()

    def __call__(self, prompts, return_tensors=None, padding=False):
        batch = len(tuple(prompts))
        return {
            "input_ids": torch.ones(batch, 4, dtype=torch.long),
            "attention_mask": torch.ones(batch, 4, dtype=torch.long),
        }


class ResidentLeanQwen(torch.nn.Module):
    load_count = 0
    last_instance = None

    def __init__(self):
        super().__init__()
        self.forward_count = 0
        self.config = types.SimpleNamespace(
            num_attention_heads=2,
            num_key_value_heads=2,
            hidden_size=4,
            intermediate_size=4,
        )
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([TinyPreflightLayer(), TinyPreflightLayer()])

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.load_count += 1
        cls.last_instance = cls()
        return cls.last_instance

    def forward(self, **kwargs):
        self.forward_count += 1
        losses = (1.0, 1.02, 1.03, 1.04)
        index = min(self.forward_count - 1, len(losses) - 1)
        return types.SimpleNamespace(loss=torch.tensor(losses[index]))

    def generate(self, **kwargs):
        input_ids = kwargs["input_ids"]
        return torch.ones(input_ids.shape[0], input_ids.shape[1] + 2, dtype=torch.long)


def fake_quality_report(loss_regression: float, *, search_latency: float | None = None):
    search_latency = search_latency if search_latency is not None else 0.1 + loss_regression
    return types.SimpleNamespace(
        failure_modes=(),
        accepted_count=1,
        wall_clock_seconds=1.0 + loss_regression,
        candidates=(
            types.SimpleNamespace(
                accepted=True,
                loss_regression=loss_regression,
                heldout_loss=1.0 + loss_regression,
                perplexity=2.8,
                search_latency_p50_seconds=search_latency,
                search_latency_p95_seconds=search_latency,
                search_tokens_per_second=100.0,
                search_benchmark_iterations=3,
                search_benchmark_warmup_iterations=1,
            ),
        ),
    )


def fake_rejected_quality_report():
    return types.SimpleNamespace(
        failure_modes=(),
        accepted_count=0,
        wall_clock_seconds=1.0,
        candidates=(
            types.SimpleNamespace(
                accepted=False,
                loss_regression=1.0,
                heldout_loss=2.0,
                perplexity=7.4,
                search_latency_p50_seconds=0.5,
                search_latency_p95_seconds=0.5,
                search_tokens_per_second=100.0,
                search_benchmark_iterations=3,
                search_benchmark_warmup_iterations=1,
                search_generated_tokens=0,
                search_latency_skipped=True,
                search_latency_skip_reason="quality_gate_rejected",
            ),
        ),
    )


def qwen_report_with_trials(trials, **overrides):
    defaults = {
        "run_id": "adaptive-report",
        "study_name": "adaptive-report",
        "directions": ("maximize", "minimize"),
        "trial_count": len(trials),
        "completed_count": sum(1 for trial in trials if trial.state == "COMPLETE"),
        "failed_count": sum(1 for trial in trials if trial.state not in {"COMPLETE", "PRUNED"}),
        "pareto_count": 0,
        "unique_candidate_count": len(trials),
        "duplicate_candidate_count": 0,
        "duplicate_pruned_count": 0,
        "pruned_count": sum(1 for trial in trials if trial.state == "PRUNED"),
        "exhausted_search_space": False,
        "requested_duration_seconds": None,
        "effective_duration_gate": None,
        "stop_reason": "trial_count_reached",
        "wall_clock_seconds": 1.0,
        "materialization_policy": MATERIALIZATION_POLICY_LEAN,
        "finalist_top_k": 3,
        "finalist_selection_mode": FINALIST_SELECTION_QUALITY_FIRST,
        "search_gpu_devices": (),
        "search_parallelism": 1,
        "baseline_gpu_devices": (),
        "baseline_max_parallelism": 1,
        "benchmark_gpu_devices": (),
        "benchmark_max_parallelism": 1,
        "finalist_materialization_parallelism": 1,
        "kd_gpu_devices": (),
        "pareto_finalist_top_k": None,
        "kd_mode": KD_MODE_QWEN_TEACHER_STUDENT,
        "kd_epochs": 100,
        "pareto_retained_count": 0,
        "pareto_skipped_count": 0,
        "extra_quality_finalist_count": 0,
        "latency_calibration_enabled": False,
        "latency_calibration_count": 0,
        "min_free_disk_gb": 50.0,
        "trials": tuple(trials),
    }
    defaults.update(overrides)
    return QwenMultiObjectiveReport(**defaults)


class FakeResidentQualityEvaluator:
    def __init__(self, results, *, width_group_map=None):
        if isinstance(results, BaseException):
            self._results = results
        elif isinstance(results, (list, tuple)):
            self._results = list(results)
        else:
            self._results = [results]
        self.width_group_map = width_group_map
        self.evaluate = mock.MagicMock(side_effect=self._evaluate)

    def _evaluate(self, config):
        if isinstance(self._results, BaseException):
            raise self._results
        if len(self._results) == 1:
            return self._results[0]
        return self._results.pop(0)


def _benchmark_result_for_merge(
    *,
    candidate_id: str,
    device: str,
    prompt_indexes: tuple[int, ...],
    full_prompt_hash: str,
    latency_samples: tuple[float, ...],
    generated_tokens: int,
    measured_latency: float,
    shard_index: int,
    shard_count: int,
    prompt_batch_count: int,
    peak_memory: float,
) -> QwenCandidateBenchmarkResult:
    return QwenCandidateBenchmarkResult(
        candidate_id=candidate_id,
        candidate_dir=f"/tmp/{candidate_id}",
        artifact_uri=f"file:///tmp/{candidate_id}",
        passed_quality_gate=True,
        benchmark_passed=True,
        latency_p50_seconds=0.0,
        latency_p95_seconds=0.0,
        tokens_per_second=0.0,
        generated_tokens=generated_tokens,
        prompt_batch_size=1,
        prompt_batch_count=prompt_batch_count,
        max_prompt_tokens=8,
        gpu_memory_allocated_mb=peak_memory / 2,
        gpu_memory_peak_mb=peak_memory,
        gpu_memory_model_loaded_mb=peak_memory / 3,
        gpu_memory_model_load_delta_mb=peak_memory / 4,
        gpu_memory_generation_peak_delta_mb=peak_memory / 5,
        gpu_memory_reserved_mb=peak_memory + 100.0,
        gpu_memory_peak_scope="generation_allocator_after_reset",
        load_time_seconds=1.0 + shard_index,
        requested_torch_dtype="float16",
        resolved_torch_dtype="float16",
        device=device,
        quality={"loss_regression": 0.1},
        benchmark_contract={
            "full_prompt_hash": full_prompt_hash,
            "prompt_hash": full_prompt_hash,
            "prompt_indexes": list(prompt_indexes),
            "prompt_count": len(prompt_indexes),
            "prompt_batch_size": 1,
            "prompt_batch_count": prompt_batch_count,
            "max_prompt_tokens": 8,
            "max_new_tokens": 16,
            "warmup_iterations": 1,
            "benchmark_iterations": 3,
            "requested_torch_dtype": "float16",
            "resolved_torch_dtype": "float16",
            "latency_semantics": "per_prompt_generation_complete",
            "benchmark_data_sharding_mode": BENCHMARK_DATA_SHARDING_SPLIT,
            "shard_index": shard_index,
            "shard_count": shard_count,
        },
        latency_samples_seconds=latency_samples,
        measured_latency_seconds=measured_latency,
    )


class QwenMultiObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._heldout_prompt_tmp = tempfile.TemporaryDirectory()
        cls.heldout_prompt_file = Path(cls._heldout_prompt_tmp.name) / "heldout.txt"
        cls.heldout_prompt_file.write_text("multi objective heldout prompt\n", encoding="utf-8")
        cls._previous_heldout_prompt_env = os.environ.get("SLM_QWEN_HELDOUT_PROMPT_FILE")
        cls._previous_prompt_source_env = os.environ.get("SLM_QWEN_PROMPT_SOURCE")
        os.environ["SLM_QWEN_HELDOUT_PROMPT_FILE"] = str(cls.heldout_prompt_file)
        os.environ["SLM_QWEN_PROMPT_SOURCE"] = "prompt_file"

    @classmethod
    def tearDownClass(cls):
        if cls._previous_heldout_prompt_env is None:
            os.environ.pop("SLM_QWEN_HELDOUT_PROMPT_FILE", None)
        else:
            os.environ["SLM_QWEN_HELDOUT_PROMPT_FILE"] = cls._previous_heldout_prompt_env
        if cls._previous_prompt_source_env is None:
            os.environ.pop("SLM_QWEN_PROMPT_SOURCE", None)
        else:
            os.environ["SLM_QWEN_PROMPT_SOURCE"] = cls._previous_prompt_source_env
        cls._heldout_prompt_tmp.cleanup()
        super().tearDownClass()

    def setUp(self):
        baseline_patch = mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_baseline_evaluation",
            return_value={},
        )
        baseline_patch.start()
        self.addCleanup(baseline_patch.stop)

    def _report_for_exit_code(
        self,
        *,
        completed_count: int,
        failed_trials: tuple[QwenMultiObjectiveTrialResult, ...],
        stop_reason: str = "trial_count_reached",
        fail_hard_on_candidate_failures: bool = False,
    ) -> QwenMultiObjectiveReport:
        complete_trials = tuple(
            QwenMultiObjectiveTrialResult(
                trial_number=index,
                candidate_id=f"complete-{index}",
                params={},
                benchmark_score=1.0,
                latency_p95_seconds=1.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
            )
            for index in range(completed_count)
        )
        trials = (*complete_trials, *failed_trials)
        return QwenMultiObjectiveReport(
            run_id="exit-code",
            study_name="exit-code",
            directions=("maximize", "minimize"),
            trial_count=len(trials),
            completed_count=completed_count,
            failed_count=len(failed_trials),
            pareto_count=0,
            unique_candidate_count=len(trials),
            duplicate_candidate_count=0,
            duplicate_pruned_count=0,
            pruned_count=0,
            exhausted_search_space=False,
            requested_duration_seconds=None,
            effective_duration_gate=None,
            stop_reason=stop_reason,
            wall_clock_seconds=1.0,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_top_k=1,
            search_gpu_devices=(),
            search_parallelism=1,
            baseline_gpu_devices=(),
            baseline_max_parallelism=1,
            benchmark_gpu_devices=(),
            benchmark_max_parallelism=1,
            pareto_finalist_top_k=0,
            kd_mode=KD_MODE_DISABLED,
            kd_epochs=0,
            pareto_retained_count=0,
            pareto_skipped_count=0,
            extra_quality_finalist_count=0,
            latency_calibration_enabled=True,
            latency_calibration_count=1,
            fail_hard_on_candidate_failures=fail_hard_on_candidate_failures,
            trials=trials,
        )

    def test_samples_qwen_trial_parameters(self):
        params = sample_qwen_multi_objective_params(
            FakeTrial(),
            QwenMultiObjectiveSearchSpace(depth_layer_min=20, depth_layer_max=24, width_keep_ratios=(1.0,)),
        )

        self.assertEqual(params["recipe_id"], "depth=20|width=1.0|targets=self_attn,mlp")
        self.assertEqual(params["depth_layer"], 20)
        self.assertEqual(params["depth_layers"], (20,))
        self.assertEqual(params["width_keep_ratio"], 1.0)
        self.assertEqual(params["width_targets"], ("self_attn", "mlp"))

    def test_samples_multi_layer_depth_candidates(self):
        params = sample_qwen_multi_objective_params(
            FakeTrial(),
            QwenMultiObjectiveSearchSpace(depth_layer_min=20, depth_layer_max=24, depth_layer_counts=(2,)),
        )

        self.assertEqual(params["depth_removed_layer_count"], 2)
        self.assertEqual(params["recipe_id"], "depth=20,21|width=1.0|targets=self_attn,mlp")
        self.assertEqual(params["depth_layers"], (20, 21))

    def test_samples_structured_width_group_variables(self):
        trial = FakeTrial()
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=22,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.95,),
                width_targets=("self_attn", "mlp"),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("layer21-mlp-channel0", 21, "mlp", 1),
                ),
                width_group_layer_min=20,
                width_group_layer_max=20,
                width_group_targets=("self_attn",),
                width_group_max_groups_per_trial=1,
            ),
        )

        self.assertNotIn("recipe_id", trial.params)
        self.assertEqual(trial.params["width_target_family"], "self_attn")
        self.assertEqual(trial.params["width_layer_index__target_self_attn"], 20)
        self.assertEqual(trial.params["width_group_combo_index__target_self_attn__layer_20__count_1"], 0)
        self.assertTrue(params["width_structured"])
        self.assertEqual(params["width_group_count"], 1)
        self.assertEqual(params["width_group_ids"], ("layer20-attn-head0",))
        self.assertEqual(params["recipe_id"], "depth=22|width=0.95|targets=self_attn,mlp|groups=layer20-attn-head0")

    def test_pruning_intervention_summary_reports_width_group_ids(self):
        summary = _pruning_intervention_summary(
            {
                "depth_layers": (20, 21),
                "width_keep_ratio": 0.95,
                "width_target_family": "mlp",
                "width_group_count": 2,
                "width_group_ids": ("layer20-mlp-channel0", "layer21-mlp-channel1"),
            }
        )

        self.assertEqual(
            summary,
            "depth layers 20,21; width mlp keep 0.95 group_ids [layer20-mlp-channel0, layer21-mlp-channel1]",
        )

    def test_pruning_intervention_summary_falls_back_to_width_group_count(self):
        summary = _pruning_intervention_summary(
            {
                "depth_layers": (20,),
                "width_keep_ratio": 0.95,
                "width_target_family": "self_attn",
                "width_group_count": 1,
            }
        )

        self.assertEqual(summary, "depth layers 20; width attn keep 0.95 1 group")

    def test_structured_width_group_sampling_is_stable_for_fixed_trial(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.95,),
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                QwenStructuredWidthGroupChoice("layer20-attn-head1", 20, "self_attn", 1),
                QwenStructuredWidthGroupChoice("layer20-attn-head2", 20, "self_attn", 2),
            ),
        )

        first = sample_qwen_multi_objective_params(FakeTrial(), search_space)
        second = sample_qwen_multi_objective_params(FakeTrial(), search_space)

        self.assertEqual(first["width_group_ids"], second["width_group_ids"])
        self.assertEqual(first["recipe_id"], second["recipe_id"])

    def test_structured_width_group_sampling_selects_without_replacement(self):
        trial = FakeTrial()
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=20,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.1,),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("layer20-attn-head1", 20, "self_attn", 1),
                ),
                width_group_max_groups_per_trial=2,
            ),
        )

        self.assertEqual(trial.params["width_group_combo_index__target_self_attn__layer_20__count_2"], 0)
        self.assertEqual(params["width_group_count"], 2)
        self.assertEqual(params["width_group_ids"], ("layer20-attn-head0", "layer20-attn-head1"))
        self.assertEqual(params["width_budget_target_affected_channels"], 2)
        self.assertEqual(params["width_budget_realized_affected_channels"], 2)
        self.assertFalse(params["width_budget_cap_applied"])

    def test_structured_width_group_slots_can_span_targets_and_layers(self):
        trial = ScriptedTrial(
            int_choices={
                "width_group_slot_1_target_family__index": 1,
                "width_group_slot_1_layer_index__target_self_attn__index": 0,
                "width_group_slot_1_group_id__target_self_attn__layer_20__index": 0,
                "width_group_slot_2_target_family__index": 0,
                "width_group_slot_2_layer_index__target_mlp__index": 0,
                "width_group_slot_2_group_id__target_mlp__layer_21__index": 0,
            }
        )
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=21,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.1,),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("layer21-mlp-channel0", 21, "mlp", 1),
                ),
                width_group_max_groups_per_trial=2,
                width_group_slots_enabled=True,
            ),
        )

        self.assertEqual(params["width_group_ids"], ("layer20-attn-head0", "layer21-mlp-channel0"))
        self.assertEqual(params["width_group_count"], 2)
        self.assertEqual(params["width_group_slot_count"], 2)
        self.assertEqual(params["width_target_family"], "multiple")
        self.assertIsNone(params["width_layer_index"])
        self.assertEqual(params["width_budget_realized_affected_channels"], 2)
        self.assertIn("width_group_slot_1_target_family", trial.params)
        self.assertEqual(trial.params["width_group_slot_1_target_family__index"], 1)
        self.assertIn("width_group_slot_2_target_family", trial.params)
        self.assertEqual(trial.params["width_group_slot_2_target_family__index"], 0)

    def test_structured_width_group_slots_filter_overlapping_expanded_attention_choices(self):
        trial = ScriptedTrial(
            int_choices={
                "width_group_slot_1_target_family__index": 0,
                "width_group_slot_1_layer_index__target_self_attn__index": 0,
                "width_group_slot_1_group_id__target_self_attn__layer_-1__index": 0,
            }
        )
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=20,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.1,),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice(
                        "uniform-attn-heads-per-layer-2",
                        -1,
                        "self_attn",
                        0,
                        affected_channel_count=4,
                        expanded_group_ids=("layer20-attn-head0", "layer20-attn-head1"),
                        metadata={
                            "uniform_attention": True,
                            "heads_removed_per_layer": 2,
                            "selection_strategy": "weight_magnitude",
                        },
                    ),
                    QwenStructuredWidthGroupChoice(
                        "layer20.self_attn.gqa_kv_unit0",
                        20,
                        "self_attn",
                        1,
                        affected_channel_count=2,
                        expanded_group_ids=("layer20-attn-head0", "layer20-attn-head1"),
                        metadata={
                            "layer_local_attention": True,
                            "attention_choice_mode": "gqa_layer_local_structural_attention",
                            "heads_removed": 2,
                            "selection_strategy": "weight_magnitude",
                        },
                    ),
                ),
                width_group_max_groups_per_trial=2,
                width_group_slots_enabled=True,
            ),
        )

        self.assertEqual(params["width_group_choice_ids"], ("uniform-attn-heads-per-layer-2",))
        self.assertEqual(params["width_group_ids"], ("layer20-attn-head0", "layer20-attn-head1"))
        self.assertEqual(params["width_group_slot_count"], 1)
        self.assertTrue(params["width_uniform_attention_pruning"])
        self.assertFalse(params["width_layer_local_attention_pruning"])
        self.assertNotIn("width_group_slot_2_target_family", trial.params)

    def test_structured_width_group_slots_use_canonical_unordered_recipe_identity(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.1,),
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 1),
            ),
            width_group_max_groups_per_trial=2,
            width_group_slots_enabled=True,
        )
        first = sample_qwen_multi_objective_params(
            ScriptedTrial(
                int_choices={
                    "width_group_slot_1_target_family__index": 1,
                    "width_group_slot_1_layer_index__target_self_attn__index": 0,
                    "width_group_slot_1_group_id__target_self_attn__layer_20__index": 0,
                    "width_group_slot_2_target_family__index": 0,
                    "width_group_slot_2_layer_index__target_mlp__index": 0,
                    "width_group_slot_2_group_id__target_mlp__layer_20__index": 0,
                }
            ),
            search_space,
        )
        second = sample_qwen_multi_objective_params(
            ScriptedTrial(
                int_choices={
                    "width_group_slot_1_target_family__index": 0,
                    "width_group_slot_1_layer_index__target_mlp__index": 0,
                    "width_group_slot_1_group_id__target_mlp__layer_20__index": 0,
                    "width_group_slot_2_target_family__index": 0,
                    "width_group_slot_2_layer_index__target_self_attn__index": 0,
                    "width_group_slot_2_group_id__target_self_attn__layer_20__index": 0,
                }
            ),
            search_space,
        )

        self.assertEqual(first["width_group_ids"], second["width_group_ids"])
        self.assertEqual(first["recipe_id"], second["recipe_id"])
        seen = {first["recipe_id"]}
        record = _record_qwen_recipe(second, seen, search_space)
        self.assertTrue(record.duplicate)

    def test_structured_width_group_slots_do_not_resample_selected_group(self):
        params = sample_qwen_multi_objective_params(
            ScriptedTrial(
                int_choices={
                    "width_group_slot_1_target_family__index": 0,
                    "width_group_slot_1_layer_index__target_mlp__index": 0,
                    "width_group_slot_1_group_id__target_mlp__layer_20__index": 0,
                    "width_group_slot_2_target_family__index": 0,
                    "width_group_slot_2_layer_index__target_mlp__index": 0,
                    "width_group_slot_2_group_id__target_mlp__layer_20__index": 0,
                }
            ),
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=20,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.1,),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 0),
                    QwenStructuredWidthGroupChoice("layer20-mlp-channel1", 20, "mlp", 1),
                ),
                width_group_max_groups_per_trial=2,
                width_group_slots_enabled=True,
            )
        )

        self.assertEqual(params["width_group_ids"], ("layer20-mlp-channel0", "layer20-mlp-channel1"))

    def test_structured_width_group_budget_is_derived_from_keep_ratio(self):
        trial = ScriptedTrial(
            int_choices={
                "width_group_combo_index__target_mlp__layer_20__count_1": 0,
            }
        )
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=20,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.95,),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 0, affected_channel_count=3),
                    QwenStructuredWidthGroupChoice("layer20-mlp-channel1", 20, "mlp", 1, affected_channel_count=1),
                    QwenStructuredWidthGroupChoice("layer20-mlp-channel2", 20, "mlp", 2, affected_channel_count=1),
                ),
                width_group_max_groups_per_trial=3,
            ),
        )

        self.assertEqual(params["width_group_count"], 1)
        self.assertAlmostEqual(params["width_prune_ratio_requested"], 0.05)
        self.assertEqual(params["width_budget_total_affected_channels"], 5)
        self.assertEqual(params["width_budget_target_affected_channels"], 1)
        self.assertEqual(params["width_budget_target_group_count"], 1)
        self.assertEqual(params["width_budget_realized_group_count"], 1)
        self.assertEqual(params["width_budget_realized_affected_channels"], 3)
        self.assertEqual(params["width_budget_group_count_cap"], 3)
        self.assertFalse(params["width_budget_cap_applied"])

    def test_structured_width_group_budget_records_cap_effect(self):
        params = sample_qwen_multi_objective_params(
            FakeTrial(),
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=20,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.1,),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 0),
                    QwenStructuredWidthGroupChoice("layer20-mlp-channel1", 20, "mlp", 1),
                    QwenStructuredWidthGroupChoice("layer20-mlp-channel2", 20, "mlp", 2),
                ),
                width_group_max_groups_per_trial=1,
            ),
        )

        self.assertEqual(params["width_budget_target_group_count"], 3)
        self.assertEqual(params["width_budget_realized_group_count"], 1)
        self.assertTrue(params["width_budget_cap_applied"])

    def test_target_specific_width_keep_ratio_samples_target_ratio(self):
        trial = ScriptedTrial(
            categorical_choices={
                "width_target_family": "mlp",
                "width_keep_ratio__target_mlp": 0.9,
                "width_layer_index__target_mlp": 20,
            },
            int_choices={
                "width_group_combo_index__target_mlp__layer_20__count_1": 0,
            },
        )
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=20,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.95,),
                width_keep_ratios_by_target={"self_attn": (0.99,), "mlp": (0.9,)},
                width_targets=("self_attn", "mlp"),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 1),
                ),
                width_group_max_groups_per_trial=1,
            ),
        )

        self.assertEqual(params["width_keep_ratio"], 0.9)
        self.assertEqual(params["width_keep_ratio_source"], "target")
        self.assertEqual(params["width_keep_ratio_target_family"], "mlp")
        self.assertEqual(params["width_keep_ratio_by_target"], {"mlp": 0.9})
        self.assertEqual(params["width_targets"], ("mlp",))
        self.assertEqual(params["width_group_ids"], ("layer20-mlp-channel0",))
        self.assertIn("targets=mlp", params["recipe_id"])
        self.assertIn("width_source=target|width_target=mlp", params["recipe_id"])
        self.assertNotIn("width_keep_ratio", trial.params)
        self.assertEqual(trial.params["width_keep_ratio__target_mlp"], 0.9)

    def test_target_specific_width_keep_ratio_falls_back_to_global_ratio_for_unlisted_target(self):
        trial = ScriptedTrial(
            categorical_choices={
                "width_target_family": "self_attn",
                "width_keep_ratio__target_self_attn": 0.95,
                "width_layer_index__target_self_attn": 20,
            },
            int_choices={
                "width_group_combo_index__target_self_attn__layer_20__count_1": 0,
            },
        )
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=20,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.95,),
                width_keep_ratios_by_target={"mlp": (0.9,)},
                width_targets=("self_attn", "mlp"),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 1),
                ),
                width_group_max_groups_per_trial=1,
            ),
        )

        self.assertEqual(params["width_keep_ratio"], 0.95)
        self.assertEqual(params["width_keep_ratio_by_target"], {"self_attn": 0.95})
        self.assertEqual(params["width_targets"], ("self_attn",))
        self.assertEqual(params["width_group_ids"], ("layer20-attn-head0",))

    def test_target_specific_width_keep_ratio_dedup_distinguishes_target_family(self):
        attn_params = sample_qwen_multi_objective_params(
            ScriptedTrial(
                categorical_choices={
                    "width_target_family": "self_attn",
                    "width_keep_ratio__target_self_attn": 0.95,
                    "width_layer_index__target_self_attn": 20,
                },
                int_choices={"width_group_combo_index__target_self_attn__layer_20__count_1": 0},
            ),
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=20,
                depth_layer_counts=(1,),
                width_keep_ratios_by_target={"self_attn": (0.95,), "mlp": (0.95,)},
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("shared-attn", 20, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("shared-mlp", 20, "mlp", 1),
                ),
            ),
        )
        mlp_params = sample_qwen_multi_objective_params(
            ScriptedTrial(
                categorical_choices={
                    "width_target_family": "mlp",
                    "width_keep_ratio__target_mlp": 0.95,
                    "width_layer_index__target_mlp": 20,
                },
                int_choices={"width_group_combo_index__target_mlp__layer_20__count_1": 0},
            ),
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=20,
                depth_layer_counts=(1,),
                width_keep_ratios_by_target={"self_attn": (0.95,), "mlp": (0.95,)},
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("shared-attn", 20, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("shared-mlp", 20, "mlp", 1),
                ),
            ),
        )

        self.assertNotEqual(attn_params["recipe_id"], mlp_params["recipe_id"])
        seen = {attn_params["recipe_id"]}
        record = _record_qwen_recipe(mlp_params, seen, QwenMultiObjectiveSearchSpace())
        self.assertFalse(record.duplicate)

    def test_structured_width_group_budget_avoids_float_overcount(self):
        choices = tuple(
            QwenStructuredWidthGroupChoice(f"layer20-mlp-channel{index}", 20, "mlp", index)
            for index in range(100)
        )

        five_percent_budget = _structured_width_budget(0.95, choices, max_groups_per_trial=100)
        one_percent_budget = _structured_width_budget(0.99, choices, max_groups_per_trial=100)

        self.assertEqual(five_percent_budget["target_affected_channels"], 5)
        self.assertEqual(five_percent_budget["target_group_count"], 5)
        self.assertEqual(one_percent_budget["target_affected_channels"], 1)
        self.assertEqual(one_percent_budget["target_group_count"], 1)

    def test_structured_width_group_sampling_uses_stable_optuna_distributions(self):
        try:
            import optuna
        except ModuleNotFoundError:
            self.skipTest("optuna is not installed")

        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=22,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.95,),
            width_targets=("self_attn", "mlp"),
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                QwenStructuredWidthGroupChoice("layer21-mlp-channel0", 21, "mlp", 1),
            ),
            width_group_max_groups_per_trial=1,
        )
        study = optuna.create_study(directions=["maximize", "minimize"])
        study.enqueue_trial(
            {
                "depth_removed_layer_count": 1,
                "depth_layer": 20,
                "width_keep_ratio": 0.95,
                "width_target_family": "self_attn",
                "width_layer_index__target_self_attn": 20,
                "width_group_combo_index__target_self_attn__layer_20__count_1": 0,
            }
        )
        study.enqueue_trial(
            {
                "depth_removed_layer_count": 1,
                "depth_layer": 20,
                "width_keep_ratio": 0.95,
                "width_target_family": "mlp",
                "width_layer_index__target_mlp": 21,
                "width_group_combo_index__target_mlp__layer_21__count_1": 0,
            }
        )

        def objective(trial):
            params = sample_qwen_multi_objective_params(trial, search_space)
            self.assertIn(params["width_group_ids"][0], {"layer20-attn-head0", "layer21-mlp-channel0"})
            return 1.0, 1.0

        study.optimize(objective, n_trials=2)

        self.assertEqual(len(study.trials), 2)
        self.assertTrue(all(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials))

    def test_structured_width_group_combo_index_selects_canonical_group_set(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.1,),
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                QwenStructuredWidthGroupChoice("layer20-attn-head1", 20, "self_attn", 1),
                QwenStructuredWidthGroupChoice("layer20-attn-head2", 20, "self_attn", 2),
            ),
            width_group_max_groups_per_trial=2,
        )

        params = sample_qwen_multi_objective_params(
            ScriptedTrial(
                int_choices={
                    "width_group_combo_index__target_self_attn__layer_20__count_2": 2,
                }
            ),
            search_space,
        )

        self.assertEqual(params["width_group_ids"], ("layer20-attn-head1", "layer20-attn-head2"))
        self.assertEqual(params["recipe_id"], "depth=20|width=0.1|targets=self_attn,mlp|groups=layer20-attn-head1,layer20-attn-head2")

    def test_width_group_weight_magnitude_scoring_ranks_and_filters_choices(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version=DISCOVERY_VERSION,
            width_targets=("self_attn", "mlp"),
            layers=(20, 21),
            groups=(
                QwenWidthPruningGroup(
                    "attn-low",
                    20,
                    "self_attn",
                    "attention_head",
                    ("model.layers.20.self_attn.q_proj",),
                    (0,),
                    score=0.1,
                ),
                QwenWidthPruningGroup(
                    "attn-high",
                    20,
                    "self_attn",
                    "attention_head",
                    ("model.layers.20.self_attn.k_proj",),
                    (1,),
                    score=0.9,
                ),
                QwenWidthPruningGroup(
                    "attn-mid",
                    20,
                    "self_attn",
                    "attention_head",
                    ("model.layers.20.self_attn.v_proj",),
                    (2,),
                    score=0.4,
                ),
                QwenWidthPruningGroup(
                    "mlp-only",
                    21,
                    "mlp",
                    "mlp_channel",
                    ("model.layers.21.mlp.gate_proj",),
                    (3,),
                    score=0.2,
                ),
            ),
        )

        choices = _structured_width_group_choices_from_map(
            QwenMultiObjectiveConfig(
                width_group_score_strategy="weight_magnitude",
                width_group_score_top_k_per_bucket=2,
            ),
            group_map,
        )

        self.assertEqual([choice.group_id for choice in choices], ["attn-high", "attn-mid", "mlp-only"])
        self.assertEqual([choice.ordinal for choice in choices], [0, 1, 0])
        self.assertEqual([choice.score_rank for choice in choices], [1, 2, 1])
        self.assertEqual([choice.score for choice in choices], [0.9, 0.4, 0.2])

    def test_weight_magnitude_scoring_rejects_unscored_group_maps(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version=DISCOVERY_VERSION,
            width_targets=("self_attn",),
            layers=(20,),
            groups=(
                QwenWidthPruningGroup(
                    "attn-unscored",
                    20,
                    "self_attn",
                    "attention_head",
                    ("model.layers.20.self_attn.q_proj",),
                    (0,),
                ),
            ),
        )

        with self.assertRaisesRegex(ValueError, "requires scored width groups"):
            _structured_width_group_choices_from_map(
                QwenMultiObjectiveConfig(
                    width_group_score_strategy="weight_magnitude",
                    width_group_score_top_k_per_bucket=1,
                ),
                group_map,
            )

    def test_hf_structural_width_policy_filters_sparse_attention_groups(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version=DISCOVERY_VERSION,
            width_targets=("self_attn", "mlp"),
            layers=(20,),
            groups=(
                QwenWidthPruningGroup(
                    "attn-head",
                    20,
                    "self_attn",
                    "attention_head",
                    ("model.layers.20.self_attn.q_proj",),
                    (0,),
                ),
                QwenWidthPruningGroup(
                    "mlp-channel",
                    20,
                    "mlp",
                    "mlp_intermediate_channel",
                    ("model.layers.20.mlp.gate_proj",),
                    (0,),
                ),
            ),
        )

        config = _with_structured_width_group_choices(QwenMultiObjectiveConfig(), group_map)

        self.assertEqual(config.width_materialization_policy, WIDTH_MATERIALIZATION_POLICY_HF_STRUCTURAL)
        self.assertEqual(len(config.search_space.width_group_choices), 1)
        self.assertTrue(config.search_space.width_group_choices[0].group_id.startswith("global-mlp-rank1"))
        self.assertEqual(config.search_space.width_group_choices[0].expanded_group_ids, ("mlp-channel",))
        self.assertEqual(config.width_materialization_filter_summary["raw_choice_count"], 2)
        self.assertEqual(config.width_materialization_filter_summary["filtered_choice_count"], 1)
        self.assertEqual(config.width_materialization_filter_summary["excluded_choice_count"], 2)
        self.assertEqual(config.width_materialization_filter_summary["global_mlp_generated_choice_count"], 1)
        self.assertEqual(
            config.width_materialization_filter_summary["excluded_reasons"],
            {
                "per_layer_mlp_requires_global_uniform_intermediate_size": 1,
                "sparse_attention_requires_uniform_all_layer_primitive": 1,
            },
        )

    def test_hf_structural_policy_replaces_per_layer_mlp_with_global_choices(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version=DISCOVERY_VERSION,
            width_targets=("mlp",),
            layers=(20, 21),
            groups=(
                QwenWidthPruningGroup(
                    "layer20-mlp-channel0",
                    20,
                    "mlp",
                    "mlp_intermediate_channel",
                    ("model.layers.20.mlp.gate_proj",),
                    (0,),
                    score=0.8,
                ),
                QwenWidthPruningGroup(
                    "layer20-mlp-channel1",
                    20,
                    "mlp",
                    "mlp_intermediate_channel",
                    ("model.layers.20.mlp.gate_proj",),
                    (1,),
                    score=0.4,
                ),
                QwenWidthPruningGroup(
                    "layer21-mlp-channel2",
                    21,
                    "mlp",
                    "mlp_intermediate_channel",
                    ("model.layers.21.mlp.gate_proj",),
                    (2,),
                    score=0.7,
                ),
                QwenWidthPruningGroup(
                    "layer21-mlp-channel3",
                    21,
                    "mlp",
                    "mlp_intermediate_channel",
                    ("model.layers.21.mlp.gate_proj",),
                    (3,),
                    score=0.3,
                ),
            ),
        )

        config = _with_structured_width_group_choices(
            QwenMultiObjectiveConfig(width_group_score_strategy="weight_magnitude"),
            group_map,
        )

        self.assertEqual(len(config.search_space.width_group_choices), 2)
        first, second = config.search_space.width_group_choices
        self.assertEqual(first.layer_index, -1)
        self.assertEqual(first.target, "mlp")
        self.assertEqual(first.expanded_group_ids, ("layer20-mlp-channel0", "layer21-mlp-channel2"))
        self.assertEqual(first.metadata["global_mlp"], True)
        self.assertEqual(first.metadata["channels_removed_per_layer"], 1)
        self.assertEqual(second.expanded_group_ids, ("layer20-mlp-channel1", "layer21-mlp-channel3"))
        summary = config.width_materialization_filter_summary
        self.assertEqual(summary["raw_choice_count"], 4)
        self.assertEqual(summary["filtered_choice_count"], 2)
        self.assertEqual(summary["excluded_choice_count"], 4)
        self.assertEqual(summary["excluded_reasons"], {"per_layer_mlp_requires_global_uniform_intermediate_size": 4})
        self.assertEqual(summary["global_mlp_generated_choice_count"], 2)
        self.assertEqual(summary["global_mlp_summary"]["layer_count"], 2)
        self.assertEqual(summary["global_mlp_summary"]["rank_count"], 2)

    def test_global_mlp_selection_metadata_sums_multi_pattern_channel_counts(self):
        choices = (
            QwenStructuredWidthGroupChoice(
                group_id="global-mlp-rank1",
                layer_index=-1,
                target="mlp",
                ordinal=0,
                affected_channel_count=2,
                expanded_group_ids=("layer0-mlp-channel0", "layer1-mlp-channel0"),
                metadata={
                    "global_mlp": True,
                    "channels_removed_per_layer": 1,
                    "layer_count": 2,
                    "selection_strategy": "weight_magnitude",
                },
            ),
            QwenStructuredWidthGroupChoice(
                group_id="global-mlp-rank2",
                layer_index=-1,
                target="mlp",
                ordinal=1,
                affected_channel_count=2,
                expanded_group_ids=("layer0-mlp-channel1", "layer1-mlp-channel1"),
                metadata={
                    "global_mlp": True,
                    "channels_removed_per_layer": 1,
                    "layer_count": 2,
                    "selection_strategy": "weight_magnitude",
                },
            ),
        )

        metadata = _global_mlp_selection_metadata(choices)

        self.assertEqual(metadata["channels_removed_per_layer"], 2)
        self.assertEqual(metadata["pattern_channels_removed_per_layer"], (1, 1))
        self.assertEqual(metadata["expanded_group_count"], 4)
        self.assertEqual(
            metadata["expanded_group_ids"],
            (
                "layer0-mlp-channel0",
                "layer1-mlp-channel0",
                "layer0-mlp-channel1",
                "layer1-mlp-channel1",
            ),
        )

    def test_search_safe_width_policy_keeps_attention_groups(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version=DISCOVERY_VERSION,
            width_targets=("self_attn", "mlp"),
            layers=(20,),
            groups=(
                QwenWidthPruningGroup(
                    "attn-head",
                    20,
                    "self_attn",
                    "attention_head",
                    ("model.layers.20.self_attn.q_proj",),
                    (0,),
                ),
                QwenWidthPruningGroup(
                    "mlp-channel",
                    20,
                    "mlp",
                    "mlp_intermediate_channel",
                    ("model.layers.20.mlp.gate_proj",),
                    (0,),
                ),
            ),
        )

        config = _with_structured_width_group_choices(
            QwenMultiObjectiveConfig(width_materialization_policy=WIDTH_MATERIALIZATION_POLICY_SEARCH_SAFE),
            group_map,
        )

        self.assertEqual([choice.group_id for choice in config.search_space.width_group_choices], ["attn-head", "mlp-channel"])
        self.assertEqual(config.width_materialization_filter_summary["excluded_choice_count"], 0)

    def test_hf_structural_policy_fails_when_all_requested_groups_are_filtered(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version=DISCOVERY_VERSION,
            width_targets=("self_attn",),
            layers=(20,),
            groups=(
                QwenWidthPruningGroup(
                    "attn-head",
                    20,
                    "self_attn",
                    "attention_head",
                    ("model.layers.20.self_attn.q_proj",),
                    (0,),
                ),
            ),
        )

        with self.assertRaisesRegex(ValueError, "filtered all discovered width groups"):
            _with_structured_width_group_choices(
                QwenMultiObjectiveConfig(search_space=QwenMultiObjectiveSearchSpace(width_keep_ratios=(0.95,))),
                group_map,
            )

    def test_uniform_attention_width_pruning_generates_all_layer_structural_choice(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version=DISCOVERY_VERSION,
            width_targets=("self_attn",),
            layers=(20, 21),
            groups=(
                QwenWidthPruningGroup(
                    "layer20-attn-head0",
                    20,
                    "self_attn",
                    "attention_head",
                    ("model.layers.20.self_attn.q_proj",),
                    (0,),
                    score=0.8,
                ),
                QwenWidthPruningGroup(
                    "layer20-attn-head1",
                    20,
                    "self_attn",
                    "attention_head",
                    ("model.layers.20.self_attn.q_proj",),
                    (1,),
                    score=0.1,
                ),
                QwenWidthPruningGroup(
                    "layer21-attn-head0",
                    21,
                    "self_attn",
                    "attention_head",
                    ("model.layers.21.self_attn.q_proj",),
                    (0,),
                    score=0.7,
                ),
                QwenWidthPruningGroup(
                    "layer21-attn-head1",
                    21,
                    "self_attn",
                    "attention_head",
                    ("model.layers.21.self_attn.q_proj",),
                    (1,),
                    score=0.2,
                ),
            ),
        )

        config = _with_structured_width_group_choices(
            QwenMultiObjectiveConfig(
                search_space=QwenMultiObjectiveSearchSpace(width_keep_ratios=(0.95,)),
                uniform_attention_width_pruning_enabled=True,
            ),
            group_map,
        )

        self.assertEqual(len(config.search_space.width_group_choices), 1)
        choice = config.search_space.width_group_choices[0]
        self.assertEqual(choice.group_id, "uniform-attn-heads-per-layer-1")
        self.assertEqual(choice.layer_index, -1)
        self.assertEqual(choice.expanded_group_ids, ("layer20-attn-head0", "layer21-attn-head0"))
        self.assertEqual(choice.metadata["attention_width_mode"], "mha")
        self.assertEqual(choice.metadata["attention_query_heads_per_kv"], 1)
        self.assertEqual(config.width_materialization_filter_summary["uniform_attention_generated_choice_count"], 1)
        self.assertEqual(config.width_materialization_filter_summary["filtered_counts_by_target"], {"self_attn": 1})
        uniform_summary = config.width_materialization_filter_summary["uniform_attention_summary"]
        self.assertEqual(uniform_summary["attention_width_mode"], "mha")
        self.assertEqual(uniform_summary["attention_query_heads_per_kv"], 1)
        self.assertEqual(uniform_summary["availability_status"], "available")
        self.assertTrue(uniform_summary["materialization_safe"])
        self.assertEqual(uniform_summary["filtered_choice_count"], 0)

    def test_uniform_attention_width_pruning_requires_complete_gqa_kv_units(self):
        groups = []
        for layer in (20, 21):
            for head in range(4):
                kv = 0 if head < 2 else 1
                groups.append(
                    QwenWidthPruningGroup(
                        f"layer{layer}-attn-head{head}",
                        layer,
                        "self_attn",
                        "attention_head",
                        (
                            f"model.layers.{layer}.self_attn.q_proj",
                            f"model.layers.{layer}.self_attn.k_proj",
                            f"model.layers.{layer}.self_attn.v_proj",
                            f"model.layers.{layer}.self_attn.o_proj",
                        ),
                        (head,),
                        module_channel_indices={
                            f"model.layers.{layer}.self_attn.q_proj": (head,),
                            f"model.layers.{layer}.self_attn.k_proj": (kv,),
                            f"model.layers.{layer}.self_attn.v_proj": (kv,),
                            f"model.layers.{layer}.self_attn.o_proj": (head,),
                        },
                        score=1.0 - (kv * 0.2) - (layer - 20) * 0.05,
                    )
                )
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen-gqa",
            discovery_version=DISCOVERY_VERSION,
            width_targets=("self_attn",),
            layers=(20, 21),
            groups=tuple(groups),
        )

        config = _with_structured_width_group_choices(
            QwenMultiObjectiveConfig(
                search_space=QwenMultiObjectiveSearchSpace(width_keep_ratios=(0.95,)),
                uniform_attention_width_pruning_enabled=True,
                uniform_attention_heads_removed_per_layer=(1, 2),
            ),
            group_map,
        )

        self.assertEqual(len(config.search_space.width_group_choices), 1)
        choice = config.search_space.width_group_choices[0]
        self.assertEqual(choice.group_id, "uniform-attn-heads-per-layer-2")
        self.assertEqual(
            choice.expanded_group_ids,
            ("layer20-attn-head0", "layer20-attn-head1", "layer21-attn-head0", "layer21-attn-head1"),
        )
        self.assertEqual(choice.metadata["attention_width_mode"], "gqa")
        self.assertEqual(choice.metadata["attention_query_heads_per_kv"], 2)
        self.assertEqual(choice.metadata["kv_handling"], "complete_kv_share_groups_only")
        uniform_summary = config.width_materialization_filter_summary["uniform_attention_summary"]
        self.assertEqual(uniform_summary["attention_width_mode"], "gqa")
        self.assertEqual(uniform_summary["attention_query_heads_per_kv"], 2)
        self.assertEqual(uniform_summary["attention_materializable_unit_count"], 4)
        self.assertEqual(uniform_summary["requested_choice_count"], 2)
        self.assertEqual(uniform_summary["generated_choice_count"], 1)
        self.assertEqual(uniform_summary["filtered_choice_count"], 1)
        self.assertEqual(uniform_summary["availability_status"], "available")
        self.assertTrue(uniform_summary["materialization_safe"])
        self.assertEqual(uniform_summary["skipped"], {"incomplete_kv_share_group_for_1_heads_per_layer": 1})

    def test_uniform_attention_width_pruning_filters_non_materializable_gqa_choices_before_catalog(self):
        groups = []
        for layer in (20, 21):
            for head in range(4):
                kv = 0 if head < 2 else 1
                groups.append(
                    QwenWidthPruningGroup(
                        f"layer{layer}-attn-head{head}",
                        layer,
                        "self_attn",
                        "attention_head",
                        (
                            f"model.layers.{layer}.self_attn.q_proj",
                            f"model.layers.{layer}.self_attn.k_proj",
                            f"model.layers.{layer}.self_attn.v_proj",
                            f"model.layers.{layer}.self_attn.o_proj",
                        ),
                        (head,),
                        module_channel_indices={
                            f"model.layers.{layer}.self_attn.q_proj": (head,),
                            f"model.layers.{layer}.self_attn.k_proj": (kv,),
                            f"model.layers.{layer}.self_attn.v_proj": (kv,),
                            f"model.layers.{layer}.self_attn.o_proj": (head,),
                        },
                        score=1.0,
                    )
                )
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen-gqa",
            discovery_version=DISCOVERY_VERSION,
            width_targets=("self_attn",),
            layers=(20, 21),
            groups=tuple(groups),
        )

        choices, summary = _uniform_attention_width_group_choices(
            QwenMultiObjectiveConfig(
                uniform_attention_width_pruning_enabled=True,
                uniform_attention_heads_removed_per_layer=(1,),
            ),
            group_map,
            0,
        )

        self.assertEqual(choices, ())
        self.assertEqual(summary["attention_width_mode"], "gqa")
        self.assertEqual(summary["attention_query_heads_per_kv"], 2)
        self.assertEqual(summary["generated_choice_count"], 0)
        self.assertEqual(summary["filtered_choice_count"], 1)
        self.assertEqual(summary["availability_status"], "filtered_no_materializable_uniform_choice")
        self.assertFalse(summary["materialization_safe"])
        self.assertEqual(summary["skipped"], {"incomplete_kv_share_group_for_1_heads_per_layer": 1})

    def test_uniform_attention_width_sampling_expands_to_concrete_group_ids(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.95,),
            width_group_choices=(
                QwenStructuredWidthGroupChoice(
                    "uniform-attn-heads-per-layer-1",
                    -1,
                    "self_attn",
                    0,
                    affected_channel_count=2,
                    expanded_group_ids=("layer20-attn-head0", "layer21-attn-head0"),
                    metadata={
                        "uniform_attention": True,
                        "heads_removed_per_layer": 1,
                        "layer_count": 2,
                        "selection_strategy": "weight_magnitude",
                    },
                ),
            ),
        )

        params = sample_qwen_multi_objective_params(FakeTrial(), search_space)

        self.assertEqual(params["width_layer_index"], -1)
        self.assertEqual(params["width_group_choice_ids"], ("uniform-attn-heads-per-layer-1",))
        self.assertEqual(params["width_group_ids"], ("layer20-attn-head0", "layer21-attn-head0"))
        self.assertEqual(params["width_group_count"], 2)
        self.assertTrue(params["width_uniform_attention_pruning"])
        self.assertEqual(params["width_uniform_attention"]["heads_removed_per_layer"], 1)

    def test_layer_local_attention_width_pruning_generates_gqa_units(self):
        groups = []
        for layer in (20, 21):
            for head in range(4):
                kv = 0 if head < 2 else 1
                groups.append(
                    QwenWidthPruningGroup(
                        f"layer{layer}-attn-head{head}",
                        layer,
                        "self_attn",
                        "attention_head",
                        (
                            f"model.layers.{layer}.self_attn.q_proj",
                            f"model.layers.{layer}.self_attn.k_proj",
                            f"model.layers.{layer}.self_attn.v_proj",
                            f"model.layers.{layer}.self_attn.o_proj",
                        ),
                        (head,),
                        module_channel_indices={
                            f"model.layers.{layer}.self_attn.q_proj": (head,),
                            f"model.layers.{layer}.self_attn.k_proj": (kv,),
                            f"model.layers.{layer}.self_attn.v_proj": (kv,),
                            f"model.layers.{layer}.self_attn.o_proj": (head,),
                        },
                        score=1.0 - (kv * 0.2) - (layer - 20) * 0.05,
                    )
                )
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen-gqa",
            discovery_version=DISCOVERY_VERSION,
            width_targets=("self_attn",),
            layers=(20, 21),
            groups=tuple(groups),
        )

        config = _with_structured_width_group_choices(
            QwenMultiObjectiveConfig(
                search_space=QwenMultiObjectiveSearchSpace(width_keep_ratios=(0.95,)),
                layer_local_attention_width_pruning_enabled=True,
            ),
            group_map,
        )

        self.assertEqual(len(config.search_space.width_group_choices), 4)
        first = config.search_space.width_group_choices[0]
        self.assertEqual(first.group_id, "layer20.self_attn.gqa_kv_unit0")
        self.assertEqual(first.layer_index, 20)
        self.assertEqual(first.expanded_group_ids, ("layer20-attn-head0", "layer20-attn-head1"))
        self.assertEqual(first.metadata["attention_choice_mode"], "gqa_layer_local_structural_attention")
        self.assertEqual(first.metadata["attention_query_heads_per_kv"], 2)
        self.assertEqual(first.metadata["kv_handling"], "complete_kv_share_groups_only")
        summary = config.width_materialization_filter_summary
        self.assertEqual(summary["layer_local_attention_generated_choice_count"], 4)
        self.assertEqual(summary["filtered_counts_by_target"], {"self_attn": 4})
        layer_local_summary = summary["layer_local_attention_summary"]
        self.assertEqual(layer_local_summary["attention_width_mode"], "gqa")
        self.assertEqual(layer_local_summary["attention_query_heads_per_kv"], 2)
        self.assertEqual(layer_local_summary["attention_materializable_unit_count"], 4)

    def test_layer_local_attention_width_pruning_skips_mqa(self):
        groups = tuple(
            QwenWidthPruningGroup(
                f"layer20-attn-head{head}",
                20,
                "self_attn",
                "attention_head",
                (
                    "model.layers.20.self_attn.q_proj",
                    "model.layers.20.self_attn.k_proj",
                    "model.layers.20.self_attn.v_proj",
                    "model.layers.20.self_attn.o_proj",
                ),
                (head,),
                module_channel_indices={
                    "model.layers.20.self_attn.q_proj": (head,),
                    "model.layers.20.self_attn.k_proj": (0,),
                    "model.layers.20.self_attn.v_proj": (0,),
                    "model.layers.20.self_attn.o_proj": (head,),
                },
            )
            for head in range(2)
        ) + (
            QwenWidthPruningGroup(
                "layer20-mlp-channel0",
                20,
                "mlp",
                "mlp_intermediate_channel",
                (
                    "model.layers.20.mlp.gate_proj",
                    "model.layers.20.mlp.up_proj",
                    "model.layers.20.mlp.down_proj",
                ),
                (0,),
            ),
        )
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen-mqa",
            discovery_version=DISCOVERY_VERSION,
            width_targets=("self_attn", "mlp"),
            layers=(20,),
            groups=groups,
        )

        config = _with_structured_width_group_choices(
            QwenMultiObjectiveConfig(
                search_space=QwenMultiObjectiveSearchSpace(width_keep_ratios=(0.95,)),
                layer_local_attention_width_pruning_enabled=True,
            ),
            group_map,
        )
        self.assertEqual(len(config.search_space.width_group_choices), 1)
        self.assertTrue(config.search_space.width_group_choices[0].group_id.startswith("global-mlp-rank1"))
        self.assertEqual(config.search_space.width_group_choices[0].expanded_group_ids, ("layer20-mlp-channel0",))
        summary = config.width_materialization_filter_summary["layer_local_attention_summary"]
        self.assertEqual(summary["generated_choice_count"], 0)
        self.assertEqual(summary["attention_width_mode"], "mqa_unsupported")
        self.assertEqual(summary["skipped"], {"mqa_attention_width_pruning_unsupported": 1})

    def test_layer_local_attention_width_sampling_expands_to_concrete_group_ids(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.95,),
            width_group_choices=(
                QwenStructuredWidthGroupChoice(
                    "layer20.self_attn.gqa_kv_unit0",
                    20,
                    "self_attn",
                    0,
                    affected_channel_count=2,
                    expanded_group_ids=("layer20-attn-head0", "layer20-attn-head1"),
                    metadata={
                        "layer_local_attention": True,
                        "attention_choice_mode": "gqa_layer_local_structural_attention",
                        "heads_removed": 2,
                        "layer_index": 20,
                        "selection_strategy": "weight_magnitude",
                        "kv_handling": "complete_kv_share_groups_only",
                    },
                ),
            ),
        )

        params = sample_qwen_multi_objective_params(FakeTrial(), search_space)

        self.assertEqual(params["width_layer_index"], 20)
        self.assertEqual(params["width_group_choice_ids"], ("layer20.self_attn.gqa_kv_unit0",))
        self.assertEqual(params["width_group_ids"], ("layer20-attn-head0", "layer20-attn-head1"))
        self.assertEqual(params["width_group_count"], 2)
        self.assertTrue(params["width_layer_local_attention_pruning"])
        self.assertEqual(params["width_layer_local_attention"]["choice_modes"], ("gqa_layer_local_structural_attention",))
        self.assertEqual(params["width_layer_local_attention"]["expanded_group_count"], 2)

    def test_width_group_caps_by_target_disable_attention_target(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.95,),
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 0),
            ),
            width_group_max_groups_per_trial=1,
            width_group_max_groups_per_trial_by_target={"self_attn": 0, "mlp": 2},
        )

        params = sample_qwen_multi_objective_params(FakeTrial(), search_space)

        self.assertEqual(params["width_target_family"], "mlp")
        self.assertEqual(params["width_group_ids"], ("layer20-mlp-channel0",))
        self.assertEqual(params["width_budget_group_count_cap"], 1)

    def test_width_group_slot_sampling_enforces_per_target_caps(self):
        class RecordingTrial(ScriptedTrial):
            def __init__(self):
                super().__init__(
                    int_choices={
                        "width_group_slot_1_target_family__index": 1,
                        "width_group_slot_2_layer_index__target_mlp__index": 0,
                        "width_group_slot_2_group_id__target_mlp__layer_20__index": 0,
                    }
                )
                self.int_ranges = {}

            def suggest_int(self, name, low, high):
                self.int_ranges[name] = (low, high)
                return super().suggest_int(name, low, high)

        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.5,),
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 1),
                QwenStructuredWidthGroupChoice("layer21-mlp-channel0", 21, "mlp", 2),
            ),
            width_group_max_groups_per_trial=2,
            width_group_max_groups_per_trial_by_target={"self_attn": 1, "mlp": 2},
            width_group_slots_enabled=True,
        )
        trial = RecordingTrial()

        params = sample_qwen_multi_objective_params(trial, search_space)

        self.assertEqual(trial.params["width_group_slot_1_target_family"], "self_attn")
        self.assertEqual(trial.params["width_group_slot_2_target_family"], "mlp")
        self.assertEqual(trial.int_ranges["width_group_slot_1_target_family__index"], (0, 1))
        self.assertEqual(trial.int_ranges["width_group_slot_2_target_family__index"], (0, 0))
        self.assertEqual(params["width_group_ids"], ("layer20-attn-head0", "layer20-mlp-channel0"))
        self.assertEqual(params["width_group_count"], 2)

    def test_width_group_slot_sampling_avoids_optuna_dynamic_categorical_spaces(self):
        try:
            import optuna
        except ModuleNotFoundError:
            self.skipTest("optuna is not installed")

        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.1,),
            width_targets=("self_attn", "mlp"),
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 1),
                QwenStructuredWidthGroupChoice("layer21-mlp-channel0", 21, "mlp", 2),
            ),
            width_group_max_groups_per_trial=2,
            width_group_max_groups_per_trial_by_target={"self_attn": 1, "mlp": 2},
            width_group_slots_enabled=True,
        )
        study = optuna.create_study(directions=["maximize", "minimize"])
        study.enqueue_trial(
            {
                "depth_removed_layer_count": 1,
                "depth_layer": 20,
                "width_keep_ratio": 0.1,
                "width_group_slot_1_target_family__index": 1,
                "width_group_slot_1_layer_index__target_self_attn__index": 0,
                "width_group_slot_1_group_id__target_self_attn__layer_20__index": 0,
                "width_group_slot_2_target_family__index": 0,
                "width_group_slot_2_layer_index__target_mlp__index": 0,
                "width_group_slot_2_group_id__target_mlp__layer_20__index": 0,
            }
        )
        study.enqueue_trial(
            {
                "depth_removed_layer_count": 1,
                "depth_layer": 20,
                "width_keep_ratio": 0.1,
                "width_group_slot_1_target_family__index": 0,
                "width_group_slot_1_layer_index__target_mlp__index": 0,
                "width_group_slot_1_group_id__target_mlp__layer_20__index": 0,
                "width_group_slot_2_target_family__index": 0,
                "width_group_slot_2_layer_index__target_self_attn__index": 0,
                "width_group_slot_2_group_id__target_self_attn__layer_20__index": 0,
            }
        )

        def objective(trial):
            params = sample_qwen_multi_objective_params(trial, search_space)
            self.assertEqual(params["width_group_slot_count"], 2)
            return 1.0, 1.0

        study.optimize(objective, n_trials=2)

        self.assertEqual(len(study.trials), 2)
        self.assertTrue(all(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials))
        self.assertEqual(study.trials[0].user_attrs["width_group_slot_1_target_family"], "self_attn")
        self.assertEqual(study.trials[0].user_attrs["width_group_slot_2_target_family"], "mlp")
        self.assertEqual(study.trials[1].user_attrs["width_group_slot_1_target_family"], "mlp")
        self.assertEqual(study.trials[1].user_attrs["width_group_slot_2_target_family"], "mlp")
        self.assertEqual(study.trials[1].user_attrs["width_group_slot_2_group_id__target_mlp__layer_21"], "layer21-mlp-channel0")

    def test_categorical_width_recipe_catalog_is_deterministic_and_materializable(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=21,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.9,),
            width_group_search_mode=WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
            width_recipe_bundle_catalog_seed=1347,
            width_recipe_bundle_catalog_target=10,
            width_recipe_bundle_per_stratum_limit=2,
            width_group_max_groups_per_trial=2,
            width_group_max_groups_per_trial_by_target={"self_attn": 1, "mlp": 2},
            width_group_choices=(
                QwenStructuredWidthGroupChoice(
                    "layer20.self_attn.gqa_kv_unit0",
                    20,
                    "self_attn",
                    0,
                    affected_channel_count=2,
                    score=0.8,
                    score_rank=1,
                    expanded_group_ids=("layer20-attn-head0", "layer20-attn-head1"),
                    metadata={"layer_local_attention": True, "attention_choice_mode": "gqa_layer_local_structural_attention"},
                ),
                QwenStructuredWidthGroupChoice(
                    "layer20-mlp-channel0",
                    20,
                    "mlp",
                    1,
                    score=0.9,
                    score_rank=1,
                ),
                QwenStructuredWidthGroupChoice("layer21-mlp-channel0", 21, "mlp", 2, score=0.6, score_rank=2),
            ),
        )

        first = _categorical_width_recipe_bundle_catalog(search_space)
        second = _categorical_width_recipe_bundle_catalog(search_space)

        self.assertEqual(first, second)
        self.assertTrue(first)
        self.assertTrue(any(bundle.attention_mode == "gqa_layer_local_attention" for bundle in first))
        self.assertTrue(all(len(bundle.width_group_choice_ids) <= 2 for bundle in first))

    def test_categorical_width_recipe_catalog_uses_cached_layer_buckets(self):
        choices = tuple(
            QwenStructuredWidthGroupChoice(
                f"layer{layer}-mlp-channel{channel}",
                layer,
                "mlp",
                layer * 100 + channel,
                score=1.0 / (channel + 1),
                score_rank=channel + 1,
            )
            for layer in range(20, 26)
            for channel in range(12)
        )
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=25,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.9,),
            width_group_search_mode=WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
            width_recipe_bundle_catalog_target=25,
            width_recipe_bundle_per_stratum_limit=4,
            width_group_max_groups_per_trial=2,
            width_group_choices=choices,
        )

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._width_recipe_layer_bucket",
            side_effect=AssertionError("uncached layer bucket scanner was called"),
        ):
            catalog = _categorical_width_recipe_bundle_catalog(search_space)

        self.assertEqual(len(catalog), 25)
        self.assertTrue(all(bundle.layer_bucket in {"early", "middle", "late", "mixed"} for bundle in catalog))

    def test_prefiltered_categorical_width_recipe_sampling_uses_nominal_categoricals(self):
        class WidthOnlyCategoricalTrial(FakeTrial):
            def __init__(self):
                super().__init__()
                self.categorical_ranges = {}

            def suggest_int(self, name, low, high):
                if name.startswith("width_"):
                    raise AssertionError(f"width search used suggest_int for nominal choice {name}")
                return super().suggest_int(name, low, high)

            def suggest_categorical(self, name, choices):
                self.categorical_ranges[name] = tuple(choices)
                return super().suggest_categorical(name, choices)

        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.9,),
            width_group_search_mode=WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
            width_recipe_bundle_catalog_target=10,
            width_group_max_groups_per_trial=1,
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 0),
                QwenStructuredWidthGroupChoice(
                    "layer20.self_attn.gqa_kv_unit0",
                    20,
                    "self_attn",
                    1,
                    affected_channel_count=2,
                    expanded_group_ids=("layer20-attn-head0", "layer20-attn-head1"),
                    metadata={"layer_local_attention": True, "attention_choice_mode": "gqa_layer_local_structural_attention"},
                ),
            ),
        )
        trial = WidthOnlyCategoricalTrial()

        params = sample_qwen_multi_objective_params(trial, search_space)

        self.assertEqual(params["width_group_search_mode"], WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES)
        trait_names = [name for name in trial.categorical_ranges if name.startswith("width_recipe_trait_key__context_")]
        self.assertEqual(len(trait_names), 1)
        bundle_names = [name for name in trial.categorical_ranges if name.startswith("width_recipe_bundle_id__context_")]
        self.assertEqual(len(bundle_names), 1)
        self.assertTrue(params["width_recipe_bundle_id"].startswith("width_bundle:"))
        self.assertIn(params["width_recipe_bundle_id"], trial.categorical_ranges[bundle_names[0]])
        self.assertIn("targets=", params["width_recipe_context"])
        self.assertNotIn("width_recipe_requested_bundle_id", params)
        self.assertNotIn("width_recipe_bundle_repaired", params)
        self.assertTrue(params["width_group_ids"])

    def test_prefiltered_categorical_width_recipe_sampling_avoids_optuna_dynamic_spaces_with_nsgaii(self):
        try:
            import optuna
        except ModuleNotFoundError:
            self.skipTest("optuna is not installed")

        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=21,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.9,),
            width_targets=("self_attn", "mlp"),
            width_group_search_mode=WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
            width_recipe_bundle_catalog_target=20,
            width_group_max_groups_per_trial=2,
            width_group_max_groups_per_trial_by_target={"self_attn": 1, "mlp": 2},
            width_group_choices=(
                QwenStructuredWidthGroupChoice(
                    "layer20.self_attn.gqa_kv_unit0",
                    20,
                    "self_attn",
                    0,
                    affected_channel_count=2,
                    expanded_group_ids=("layer20-attn-head0", "layer20-attn-head1"),
                    metadata={"layer_local_attention": True, "attention_choice_mode": "gqa_layer_local_structural_attention"},
                ),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 1),
                QwenStructuredWidthGroupChoice("layer21-mlp-channel0", 21, "mlp", 2),
            ),
        )
        sampler = optuna.samplers.NSGAIISampler(population_size=2, seed=1347)
        study = optuna.create_study(directions=["maximize", "minimize"], sampler=sampler)

        def objective(trial):
            params = sample_qwen_multi_objective_params(trial, search_space)
            self.assertIn("width_recipe_bundle_id", params)
            self.assertTrue(params["width_group_ids"])
            return 1.0, 1.0

        study.optimize(objective, n_trials=4)

        self.assertEqual(len(study.trials), 4)
        self.assertTrue(all(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials))

    def test_prefiltered_categorical_width_recipe_sampling_keeps_spaces_stable_across_ratios(self):
        try:
            import optuna
        except ModuleNotFoundError:
            self.skipTest("optuna is not installed")

        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.95, 0.5),
            width_targets=("mlp",),
            width_group_search_mode=WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
            width_recipe_bundle_catalog_target=20,
            width_group_max_groups_per_trial=2,
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 0),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel1", 20, "mlp", 1),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel2", 20, "mlp", 2),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel3", 20, "mlp", 3),
            ),
        )
        study = optuna.create_study(
            directions=["maximize", "minimize"],
            sampler=optuna.samplers.NSGAIISampler(population_size=2, seed=1347),
        )
        study.enqueue_trial({"depth_removed_layer_count": 1, "depth_layer": 20, "width_keep_ratio": 0.95})
        study.enqueue_trial({"depth_removed_layer_count": 1, "depth_layer": 20, "width_keep_ratio": 0.5})

        def objective(trial):
            params = sample_qwen_multi_objective_params(trial, search_space)
            self.assertIn(params["width_group_count"], {1, 2})
            self.assertTrue(params["width_group_ids"])
            trial.set_user_attr("width_recipe_bundle_id", params["width_recipe_bundle_id"])
            trial.set_user_attr("width_recipe_context", params["width_recipe_context"])
            return 1.0, 1.0

        study.optimize(objective, n_trials=2)

        self.assertEqual(len(study.trials), 2)
        self.assertTrue(all(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials))
        trait_distributions = [
            (name, distribution)
            for trial in study.trials
            for name, distribution in trial.distributions.items()
            if name.startswith("width_recipe_trait_key__context_")
        ]
        self.assertEqual(len(trait_distributions), 2)
        self.assertNotEqual(trait_distributions[0][0], trait_distributions[1][0])
        for trial in study.trials:
            bundle_names = [
                name
                for name in trial.distributions
                if name.startswith("width_recipe_bundle_id__context_")
            ]
            self.assertEqual(len(bundle_names), 1)
            selected_bundle_id = trial.user_attrs["width_recipe_bundle_id"]
            self.assertIn(selected_bundle_id, trial.distributions[bundle_names[0]].choices)
            self.assertNotIn("width_recipe_requested_bundle_id", trial.params)
            self.assertNotIn("width_recipe_bundle_repaired", trial.params)

    def test_prefiltered_categorical_width_recipe_context_validation_fails_without_valid_bundle(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.95, 0.5),
            width_targets=("mlp",),
            width_group_search_mode=WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
            width_recipe_bundle_catalog_target=20,
            width_group_max_groups_per_trial=2,
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 0),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel1", 20, "mlp", 1),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel2", 20, "mlp", 2),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel3", 20, "mlp", 3),
            ),
        )
        one_group_bundles = tuple(
            bundle
            for bundle in _categorical_width_recipe_bundle_catalog(search_space)
            if len(bundle.width_group_choice_ids) == 1
        )
        self.assertTrue(one_group_bundles)
        search_space = replace(search_space, width_recipe_bundles=one_group_bundles)

        with self.assertRaisesRegex(ValueError, "no valid bundles.*groups=2"):
            _validate_categorical_width_recipe_contexts(search_space)

    def test_structured_width_group_sampling_preserves_score_metadata(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.95,),
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0, score=0.75, score_rank=1),
            ),
            width_group_max_groups_per_trial=1,
        )

        params = sample_qwen_multi_objective_params(FakeTrial(), search_space)

        self.assertEqual(params["width_group_ids"], ("layer20-attn-head0",))
        self.assertEqual(params["width_group_scores"], (0.75,))
        self.assertEqual(params["width_group_score_ranks"], (1,))

    def test_structured_width_group_parameter_names_are_padded(self):
        trial = ScriptedTrial(
            categorical_choices={
                "width_layer_index__target_self_attn": 10,
            },
            int_choices={
                "width_group_combo_index__target_self_attn__layer_10__count_01": 0,
            },
        )
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=0,
                depth_layer_max=10,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.95,),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer0-attn-head0", 0, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("layer10-attn-head0", 10, "self_attn", 1),
                ),
                width_group_max_groups_per_trial=12,
            ),
        )

        self.assertIn("width_group_combo_index__target_self_attn__layer_10__count_01", trial.params)
        self.assertEqual(params["width_group_count"], 1)
        self.assertEqual(params["width_group_ids"], ("layer10-attn-head0",))

    def test_structured_width_group_sampling_does_not_fall_back_to_first_bucket_group(self):
        trial = ScriptedTrial(
            categorical_choices={
                "width_target_family": "mlp",
                "width_layer_index__target_mlp": 21,
            },
            int_choices={
                "width_group_combo_index__target_mlp__layer_21__count_1": 1,
            },
        )
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=21,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.95,),
                width_targets=("self_attn", "mlp"),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("layer21-mlp-channel0", 21, "mlp", 1),
                    QwenStructuredWidthGroupChoice("layer21-mlp-channel1", 21, "mlp", 2),
                ),
                width_group_max_groups_per_trial=1,
            ),
        )

        self.assertEqual(params["width_group_ids"], ("layer21-mlp-channel1",))

    def test_structured_width_group_sampling_caps_count_to_bucket_size(self):
        trial = FakeTrial()
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=20,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.95,),
                width_group_choices=(QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),),
                width_group_max_groups_per_trial=5,
            ),
        )

        self.assertEqual(params["width_group_count"], 1)
        self.assertNotIn("width_group_combo_index__target_self_attn__layer_20__count_2", trial.params)
        self.assertEqual(params["width_group_ids"], ("layer20-attn-head0",))

    def test_duplicate_recipe_detection_includes_structured_width_groups(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=20,
            depth_layer_counts=(1,),
            width_keep_ratios=(0.1,),
            width_group_choices=(QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),),
        )
        params = sample_qwen_multi_objective_params(FakeTrial(), search_space)
        seen = {params["recipe_id"]}

        record = _record_qwen_recipe(params, seen, search_space)

        self.assertTrue(record.duplicate)
        self.assertTrue(record.exhausted_search_space)

    def test_structured_search_space_counts_contiguous_depth_and_width_combinations(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=22,
            depth_layer_counts=(2,),
            width_keep_ratios=(0.1,),
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                QwenStructuredWidthGroupChoice("layer20-attn-head1", 20, "self_attn", 1),
                QwenStructuredWidthGroupChoice("layer20-attn-head2", 20, "self_attn", 2),
            ),
            width_group_max_groups_per_trial=2,
        )

        self.assertEqual(_search_space_size(search_space), 6)

    def test_categorical_search_space_size_reuses_width_choice_index(self):
        base_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=22,
            depth_layer_counts=(1, 2),
            width_keep_ratios_by_target={"self_attn": (0.95,), "mlp": (0.95,)},
            width_targets=("self_attn", "mlp"),
            width_group_search_mode=WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
            width_group_max_groups_per_trial=2,
            width_group_max_groups_per_trial_by_target={"self_attn": 1, "mlp": 2},
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                QwenStructuredWidthGroupChoice("layer21-attn-head0", 21, "self_attn", 1),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 2),
                QwenStructuredWidthGroupChoice("layer21-mlp-channel0", 21, "mlp", 3),
                QwenStructuredWidthGroupChoice("layer22-mlp-channel0", 22, "mlp", 4),
            ),
            width_recipe_bundle_catalog_target=8,
            width_recipe_bundle_catalog_hard_cap=8,
            width_recipe_bundle_per_stratum_limit=8,
        )
        search_space = replace(
            base_space,
            width_recipe_bundles=_categorical_width_recipe_bundle_catalog(base_space),
        )

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._width_recipe_choice_index",
            wraps=sys.modules["slm_optimizer.optimization.qwen_multi_objective"]._width_recipe_choice_index,
        ) as choice_index:
            self.assertGreater(_search_space_size(search_space), 0)

        self.assertEqual(choice_index.call_count, 1)

    def test_categorical_width_recipe_summary_reuses_width_choice_index(self):
        base_space = QwenMultiObjectiveSearchSpace(
            width_keep_ratios_by_target={"self_attn": (0.95,), "mlp": (0.95,)},
            width_targets=("self_attn", "mlp"),
            width_group_search_mode=WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
            width_group_max_groups_per_trial=2,
            width_group_max_groups_per_trial_by_target={"self_attn": 1, "mlp": 2},
            width_group_choices=(
                QwenStructuredWidthGroupChoice("layer20-attn-head0", 20, "self_attn", 0),
                QwenStructuredWidthGroupChoice("layer21-attn-head0", 21, "self_attn", 1),
                QwenStructuredWidthGroupChoice("layer20-mlp-channel0", 20, "mlp", 2),
                QwenStructuredWidthGroupChoice("layer21-mlp-channel0", 21, "mlp", 3),
                QwenStructuredWidthGroupChoice("layer22-mlp-channel0", 22, "mlp", 4),
            ),
            width_recipe_bundle_catalog_target=8,
            width_recipe_bundle_catalog_hard_cap=8,
            width_recipe_bundle_per_stratum_limit=8,
        )
        search_space = replace(
            base_space,
            width_recipe_bundles=_categorical_width_recipe_bundle_catalog(base_space),
        )

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._width_recipe_choice_index",
            wraps=sys.modules["slm_optimizer.optimization.qwen_multi_objective"]._width_recipe_choice_index,
        ) as choice_index:
            summary = _width_recipe_bundle_catalog_summary(search_space)

        self.assertGreater(summary["bundle_count"], 0)
        self.assertEqual(choice_index.call_count, 1)

    def test_invalid_width_group_reference_fails_before_objective_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "unknown width_group_ids"):
                run_qwen_multi_objective_optimization(
                    QwenMultiObjectiveConfig(
                        run_id="invalid-width-group",
                        output_dir=Path(directory),
                        device="cpu",
                        trial_count=1,
                        use_optuna=False,
                        search_space=QwenMultiObjectiveSearchSpace(
                            width_keep_ratios=(0.95,),
                            width_group_ids=("missing-group",),
                            width_group_choices=(
                                QwenStructuredWidthGroupChoice("known-group", 20, "self_attn", 0),
                            ),
                        ),
                    )
                )

    def test_parse_width_keep_ratios_by_target(self):
        parsed = _parse_width_keep_ratios_by_target("self_attn=0.95,0.99; mlp:0.90")

        self.assertEqual(parsed, {"self_attn": (0.95, 0.99), "mlp": (0.9,)})

        with self.assertRaisesRegex(ValueError, "target=ratio"):
            _parse_width_keep_ratios_by_target("self_attn")

    def test_invalid_width_keep_ratios_by_target_fails_validation(self):
        with self.assertRaisesRegex(ValueError, "unknown width targets"):
            _validate_config(
                QwenMultiObjectiveConfig(
                    search_space=QwenMultiObjectiveSearchSpace(
                        width_targets=("self_attn",),
                        width_keep_ratios_by_target={"mlp": (0.9,)},
                    )
                )
            )

    def test_invalid_width_group_score_config_fails_validation(self):
        with self.assertRaisesRegex(ValueError, "width_group_score_strategy"):
            _validate_config(QwenMultiObjectiveConfig(width_group_score_strategy="activation_norm"))

        with self.assertRaisesRegex(ValueError, "width_group_score_top_k_per_bucket"):
            _validate_config(QwenMultiObjectiveConfig(width_group_score_top_k_per_bucket=0))

    def test_lean_parallel_search_reaches_worker_pool_without_coordinator_resident(self):
        class FakeSampler:
            def __init__(self, population_size, seed):
                self.population_size = population_size
                self.seed = seed

        fake_optuna = types.SimpleNamespace(
            samplers=types.SimpleNamespace(NSGAIISampler=FakeSampler),
            create_study=mock.MagicMock(return_value=types.SimpleNamespace()),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_baseline_evaluation",
            return_value={},
        ), mock.patch.dict(sys.modules, {"optuna": fake_optuna}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._materialize_lean_finalists",
            side_effect=lambda config, ranked, tinybenchmarks_runner, baseline_metrics: tuple(ranked),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._with_width_pruning_group_preflight",
            side_effect=lambda config: config,
        ) as preflight_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._resident_quality_evaluator_for_lean"
        ) as resident_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_optuna_trials_parallel",
            return_value=(0, False),
        ) as parallel_mock:
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="parallel-no-parent-resident",
                    output_dir=Path(directory),
                    device="cuda",
                    trial_count=2,
                    use_optuna=True,
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                    search_gpu_devices=("0", "1"),
                    search_parallelism=2,
                    min_free_disk_gb=0.0,
                ),
                tinybenchmarks_runner=run_tinybenchmarks,
            )

        self.assertEqual(report.search_gpu_devices, ("0", "1"))
        self.assertEqual(report.search_parallelism, 2)
        preflight_mock.assert_called_once()
        resident_mock.assert_not_called()
        parallel_mock.assert_called_once()
        self.assertEqual(parallel_mock.call_args.args[0].materialization_policy, MATERIALIZATION_POLICY_LEAN)

    def test_per_trial_parallel_search_reaches_worker_pool_without_coordinator_resident(self):
        class FakeSampler:
            def __init__(self, population_size, seed):
                self.population_size = population_size
                self.seed = seed

        fake_optuna = types.SimpleNamespace(
            samplers=types.SimpleNamespace(NSGAIISampler=FakeSampler),
            create_study=mock.MagicMock(return_value=types.SimpleNamespace()),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_baseline_evaluation",
            return_value={},
        ), mock.patch.dict(sys.modules, {"optuna": fake_optuna}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._with_width_pruning_group_preflight",
            side_effect=lambda config: config,
        ) as preflight_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._resident_quality_evaluator_for_lean"
        ) as resident_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_optuna_trials_parallel",
            return_value=(0, False),
        ) as parallel_mock:
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="per-trial-parallel-worker-pool",
                    output_dir=Path(directory),
                    device="cuda",
                    trial_count=2,
                    use_optuna=True,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    search_gpu_devices=("0", "1"),
                    search_parallelism=2,
                    min_free_disk_gb=0.0,
                ),
                tinybenchmarks_runner=run_tinybenchmarks,
            )

        self.assertEqual(report.materialization_policy, MATERIALIZATION_POLICY_PER_TRIAL)
        self.assertEqual(report.search_gpu_devices, ("0", "1"))
        self.assertEqual(report.search_parallelism, 2)
        preflight_mock.assert_called_once()
        resident_mock.assert_not_called()
        parallel_mock.assert_called_once()
        self.assertEqual(parallel_mock.call_args.args[0].materialization_policy, MATERIALIZATION_POLICY_PER_TRIAL)

    def test_per_trial_search_worker_pins_gpu_without_resident_evaluator(self):
        class LocalQueue:
            def __init__(self, items=()):
                self.items = list(items)

            def get(self):
                return self.items.pop(0)

            def put(self, item):
                self.items.append(item)

        config = QwenMultiObjectiveConfig(
            run_id="per-trial-worker",
            device="cuda",
            trial_count=1,
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
        )
        result = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="trial-0",
            params={"depth_layer": 20},
            benchmark_score=0.8,
            latency_p95_seconds=0.5,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            metrics={},
        )
        task_queue = LocalQueue(
            (
                {
                    "trial_number": 0,
                    "params": {"depth_layer": 20},
                    "baseline_metrics": {},
                    "adaptive_reject_decision": None,
                },
                None,
            )
        )
        result_queue = LocalQueue()

        def fake_run_trial(
            trial_number,
            params,
            worker_config,
            *,
            tinybenchmarks_runner,
            resident_quality_evaluator,
            baseline_metrics,
            adaptive_reject_decision,
        ):
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-1")
            self.assertEqual(trial_number, 0)
            self.assertEqual(params, {"depth_layer": 20})
            self.assertIs(worker_config, config)
            self.assertIs(tinybenchmarks_runner, run_tinybenchmarks)
            self.assertIsNone(resident_quality_evaluator)
            self.assertEqual(baseline_metrics, {})
            self.assertIsNone(adaptive_reject_decision)
            return result

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "outer"}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._resident_quality_evaluator_for_lean"
        ) as resident_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_trial_with_resident_quality_evaluator",
            side_effect=fake_run_trial,
        ) as run_trial_mock:
            _qwen_search_worker_main(config, 3, "GPU-1", task_queue, result_queue)
            restored_cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")

        resident_mock.assert_not_called()
        run_trial_mock.assert_called_once()
        self.assertEqual(restored_cuda_visible_devices, "outer")
        self.assertEqual(len(result_queue.items), 1)
        message = result_queue.items[0]
        self.assertEqual(message["worker_index"], 3)
        self.assertEqual(message["gpu_device"], "GPU-1")
        self.assertEqual(message["trial_number"], 0)
        self.assertIs(message["result"], result)

    def test_free_disk_guard_fails_early_with_diagnostic_report(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._free_disk_gb",
            return_value=12.5,
        ):
            with self.assertRaisesRegex(RuntimeError, "free_disk_below_threshold"):
                run_qwen_multi_objective_optimization(
                    QwenMultiObjectiveConfig(
                        run_id="disk-guard",
                        output_dir=Path(directory),
                        device="cpu",
                        trial_count=1,
                        use_optuna=False,
                        min_free_disk_gb=50.0,
                    )
                )
            payload = json.loads((Path(directory) / "qwen-disk-guard-failure.json").read_text(encoding="utf-8"))

        self.assertEqual(payload["free_disk_gb"], 12.5)
        self.assertEqual(payload["min_free_disk_gb"], 50.0)
        self.assertEqual(payload["failure_mode"], "free_disk_below_threshold")

    def test_lean_search_reuses_one_resident_model_across_trials(self):
        ResidentLeanTokenizer.load_count = 0
        ResidentLeanQwen.load_count = 0
        ResidentLeanQwen.last_instance = None

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_quality_search._require_hf_runtime",
            return_value=(torch, ResidentLeanTokenizer, ResidentLeanQwen),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._materialize_lean_finalists",
            side_effect=lambda config, ranked, tinybenchmarks_runner, baseline_metrics: tuple(ranked),
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="resident-lean",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=2,
                    use_optuna=False,
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                    latency_calibration_enabled=False,
                    finalist_top_k=0,
                    search_space=QwenMultiObjectiveSearchSpace(
                        depth_layer_min=20,
                        depth_layer_max=21,
                        depth_layer_counts=(1,),
                        width_keep_ratios=(1.0,),
                    ),
                )
            )

        self.assertEqual(ResidentLeanTokenizer.load_count, 1)
        self.assertEqual(ResidentLeanQwen.load_count, 1)
        self.assertIsNotNone(ResidentLeanQwen.last_instance)
        self.assertEqual(ResidentLeanQwen.last_instance.forward_count, 3)
        self.assertEqual(report.completed_count, 2)
        self.assertTrue(all(trial.state == "COMPLETE" for trial in report.trials))

    def test_deterministic_twenty_trial_smoke_reports_expanded_unique_recipes(self):
        def fake_trial(trial_number, params, config, *, tinybenchmarks_runner):
            depth_layers = tuple(params["depth_layers"])
            return QwenMultiObjectiveTrialResult(
                trial_number=trial_number,
                candidate_id=f"trial-{trial_number}-depth-{'-'.join(str(index) for index in depth_layers)}",
                params=dict(params),
                benchmark_score=1.0 - (trial_number * 0.001),
                latency_p95_seconds=0.1 + (trial_number * 0.001),
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                metrics={},
            )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial",
            side_effect=fake_trial,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="unique-smoke",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=20,
                    use_optuna=False,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                )
            )

        recipe_keys = {tuple(trial.params["depth_layers"]) for trial in report.trials}
        self.assertEqual(report.trial_count, 20)
        self.assertGreater(report.unique_candidate_count, 7)
        self.assertEqual(report.unique_candidate_count, len(recipe_keys))
        self.assertFalse(report.exhausted_search_space)

    def test_reports_duplicate_and_exhausted_search_space_when_recipe_space_is_spent(self):
        def fake_trial(trial_number, params, config, *, tinybenchmarks_runner):
            return QwenMultiObjectiveTrialResult(
                trial_number=trial_number,
                candidate_id=f"trial-{trial_number}",
                params=dict(params),
                benchmark_score=0.9,
                latency_p95_seconds=0.2,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                metrics={},
            )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial",
            side_effect=fake_trial,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="exhausted-smoke",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=2,
                    search_space=QwenMultiObjectiveSearchSpace(
                        depth_layer_min=20,
                        depth_layer_max=20,
                        depth_layer_counts=(1,),
                        width_keep_ratios=(1.0,),
                    ),
                    use_optuna=False,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                )
            )

        self.assertEqual(report.unique_candidate_count, 1)
        self.assertEqual(report.duplicate_candidate_count, 1)
        self.assertTrue(report.exhausted_search_space)
        self.assertEqual(report.trials[1].metrics["search_space.duplicate_sampled"], 1.0)
        self.assertEqual(report.trials[1].metrics["search_space.duplicate_resampled"], 0.0)
        self.assertEqual(report.trials[1].metrics["search_space.exhausted"], 1.0)

    def test_optuna_duplicate_recipe_is_pruned_before_evaluation(self):
        try:
            import optuna
        except ImportError:
            self.skipTest("optuna is not installed")

        evaluated_trials: list[int] = []

        def fake_trial(trial_number, params, config, *, tinybenchmarks_runner):
            evaluated_trials.append(trial_number)
            return QwenMultiObjectiveTrialResult(
                trial_number=trial_number,
                candidate_id=f"trial-{trial_number}",
                params=dict(params),
                benchmark_score=0.9,
                latency_p95_seconds=0.2,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                metrics={},
            )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial",
            side_effect=fake_trial,
        ):
            storage_url = f"sqlite:///{Path(directory) / 'study.db'}"
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="optuna-duplicate-prune",
                    study_name="optuna-duplicate-prune",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=2,
                    search_space=QwenMultiObjectiveSearchSpace(
                        depth_layer_min=20,
                        depth_layer_max=20,
                        depth_layer_counts=(1,),
                        width_keep_ratios=(1.0,),
                    ),
                    use_optuna=True,
                    optuna_storage_url=storage_url,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    width_group_discovery_enabled=False,
                    min_free_disk_gb=0.0,
                )
            )
            study = optuna.load_study(study_name="optuna-duplicate-prune", storage=storage_url)

        self.assertEqual(evaluated_trials, [0])
        self.assertEqual(report.completed_count, 1)
        self.assertEqual(report.failed_count, 0)
        self.assertEqual(report.pruned_count, 1)
        self.assertEqual(report.duplicate_candidate_count, 1)
        self.assertEqual(report.duplicate_pruned_count, 1)
        self.assertEqual(report.trials[1].state, "PRUNED")
        self.assertEqual(report.trials[1].metrics["search_space.duplicate_pruned"], 1.0)
        self.assertEqual(report.trials[1].metrics["materialization.skipped_per_trial"], 1.0)
        self.assertEqual(report.trials[1].latency_p95_seconds, FAILED_TRIAL_LATENCY_P95_SECONDS)
        self.assertEqual([trial.state for trial in study.trials], [optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED])

    def test_min_duration_mode_runs_additional_trials_and_reports_stop_reason(self):
        def fake_trial(trial_number, params, config, *, tinybenchmarks_runner):
            time.sleep(0.02)
            return QwenMultiObjectiveTrialResult(
                trial_number=trial_number,
                candidate_id=f"trial-{trial_number}",
                params=dict(params),
                benchmark_score=0.9,
                latency_p95_seconds=0.2,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                metrics={},
            )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial",
            side_effect=fake_trial,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="deadline-smoke",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                    min_duration_seconds=0.03,
                    max_deadline_trials=10,
                    use_optuna=False,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                )
            )
            payload = json.loads((Path(directory) / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))

        self.assertGreaterEqual(report.completed_count, 2)
        self.assertEqual(report.stop_reason, "min_duration_satisfied")
        self.assertGreaterEqual(report.wall_clock_seconds, 0.03)
        self.assertEqual(report.requested_duration_seconds, 0.03)
        self.assertEqual(report.effective_duration_gate, "min_duration_seconds")
        self.assertEqual(payload["stop_reason"], "min_duration_satisfied")
        self.assertEqual(payload["effective_duration_gate"], "min_duration_seconds")
        self.assertEqual(payload["actual_duration_seconds"], payload["wall_clock_seconds"])

    def test_when_both_duration_gates_are_set_stop_reason_uses_later_gate(self):
        def fake_trial(trial_number, params, config, *, tinybenchmarks_runner):
            time.sleep(0.02)
            return QwenMultiObjectiveTrialResult(
                trial_number=trial_number,
                candidate_id=f"trial-{trial_number}",
                params=dict(params),
                benchmark_score=0.9,
                latency_p95_seconds=0.2,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                metrics={},
            )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial",
            side_effect=fake_trial,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="both-gates",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                    run_until="0",
                    min_duration_seconds=0.03,
                    max_deadline_trials=10,
                    use_optuna=False,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                )
            )

        self.assertGreaterEqual(report.completed_count, 2)
        self.assertEqual(report.effective_duration_gate, "min_duration_seconds")
        self.assertEqual(report.stop_reason, "min_duration_satisfied")

    def test_deadline_mode_respects_max_deadline_trials_safety_cap(self):
        def fake_trial(trial_number, params, config, *, tinybenchmarks_runner):
            return QwenMultiObjectiveTrialResult(
                trial_number=trial_number,
                candidate_id=f"trial-{trial_number}",
                params=dict(params),
                benchmark_score=0.9,
                latency_p95_seconds=0.2,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                metrics={},
            )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial",
            side_effect=fake_trial,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="deadline-cap",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                    min_duration_seconds=60.0,
                    max_deadline_trials=2,
                    use_optuna=False,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                )
            )

        self.assertEqual(report.completed_count, 2)
        self.assertEqual(report.stop_reason, "max_deadline_trials_reached")

    def test_optuna_suggested_recipe_id_matches_evaluated_recipe(self):
        class RecordingTrial:
            def __init__(self):
                self.number = 0
                self.params = {}

            def suggest_categorical(self, name, choices):
                value = choices[1]
                self.params[name] = value
                return value

        trial = RecordingTrial()
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(depth_layer_min=20, depth_layer_max=22, depth_layer_counts=(1, 2)),
        )

        self.assertEqual(trial.params, {"recipe_id": params["recipe_id"]})
        self.assertEqual(params["recipe_id"], "depth=21|width=1.0|targets=self_attn,mlp")
        self.assertEqual(params["depth_layers"], (21,))

    def test_deterministic_smoke_writes_pareto_artifacts_and_objectives(self):
        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.75,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.75, metrics={"acc,none": 0.75}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        quality_result = fake_quality_report(0.01)
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/candidate"), artifact_uri="s3://candidate")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_candidate = types.SimpleNamespace(
            latency_p95_seconds=0.42,
            tokens_per_second=80.0,
            quality={"loss_regression": 0.01},
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=quality_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=2,
                    use_optuna=False,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_deployment_benchmark_mode=PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE,
                    per_trial_tinybenchmarks_enabled=True,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            report_path = Path(directory) / "qwen-multi-objective-report.json"
            pareto_path = Path(directory) / "qwen-pareto-front.json"
            report_written = report_path.exists()
            pareto_written = pareto_path.exists()

        self.assertEqual(report.completed_count, 2)
        self.assertTrue(report.per_trial_tinybenchmarks_enabled)
        self.assertEqual(report.trials[0].benchmark_score, 0.75)
        self.assertEqual(report.trials[0].latency_p95_seconds, 0.42)
        self.assertEqual(report.trials[0].metrics["per_trial.tinybenchmarks.enabled"], 1.0)
        self.assertEqual(report.trials[0].metrics["per_trial.tinybenchmarks.ran"], 1.0)
        self.assertEqual(report.trials[0].metrics["objective.quality_source.tinybenchmarks"], 1.0)
        self.assertEqual(report.materialization_policy, MATERIALIZATION_POLICY_PER_TRIAL)
        self.assertEqual(report.trials[0].materialization_policy, MATERIALIZATION_POLICY_PER_TRIAL)
        self.assertTrue(report_written)
        self.assertTrue(pareto_written)

    def test_per_trial_defaults_defer_deployment_benchmarking(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "default-skip",
        }
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/candidate"), artifact_uri="s3://candidate")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_candidate = types.SimpleNamespace(
            latency_p95_seconds=0.42,
            tokens_per_second=80.0,
            quality={"loss_regression": 0.01},
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))
        tinybenchmarks_runner = mock.MagicMock()

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=fake_quality_report(0.01),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ) as benchmark_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_candidate_kd"
        ) as kd_mock:
            trial = run_qwen_multi_objective_trial(
                0,
                params,
                QwenMultiObjectiveConfig(
                    run_id="default-skip",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                ),
                tinybenchmarks_runner=tinybenchmarks_runner,
            )

        tinybenchmarks_runner.assert_not_called()
        kd_mock.assert_not_called()
        benchmark_mock.assert_not_called()
        self.assertEqual(trial.state, "COMPLETE")
        self.assertTrue(trial.materialized)
        self.assertEqual(trial.benchmark_score, 0.99)
        self.assertEqual(trial.latency_p95_seconds, 0.11)
        self.assertEqual(trial.metrics["objective.latency_source.search_masked"], 1.0)
        self.assertEqual(trial.metrics["objective.latency_source.deployment"], 0.0)
        self.assertEqual(trial.metrics["per_trial.deployment_benchmark.deferred"], 1.0)
        self.assertEqual(trial.metrics["per_trial.deployment_benchmark.skipped"], 1.0)
        self.assertEqual(trial.metrics["per_trial.deployment_benchmark.ran"], 0.0)
        self.assertEqual(trial.metrics["objective.quality_source.search_proxy"], 1.0)
        self.assertEqual(trial.metrics["per_trial.kd.enabled"], 0.0)
        self.assertEqual(trial.metrics["per_trial.kd.skipped"], 1.0)
        self.assertEqual(trial.metrics["per_trial.tinybenchmarks.enabled"], 0.0)
        self.assertEqual(trial.metrics["per_trial.tinybenchmarks.skipped"], 1.0)
        self.assertEqual(trial.metrics["tinybenchmarks.skipped_per_trial_disabled"], 1.0)
        self.assertEqual(trial.metrics["per_trial.optimizer_latency_source.search_proxy"], 1.0)
        self.assertEqual(trial.metrics["per_trial.optimizer_latency_source.materialized_probe"], 0.0)
        self.assertEqual(trial.metrics["per_trial.materialized_probe.ran"], 0.0)
        self.assertEqual(
            trial.metrics[f"per_trial.quality_gate.stage.{PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED}"],
            1.0,
        )

    def test_per_trial_deferred_materialized_probe_sets_objective_latency(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "materialized-probe",
        }
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/candidate"), artifact_uri="s3://candidate")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_candidate = types.SimpleNamespace(
            latency_p50_seconds=0.18,
            latency_p95_seconds=0.22,
            tokens_per_second=91.0,
            generated_tokens=32,
            gpu_memory_allocated_mb=100.0,
            gpu_memory_peak_mb=120.0,
            gpu_memory_model_loaded_mb=110.0,
            gpu_memory_generation_peak_delta_mb=10.0,
            quality={"loss_regression": 0.01},
            benchmark_contract={
                "max_new_tokens": 8,
                "benchmark_iterations": 2,
                "warmup_iterations": 0,
                "prompt_batch_size": 1,
            },
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=fake_quality_report(0.01),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ) as benchmark_mock:
            trial = run_qwen_multi_objective_trial(
                0,
                params,
                QwenMultiObjectiveConfig(
                    run_id="materialized-probe",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_optimizer_latency_source=PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_MATERIALIZED_PROBE,
                    materialized_probe_benchmark_iterations=2,
                    materialized_probe_benchmark_warmup_iterations=0,
                    materialized_probe_max_new_tokens=8,
                ),
            )

        benchmark_config = benchmark_mock.call_args.args[0]
        self.assertEqual(benchmark_config.benchmark_iterations, 2)
        self.assertEqual(benchmark_config.warmup_iterations, 0)
        self.assertEqual(benchmark_config.max_new_tokens, 8)
        self.assertEqual(trial.latency_p95_seconds, 0.22)
        self.assertEqual(trial.metrics["objective.latency_p95_seconds"], 0.22)
        self.assertEqual(trial.metrics["objective.latency_source.search_masked"], 0.0)
        self.assertEqual(trial.metrics["objective.latency_source.materialized_probe"], 1.0)
        self.assertEqual(trial.metrics["objective.latency_source.deployment"], 0.0)
        self.assertEqual(trial.metrics["per_trial.deployment_benchmark.deferred"], 1.0)
        self.assertEqual(trial.metrics["per_trial.materialized_probe.completed"], 1.0)
        self.assertEqual(trial.metrics["materialized_probe.latency_p95_seconds"], 0.22)
        self.assertNotIn("deployment.latency_p95_seconds", trial.metrics)

    def test_per_trial_default_quality_gate_stage_is_post_kd_materialized(self):
        self.assertEqual(
            _effective_per_trial_quality_gate_stage(
                QwenMultiObjectiveConfig(materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL)
            ),
            PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED,
        )
        self.assertEqual(
            _effective_per_trial_quality_gate_stage(QwenMultiObjectiveConfig(materialization_policy=MATERIALIZATION_POLICY_LEAN)),
            PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY,
        )

    def test_per_trial_post_kd_quality_gate_allows_rejected_proxy_to_materialize(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "post-kd-gate",
        }
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/candidate"), artifact_uri="s3://candidate")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=fake_rejected_quality_report(),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ) as materialize_mock:
            trial = run_qwen_multi_objective_trial(
                0,
                params,
                QwenMultiObjectiveConfig(
                    run_id="post-kd-gate",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_deployment_benchmark_mode=PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DISABLED,
                ),
            )

        materialize_mock.assert_called_once()
        self.assertEqual(trial.state, "COMPLETE")
        self.assertTrue(trial.materialized)
        self.assertEqual(trial.metrics["quality.proxy.accepted"], 0.0)
        self.assertEqual(trial.metrics["per_trial.quality_gate.masked_proxy_rejection_deferred"], 1.0)
        self.assertEqual(trial.latency_p95_seconds, FAILED_TRIAL_LATENCY_P95_SECONDS)
        self.assertEqual(trial.objective_latency_score, FAILED_TRIAL_LATENCY_P95_SECONDS)
        self.assertEqual(trial.metrics["objective.latency_p95_seconds"], FAILED_TRIAL_LATENCY_P95_SECONDS)
        self.assertEqual(trial.metrics["search.latency_p95_seconds"], 0.5)
        self.assertEqual(trial.metrics["search.latency_skipped"], 1.0)
        self.assertEqual(
            trial.metrics[f"per_trial.quality_gate.stage.{PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED}"],
            1.0,
        )
        self.assertEqual(trial.metrics["quality.materialized.gate_skipped_missing_baseline"], 1.0)

    def test_per_trial_masked_proxy_stage_still_rejects_before_materialization(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "masked-proxy-gate",
        }

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=fake_rejected_quality_report(),
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates") as materialize_mock:
            trial = run_qwen_multi_objective_trial(
                0,
                params,
                QwenMultiObjectiveConfig(
                    run_id="masked-proxy-gate",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_quality_gate_stage=PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY,
                ),
            )

        materialize_mock.assert_not_called()
        self.assertEqual(trial.state, "FAIL")
        self.assertEqual(trial.failure_details["category"], "quality_gate")
        self.assertEqual(trial.metrics["per_trial.quality_gate.rejected_by_masked_proxy"], 1.0)

    def test_per_trial_post_materialization_quality_gate_uses_materialized_score(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "post-materialization-gate",
        }
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/candidate"), artifact_uri="s3://candidate")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=fake_rejected_quality_report(),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._materialized_heldout_quality_metrics",
            return_value={
                "quality.materialized.skipped_missing_baseline": 0.0,
                "quality.materialized.heldout_loss": 1.02,
                "quality.materialized.loss_regression": 0.02,
                "quality.materialized.perplexity": 2.8,
                "quality.materialized.score": 0.98,
                "quality.materialized.accepted": 1.0,
            },
        ):
            trial = run_qwen_multi_objective_trial(
                0,
                params,
                QwenMultiObjectiveConfig(
                    run_id="post-materialization-gate",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_quality_gate_stage=PER_TRIAL_QUALITY_GATE_STAGE_POST_MATERIALIZATION,
                    per_trial_deployment_benchmark_mode=PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DISABLED,
                ),
                baseline_metrics={"baseline.heldout_loss": 1.0},
            )

        self.assertEqual(trial.state, "COMPLETE")
        self.assertAlmostEqual(trial.benchmark_score, 0.98)
        self.assertEqual(trial.metrics["quality.materialized.gate_applied"], 1.0)
        self.assertEqual(trial.metrics["objective.quality_source.materialized_heldout"], 1.0)

    def test_materialized_heldout_quality_resolves_auto_device(self):
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
        )
        fake_tokenizer_cls = types.SimpleNamespace(from_pretrained=mock.Mock(return_value=object()))
        fake_model = mock.Mock()
        fake_model.to = mock.Mock()
        fake_model.eval = mock.Mock()
        fake_model_cls = object()
        fake_prompt_batch = object()
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._require_hf_runtime",
            return_value=(fake_torch, fake_tokenizer_cls, fake_model_cls),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.load_materialized_qwen_candidate_model",
            return_value=fake_model,
        ) as load_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._prepare_prompt_batch",
            return_value=fake_prompt_batch,
        ) as prepare_batch_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._heldout_next_token_loss",
            return_value=1.02,
        ) as loss_mock:
            metrics = _materialized_heldout_quality_metrics(
                QwenMultiObjectiveConfig(device="auto", heldout_prompts=("prompt",)),
                Path(directory),
                {"baseline.heldout_loss": 1.0},
            )

        fake_model.to.assert_called_once_with("cpu")
        self.assertEqual(load_mock.call_args.args, (Path(directory),))
        self.assertIs(load_mock.call_args.kwargs["model_cls"], fake_model_cls)
        self.assertNotIn("trust_remote_code", load_mock.call_args.kwargs["model_kwargs"])
        prepare_batch_mock.assert_called_once()
        self.assertEqual(prepare_batch_mock.call_args.kwargs["batch_size"], 8)
        self.assertEqual(loss_mock.call_args.args[4], "cpu")
        self.assertIs(loss_mock.call_args.kwargs["prompt_batch"], fake_prompt_batch)
        self.assertAlmostEqual(metrics["quality.materialized.score"], 0.98)

    def test_materialized_heldout_objective_uses_unit_baseline_scale(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="materialized-heldout",
            params={},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            metrics={
                "tinybenchmarks.skipped": 1.0,
                "objective.quality_source.search_proxy": 0.0,
                "objective.quality_source.materialized_heldout": 1.0,
            },
        )

        self.assertEqual(
            _baseline_objective_quality_score_for_result(
                result,
                {"baseline.tinybenchmarks.composite_score": 0.42},
            ),
            1.0,
        )

    def test_materialized_quality_gate_failure_deletes_local_artifact(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "post-materialization-reject",
        }
        with tempfile.TemporaryDirectory() as directory:
            candidate_dir = Path(directory) / "trial-0000" / "materialization" / "candidate"
            candidate_dir.mkdir(parents=True)
            (candidate_dir / "model.safetensors").write_text("placeholder", encoding="utf-8")
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri="s3://candidate")
            materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

            with mock.patch(
                "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
                return_value=fake_quality_report(0.01),
            ), mock.patch(
                "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
                return_value=materialization_result,
            ), mock.patch(
                "slm_optimizer.optimization.qwen_multi_objective._materialized_heldout_quality_metrics",
                return_value={
                    "quality.materialized.skipped_missing_baseline": 0.0,
                    "quality.materialized.heldout_loss": 1.2,
                    "quality.materialized.loss_regression": 0.2,
                    "quality.materialized.perplexity": 3.3,
                    "quality.materialized.score": 0.8,
                    "quality.materialized.accepted": 0.0,
                },
            ):
                trial = run_qwen_multi_objective_trial(
                    0,
                    params,
                    QwenMultiObjectiveConfig(
                        run_id="post-materialization-reject",
                        output_dir=Path(directory),
                        device="cpu",
                        materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                        per_trial_quality_gate_stage=PER_TRIAL_QUALITY_GATE_STAGE_POST_MATERIALIZATION,
                    ),
                    baseline_metrics={"baseline.heldout_loss": 1.0},
                )

            self.assertEqual(trial.state, "FAIL")
            self.assertFalse(trial.materialized)
            self.assertIsNone(trial.artifact_uri)
            self.assertFalse((Path(directory) / "trial-0000" / "materialization").exists())
            self.assertEqual(trial.metrics["materialization.retention.deleted"], 1.0)
            self.assertEqual(trial.metrics["materialization.retention.quality_gate_reject"], 1.0)

    def test_per_trial_deployment_benchmark_disabled_skips_inline_and_deferred_work(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "disabled-deploy-benchmark",
        }
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/candidate"), artifact_uri="s3://candidate")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=fake_quality_report(0.01),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
        ) as benchmark_mock:
            trial = run_qwen_multi_objective_trial(
                0,
                params,
                QwenMultiObjectiveConfig(
                    run_id="disabled-deploy-benchmark",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_deployment_benchmark_mode=PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DISABLED,
                ),
            )

        benchmark_mock.assert_not_called()
        self.assertEqual(trial.state, "COMPLETE")
        self.assertTrue(trial.materialized)
        self.assertEqual(trial.metrics["per_trial.deployment_benchmark.deferred"], 0.0)
        self.assertEqual(trial.metrics["per_trial.deployment_benchmark.skipped"], 1.0)
        self.assertEqual(trial.metrics["per_trial.deployment_benchmark.skipped_disabled"], 1.0)
        self.assertEqual(trial.metrics["per_trial.deployment_benchmark.ran"], 0.0)

    def test_deferred_per_trial_batch_benchmark_records_deployment_metrics_and_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            candidate_dir = output_dir / "candidate"
            candidate_dir.mkdir()
            materialization_dir = output_dir / "trial-0000" / "materialization"
            materialization_dir.mkdir(parents=True)
            (materialization_dir / "qwen-candidate-materialization-report.json").write_text(
                json.dumps(
                    {
                        "schema_version": "qwen-candidate-materialization-report-v1",
                        "materialized_count": 1,
                        "candidates": [
                            {
                                "candidate_id": "trial-0000",
                                "candidate_dir": str(candidate_dir),
                                "artifact_uri": "s3://candidate",
                                "pruning": {},
                                "quality": {"loss_regression": 0.01},
                                "validation": {"latency_claim_ready": True},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            benchmark_result = types.SimpleNamespace(
                failed_count=0,
                candidates=(
                    types.SimpleNamespace(
                        latency_p50_seconds=0.2,
                        latency_p95_seconds=0.25,
                        tokens_per_second=80.0,
                        generated_tokens=128,
                        gpu_memory_allocated_mb=1000.0,
                        gpu_memory_peak_mb=1200.0,
                        gpu_memory_model_loaded_mb=1100.0,
                        gpu_memory_model_load_delta_mb=1000.0,
                        gpu_memory_generation_peak_delta_mb=100.0,
                        gpu_memory_reserved_mb=1300.0,
                        load_time_seconds=1.0,
                        quality={"loss_regression": 0.01},
                        benchmark_contract={
                            "prompt_hash": "abc123",
                            "resolved_torch_dtype": "float16",
                            "max_new_tokens": 16,
                            "benchmark_iterations": 3,
                            "warmup_iterations": 1,
                        },
                    ),
                ),
            )
            result = QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="trial-0000",
                params={"depth_layers": (), "width_keep_ratio": 1.0, "width_targets": ("self_attn",)},
                benchmark_score=0.99,
                latency_p95_seconds=0.11,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                materialized=True,
                artifact_uri="s3://candidate",
                metrics={
                    "per_trial.deployment_benchmark.deferred": 1.0,
                    "per_trial.deployment_benchmark.ran": 0.0,
                    "per_trial.deployment_benchmark.completed": 0.0,
                    "per_trial.deployment_benchmark.failed": 0.0,
                    "per_trial.deployment_benchmark.skipped": 1.0,
                    "search.latency_p95_seconds": 0.11,
                    "materialized_probe.latency_p95_seconds": 0.22,
                    "per_trial.materialized_probe.completed": 1.0,
                    "objective.benchmark_score": 0.99,
                    "objective.latency_p95_seconds": 0.22,
                    "objective.latency_source.materialized_probe": 1.0,
                },
            )
            benchmark_prompts = ("deferred benchmark prompt", "second deferred benchmark prompt")

            with mock.patch(
                "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
                return_value=benchmark_result,
            ) as benchmark_mock:
                benchmarked = _benchmark_deferred_per_trial_candidate(
                    QwenMultiObjectiveConfig(
                        run_id="deferred-batch",
                        output_dir=output_dir,
                        device="cpu",
                        materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                        benchmark_prompts=benchmark_prompts,
                    ),
                    result,
                    baseline_metrics={"baseline.latency_p95_seconds": 0.5},
                    benchmark_gpu_device="0",
                )

        self.assertEqual(benchmarked.state, "COMPLETE")
        self.assertEqual(benchmarked.latency_p95_seconds, 0.25)
        self.assertEqual(benchmarked.benchmark_gpu_device, "0")
        self.assertEqual(benchmarked.metrics["per_trial.deployment_benchmark.completed"], 1.0)
        self.assertEqual(benchmarked.metrics["per_trial.deployment_benchmark.failed"], 0.0)
        self.assertEqual(benchmarked.metrics["objective.latency_source.deployment"], 1.0)
        self.assertEqual(benchmarked.metrics["objective.latency_source.materialized_probe"], 0.0)
        self.assertEqual(benchmarked.metrics["materialized_probe.latency_p95_seconds"], 0.22)
        self.assertEqual(benchmarked.metrics["deployment.latency_p95_seconds"], 0.25)
        self.assertEqual(benchmarked.benchmark_contract["prompt_hash"], "abc123")
        self.assertEqual(benchmark_mock.call_args.args[0].prompts, benchmark_prompts)

    def test_deferred_per_trial_serial_benchmark_uses_configured_benchmark_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            candidate_dir = output_dir / "candidate"
            candidate_dir.mkdir()
            materialization_dir = output_dir / "trial-0000" / "materialization"
            materialization_dir.mkdir(parents=True)
            (materialization_dir / "qwen-candidate-materialization-report.json").write_text(
                json.dumps(
                    {
                        "schema_version": "qwen-candidate-materialization-report-v1",
                        "materialized_count": 1,
                        "candidates": [
                            {
                                "candidate_id": "trial-0000",
                                "candidate_dir": str(candidate_dir),
                                "artifact_uri": "s3://candidate",
                                "pruning": {},
                                "quality": {"loss_regression": 0.01},
                                "validation": {"latency_claim_ready": True},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            benchmark_result = types.SimpleNamespace(
                failed_count=0,
                candidates=(
                    types.SimpleNamespace(
                        latency_p50_seconds=0.2,
                        latency_p95_seconds=0.25,
                        tokens_per_second=80.0,
                        quality={"loss_regression": 0.01},
                    ),
                ),
            )
            result = QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="trial-0000",
                params={"depth_layers": (), "width_keep_ratio": 1.0, "width_targets": ("self_attn",)},
                benchmark_score=0.99,
                latency_p95_seconds=0.11,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                materialized=True,
                artifact_uri="s3://candidate",
                metrics={
                    "per_trial.deployment_benchmark.deferred": 1.0,
                    "per_trial.deployment_benchmark.ran": 0.0,
                    "per_trial.deployment_benchmark.completed": 0.0,
                    "per_trial.deployment_benchmark.failed": 0.0,
                    "per_trial.deployment_benchmark.skipped": 1.0,
                    "search.latency_p95_seconds": 0.11,
                    "objective.benchmark_score": 0.99,
                    "objective.latency_p95_seconds": 0.11,
                },
            )

            def fake_benchmark(_config):
                self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "1")
                return benchmark_result

            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "9"}), mock.patch(
                "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
                side_effect=fake_benchmark,
            ):
                benchmarked = _benchmark_deferred_per_trial_candidate_serial(
                    QwenMultiObjectiveConfig(
                        run_id="deferred-serial",
                        output_dir=output_dir,
                        device="cpu",
                        materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                        benchmark_gpu_devices=("1",),
                        benchmark_max_parallelism=1,
                    ),
                    result,
                    baseline_metrics={"baseline.latency_p95_seconds": 0.5},
                )
                self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "9")

        self.assertEqual(benchmarked.state, "COMPLETE")
        self.assertEqual(benchmarked.benchmark_gpu_device, "1")
        self.assertEqual(benchmarked.metrics["per_trial.deployment_benchmark.completed"], 1.0)

    def test_deferred_per_trial_benchmark_failure_resets_proxy_objective_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            candidate_dir = output_dir / "candidate"
            candidate_dir.mkdir()
            materialization_dir = output_dir / "trial-0000" / "materialization"
            materialization_dir.mkdir(parents=True)
            (materialization_dir / "qwen-candidate-materialization-report.json").write_text(
                json.dumps(
                    {
                        "schema_version": "qwen-candidate-materialization-report-v1",
                        "materialized_count": 1,
                        "candidates": [
                            {
                                "candidate_id": "trial-0000",
                                "candidate_dir": str(candidate_dir),
                                "artifact_uri": "s3://candidate",
                                "pruning": {},
                                "quality": {"loss_regression": 0.01},
                                "validation": {"latency_claim_ready": True},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            result = QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="trial-0000",
                params={"depth_layers": (), "width_keep_ratio": 1.0, "width_targets": ("self_attn",)},
                benchmark_score=0.99,
                latency_p95_seconds=0.11,
                objective_quality_score=0.99,
                objective_latency_score=0.11,
                objective_quality_retention=0.99,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                materialized=True,
                artifact_uri="s3://candidate",
                metrics={
                    "per_trial.deployment_benchmark.deferred": 1.0,
                    "per_trial.deployment_benchmark.ran": 0.0,
                    "per_trial.deployment_benchmark.completed": 0.0,
                    "per_trial.deployment_benchmark.failed": 0.0,
                    "per_trial.deployment_benchmark.skipped": 1.0,
                    "search.latency_p95_seconds": 0.11,
                    "objective.benchmark_score": 0.99,
                    "objective.latency_p95_seconds": 0.11,
                },
            )

            with mock.patch(
                "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
                side_effect=RuntimeError("deferred benchmark failed"),
            ):
                failed = _benchmark_deferred_per_trial_candidate(
                    QwenMultiObjectiveConfig(
                        run_id="deferred-failure",
                        output_dir=output_dir,
                        device="cpu",
                        materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    ),
                    result,
                    baseline_metrics={"baseline.latency_p95_seconds": 0.5},
                    benchmark_gpu_device="0",
                )

        self.assertEqual(failed.state, "FAIL")
        self.assertEqual(failed.benchmark_score, 0.0)
        self.assertEqual(failed.latency_p95_seconds, FAILED_TRIAL_LATENCY_P95_SECONDS)
        self.assertEqual(failed.objective_quality_score, 0.0)
        self.assertEqual(failed.objective_latency_score, FAILED_TRIAL_LATENCY_P95_SECONDS)
        self.assertEqual(failed.objective_quality_retention, 0.0)
        self.assertEqual(failed.metrics["objective.benchmark_score"], 0.0)
        self.assertEqual(failed.metrics["objective.latency_p95_seconds"], FAILED_TRIAL_LATENCY_P95_SECONDS)
        self.assertEqual(failed.metrics["per_trial.deployment_benchmark.failed"], 1.0)

    def test_deferred_per_trial_report_recomputes_pareto_and_finalists_after_benchmarks(self):
        def fake_trial(trial_number, params, config, **_kwargs):
            return QwenMultiObjectiveTrialResult(
                trial_number=trial_number,
                candidate_id=f"trial-{trial_number:04d}",
                params=dict(params),
                benchmark_score=0.95 if trial_number == 0 else 0.9,
                latency_p95_seconds=0.1 if trial_number == 0 else 0.2,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=config.materialization_policy,
                materialized=True,
                artifact_uri=f"s3://trial-{trial_number:04d}",
                metrics={
                    "per_trial.deployment_benchmark.deferred": 1.0,
                    "per_trial.deployment_benchmark.ran": 0.0,
                    "per_trial.deployment_benchmark.completed": 0.0,
                    "per_trial.deployment_benchmark.failed": 0.0,
                    "per_trial.deployment_benchmark.skipped": 1.0,
                    "objective.benchmark_score": 0.95 if trial_number == 0 else 0.9,
                    "objective.latency_p95_seconds": 0.1 if trial_number == 0 else 0.2,
                },
            )

        def fake_deferred_benchmark(_config, ranked, _baseline_metrics):
            updated = []
            for result in ranked:
                if result.trial_number == 0:
                    updated.append(
                        replace(
                            result,
                            state="FAIL",
                            benchmark_score=0.0,
                            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
                            metrics={
                                **result.metrics,
                                "per_trial.deployment_benchmark.completed": 0.0,
                                "per_trial.deployment_benchmark.failed": 1.0,
                                "objective.benchmark_score": 0.0,
                                "objective.latency_p95_seconds": FAILED_TRIAL_LATENCY_P95_SECONDS,
                            },
                            failure_modes=("deferred benchmark failed",),
                        )
                    )
                else:
                    updated.append(
                        replace(
                            result,
                            latency_p95_seconds=0.2,
                            benchmark_contract={"prompt_hash": "deferred-prompt-hash"},
                            metrics={
                                **result.metrics,
                                "per_trial.deployment_benchmark.completed": 1.0,
                                "per_trial.deployment_benchmark.failed": 0.0,
                                "objective.latency_p95_seconds": 0.2,
                            },
                        )
                    )
            return tuple(updated)

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_baseline_evaluation",
            return_value={"baseline.latency_p95_seconds": 1.0, "baseline.objective.benchmark_score": 1.0},
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._read_baseline_benchmark_contract",
            return_value={},
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._with_width_pruning_group_preflight",
            side_effect=lambda config: config,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_trial_with_resident_quality_evaluator",
            side_effect=fake_trial,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._benchmark_deferred_per_trial_candidates",
            side_effect=fake_deferred_benchmark,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="deferred-rerank",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=2,
                    use_optuna=False,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    finalist_top_k=1,
                    pareto_finalist_top_k=1,
                    min_free_disk_gb=0.0,
                ),
                tinybenchmarks_runner=mock.MagicMock(),
            )

        failed = next(trial for trial in report.trials if trial.trial_number == 0)
        retained = next(trial for trial in report.trials if trial.trial_number == 1)
        self.assertEqual(report.completed_count, 1)
        self.assertEqual(report.failed_count, 1)
        self.assertEqual(report.pareto_count, 1)
        self.assertFalse(failed.pareto_candidate)
        self.assertFalse(failed.finalist_candidate)
        self.assertTrue(retained.pareto_candidate)
        self.assertTrue(retained.finalist_candidate)
        self.assertEqual(retained.benchmark_contract["prompt_hash"], "deferred-prompt-hash")

    def test_per_trial_uses_reserved_benchmark_prompts_for_search_and_deployment_benchmarks(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "benchmark-prompts",
        }
        benchmark_prompts = ("reserved benchmark prompt", "second reserved benchmark prompt")
        materialization_result = types.SimpleNamespace(
            materialized_count=1,
            skipped_candidates=(),
            candidates=(types.SimpleNamespace(candidate_dir=Path("/tmp/candidate"), artifact_uri="s3://candidate"),),
        )
        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p95_seconds=0.42,
                    tokens_per_second=80.0,
                    quality={"loss_regression": 0.01},
                ),
            ),
        )

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=fake_quality_report(0.01),
        ) as quality_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ) as benchmark_mock:
            trial = run_qwen_multi_objective_trial(
                0,
                params,
                QwenMultiObjectiveConfig(
                    run_id="benchmark-prompts",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_deployment_benchmark_mode=PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE,
                    benchmark_prompts=benchmark_prompts,
                ),
            )

        self.assertEqual(trial.state, "COMPLETE")
        self.assertEqual(quality_mock.call_args.args[0].benchmark_prompts, benchmark_prompts)
        self.assertEqual(benchmark_mock.call_args.args[0].prompts, benchmark_prompts)

    def test_inline_benchmark_preserves_materialized_heldout_quality_metrics(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "inline-materialized-quality",
        }
        materialization_result = types.SimpleNamespace(
            materialized_count=1,
            skipped_candidates=(),
            candidates=(types.SimpleNamespace(candidate_dir=Path("/tmp/candidate"), artifact_uri="s3://candidate"),),
        )
        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p95_seconds=0.42,
                    tokens_per_second=80.0,
                    quality={"loss_regression": 0.91},
                ),
            ),
        )

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=fake_rejected_quality_report(),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._materialized_heldout_quality_metrics",
            return_value={
                "quality.materialized.skipped_missing_baseline": 0.0,
                "quality.materialized.heldout_loss": 1.08,
                "quality.materialized.loss_regression": 0.08,
                "quality.materialized.perplexity": 2.95,
                "quality.materialized.score": 0.92,
                "quality.materialized.accepted": 1.0,
            },
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            trial = run_qwen_multi_objective_trial(
                0,
                params,
                QwenMultiObjectiveConfig(
                    run_id="inline-materialized-quality",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_deployment_benchmark_mode=PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE,
                ),
                baseline_metrics={"baseline.heldout_loss": 1.0},
            )

        self.assertEqual(trial.state, "COMPLETE")
        self.assertEqual(trial.metrics["objective.quality_source.materialized_heldout"], 1.0)
        self.assertAlmostEqual(trial.metrics["quality.loss_regression"], 0.08)
        self.assertNotEqual(trial.metrics["quality.loss_regression"], 0.91)
        self.assertAlmostEqual(trial.latency_p95_seconds, 0.42)

    def test_per_trial_stage_state_is_reported_to_summary_mlflow_metrics(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="trial-0",
            params={"depth_layer": 20},
            benchmark_score=0.99,
            latency_p95_seconds=0.42,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            finalist_candidate=False,
            materialized=True,
            artifact_uri="s3://candidate",
            recipe={"candidate_id": "trial-0"},
            metrics={
                "per_trial.kd.enabled": 0.0,
                "per_trial.kd.ran": 0.0,
                "per_trial.kd.failed": 0.0,
                "per_trial.kd.skipped": 1.0,
                "per_trial.tinybenchmarks.enabled": 0.0,
                "per_trial.tinybenchmarks.ran": 0.0,
                "per_trial.tinybenchmarks.failed": 0.0,
                "per_trial.tinybenchmarks.skipped": 1.0,
                "per_trial.deployment_benchmark.deferred": 1.0,
                "per_trial.deployment_benchmark.ran": 0.0,
                "per_trial.deployment_benchmark.completed": 0.0,
                "per_trial.deployment_benchmark.failed": 0.0,
                "per_trial.deployment_benchmark.skipped": 1.0,
            },
        )
        report = qwen_report_with_trials(
            (trial,),
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            per_trial_kd_enabled=False,
            per_trial_tinybenchmarks_enabled=False,
        )

        with tempfile.TemporaryDirectory() as directory:
            metrics = _mlflow_summary_metrics(Path(directory), report)
        params = _mlflow_summary_params(report)
        payload = report.to_dict()

        self.assertFalse(payload["per_trial_kd_enabled"])
        self.assertFalse(payload["per_trial_tinybenchmarks_enabled"])
        self.assertEqual(payload["per_trial_deployment_benchmark_mode"], PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED)
        self.assertEqual(params["per_trial_kd_enabled"], "false")
        self.assertEqual(params["per_trial_tinybenchmarks_enabled"], "false")
        self.assertEqual(params["per_trial_deployment_benchmark_mode"], PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED)
        self.assertEqual(metrics["summary.per_trial_kd_enabled"], 0.0)
        self.assertEqual(metrics["summary.per_trial_kd_ran_count"], 0.0)
        self.assertEqual(metrics["summary.per_trial_kd_failed_count"], 0.0)
        self.assertEqual(metrics["summary.per_trial_kd_skipped_count"], 1.0)
        self.assertEqual(metrics["summary.per_trial_tinybenchmarks_enabled"], 0.0)
        self.assertEqual(metrics["summary.per_trial_tinybenchmarks_ran_count"], 0.0)
        self.assertEqual(metrics["summary.per_trial_tinybenchmarks_failed_count"], 0.0)
        self.assertEqual(metrics["summary.per_trial_tinybenchmarks_skipped_count"], 1.0)
        self.assertEqual(metrics["summary.per_trial_deployment_benchmark_mode_deferred"], 1.0)
        self.assertEqual(metrics["summary.per_trial_deployment_benchmark_deferred_count"], 1.0)
        self.assertEqual(metrics["summary.per_trial_deployment_benchmark_completed_count"], 0.0)
        self.assertEqual(metrics["summary.per_trial_deployment_benchmark_failed_count"], 0.0)
        self.assertEqual(metrics["summary.per_trial_deployment_benchmark_skipped_count"], 1.0)
        self.assertEqual(payload["per_trial_quality_gate_stage"], PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY)
        self.assertEqual(params["per_trial_quality_gate_stage"], PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY)
        self.assertEqual(metrics["summary.per_trial_quality_gate_stage_masked_proxy"], 1.0)

    def test_per_trial_retention_deletes_non_retained_materialization_dirs(self):
        fake_run = mock.MagicMock()
        fake_run.info.run_id = "retention-run"
        fake_run.__enter__.return_value = fake_run
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_metrics=mock.MagicMock(),
            set_tags=mock.MagicMock(),
        )
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            retained_dir = output_dir / "trial-0001" / "materialization"
            deleted_dir = output_dir / "trial-0002" / "materialization"
            retained_dir.mkdir(parents=True)
            deleted_dir.mkdir(parents=True)
            (deleted_dir / "model.safetensors").write_text("placeholder", encoding="utf-8")
            trials = (
                QwenMultiObjectiveTrialResult(
                    trial_number=1,
                    candidate_id="retained",
                    params={},
                    benchmark_score=0.9,
                    latency_p95_seconds=0.2,
                    state="COMPLETE",
                    pareto_candidate=True,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    finalist_candidate=True,
                    pareto_finalist_retained=True,
                    materialized=True,
                    metrics={"materialization.retained_artifact": 1.0},
                ),
                QwenMultiObjectiveTrialResult(
                    trial_number=2,
                    candidate_id="deleted",
                    params={},
                    benchmark_score=0.8,
                    latency_p95_seconds=0.3,
                    state="COMPLETE",
                    pareto_candidate=False,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    materialized=True,
                    mlflow_run_id="mlflow-deleted",
                    metrics={"materialization.retained_artifact": 1.0},
                ),
                QwenMultiObjectiveTrialResult(
                    trial_number=3,
                    candidate_id="already-deleted",
                    params={},
                    benchmark_score=0.0,
                    latency_p95_seconds=0.0,
                    state="FAIL",
                    pareto_candidate=False,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    materialized=True,
                    mlflow_run_id="mlflow-already-deleted",
                    metrics={
                        "materialization.retention.deleted": 1.0,
                        "materialization.retention.quality_gate_reject": 1.0,
                    },
                ),
            )

            with mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}):
                retained = _apply_per_trial_artifact_retention(
                    QwenMultiObjectiveConfig(
                        output_dir=output_dir,
                        materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                        mlflow_tracking_uri="http://mlflow.example:5000",
                    ),
                    trials,
                )

            self.assertTrue(retained_dir.exists())
            self.assertFalse(deleted_dir.exists())
            by_trial = {trial.trial_number: trial for trial in retained}
            self.assertEqual(by_trial[1].metrics["materialization.retained_artifact"], 1.0)
            self.assertEqual(by_trial[2].metrics["materialization.retained_artifact"], 0.0)
            self.assertEqual(by_trial[2].metrics["materialization.retention.deleted"], 1.0)
            self.assertEqual(by_trial[3].metrics["materialization.retained_artifact"], 0.0)
            self.assertEqual(by_trial[3].metrics["materialization.retention.non_complete"], 1.0)
            self.assertEqual(by_trial[3].metrics["materialization.retention.deleted"], 1.0)
            self.assertEqual(by_trial[3].metrics["materialization.retention.quality_gate_reject"], 1.0)
            logged_metrics = [call.args[0] for call in fake_mlflow.log_metrics.call_args_list]
            self.assertIn(
                {
                    "materialization.retained_artifact": 0.0,
                    "materialization.retention.finalist": 0.0,
                    "materialization.retention.pareto": 0.0,
                    "materialization.retention.deleted": 1.0,
                    "materialization.retention.non_retained": 1.0,
                },
                logged_metrics,
            )
            self.assertTrue(
                any(
                    metrics.get("materialization.retention.quality_gate_reject") == 1.0
                    and metrics.get("materialization.retention.deleted") == 1.0
                    for metrics in logged_metrics
                )
            )

    def test_per_trial_quality_gate_metrics_are_reported_to_prometheus(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="trial-0",
            params={},
            benchmark_score=0.8,
            latency_p95_seconds=0.3,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            materialized=True,
            metrics={
                "per_trial.quality_gate.masked_proxy_rejection_deferred": 1.0,
                "per_trial.materialized_probe.ran": 1.0,
                "per_trial.materialized_probe.completed": 1.0,
                "per_trial.materialized_probe.failed": 0.0,
                "quality.materialized.gate_applied": 1.0,
                "materialization.retention.deleted": 1.0,
            },
        )
        report = qwen_report_with_trials(
            (trial,),
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            per_trial_optimizer_latency_source=PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_MATERIALIZED_PROBE,
            per_trial_quality_gate_stage=PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED,
        )

        with tempfile.TemporaryDirectory() as directory:
            prometheus = _prometheus_metrics(Path(directory), report)

        self.assertIn(
            'slm_qwen_optimizer_per_trial_quality_gate_stage{stage="post_kd_materialized"} 1.0',
            prometheus,
        )
        self.assertIn("slm_qwen_optimizer_per_trial_masked_proxy_rejections_deferred 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_per_trial_materialized_quality_gate_applied 1.0", prometheus)
        self.assertIn(
            'slm_qwen_optimizer_per_trial_optimizer_latency_source{source="materialized_probe"} 1.0',
            prometheus,
        )
        self.assertIn("slm_qwen_optimizer_per_trial_materialized_probe_ran 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_per_trial_materialized_probe_completed 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_per_trial_materialized_probe_failed 0.0", prometheus)
        self.assertIn("slm_qwen_optimizer_per_trial_retention_deleted 1.0", prometheus)

    def test_default_lean_policy_materializes_only_finalists_after_search(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.02, 0.03)]
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/finalist"), artifact_uri="s3://finalist")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_candidate = types.SimpleNamespace(
            latency_p95_seconds=0.33,
            tokens_per_second=90.0,
            quality={"loss_regression": 0.01},
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.82,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.82, metrics={"acc,none": 0.82}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ) as materialize_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ) as benchmark_mock:
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=1,
                    latency_calibration_enabled=False,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )

        self.assertEqual(materialize_mock.call_count, 2)
        self.assertEqual(benchmark_mock.call_count, 2)
        self.assertEqual(report.materialization_policy, MATERIALIZATION_POLICY_LEAN)
        self.assertEqual(report.completed_count, 3)
        finalists = [trial for trial in report.trials if trial.finalist_candidate]
        non_finalists = [trial for trial in report.trials if not trial.finalist_candidate]
        self.assertEqual(len(finalists), 2)
        self.assertTrue(all(trial.materialized for trial in finalists))
        self.assertTrue(all(trial.artifact_uri == "s3://finalist" for trial in finalists))
        self.assertTrue(all(trial.benchmark_score == 0.82 for trial in finalists))
        self.assertTrue(all(trial.latency_p95_seconds == 0.33 for trial in finalists))
        self.assertTrue(all(trial.artifact_uri is None for trial in non_finalists))
        self.assertTrue(all(not trial.materialized for trial in non_finalists))
        self.assertIn("pruning", non_finalists[0].recipe)
        self.assertEqual(non_finalists[0].recipe["base_model_id"], "Qwen/Qwen2-1.5B")
        self.assertEqual(non_finalists[0].metrics["materialization.skipped_per_trial"], 1.0)
        self.assertEqual(non_finalists[0].metrics["objective.benchmark_score"], 0.97)

    def test_lean_finalist_materialization_failure_records_details_and_report_artifact(self):
        quality_result = fake_quality_report(0.01)
        materialization_result = types.SimpleNamespace(
            materialized_count=0,
            skipped_candidates=({"reason": "structural loader failed"},),
            candidates=(),
        )
        fake_run = mock.MagicMock()
        fake_run.info.run_id = "mlflow-finalist-failure"
        fake_run.__enter__.return_value = fake_run
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_params=mock.MagicMock(),
            log_metrics=mock.MagicMock(),
            set_tags=mock.MagicMock(),
            log_dict=mock.MagicMock(),
        )
        resident_evaluator = FakeResidentQualityEvaluator(quality_result)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="finalist-materialization-failure",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                    finalist_top_k=1,
                    latency_calibration_enabled=False,
                    use_optuna=False,
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    min_free_disk_gb=0.0,
                ),
                tinybenchmarks_runner=lambda _config: None,
            )
            failure_artifact = json.loads(
                (Path(directory) / "qwen-finalist-failure-details.json").read_text(encoding="utf-8")
            )
            markdown = (Path(directory) / "qwen-finalist-summary.md").read_text(encoding="utf-8")

        failed = report.trials[0]
        self.assertTrue(failed.finalist_candidate)
        self.assertEqual(failed.state, "FAIL")
        self.assertEqual(failed.failure_details["schema_version"], "qwen-finalist-failure-v1")
        self.assertEqual(failed.failure_details["classification"], "materialization_failure")
        self.assertEqual(failed.failure_details["category"], "materialization")
        self.assertEqual(failed.failure_details["stage"], "finalist_materialization")
        self.assertEqual(failed.failure_details["exception_type"], "RuntimeError")
        self.assertIn("structural loader failed", failed.failure_details["exception_message"])
        self.assertIn("Traceback", failed.failure_details["traceback"])
        self.assertIn("loki_hint", failed.failure_details)
        self.assertEqual(failure_artifact["failed_finalist_count"], 1)
        self.assertEqual(failure_artifact["failures"][0]["candidate_id"], failed.candidate_id)
        self.assertEqual(failure_artifact["failures"][0]["stage"], "finalist_materialization")
        self.assertIn("finalist_materialization", markdown)
        self.assertIn("structural loader failed", markdown)
        failure_log_calls = [
            call.args[0]
            for call in fake_mlflow.log_dict.call_args_list
            if len(call.args) > 1 and call.args[1] == "failure-details.json"
        ]
        self.assertTrue(any(payload.get("schema_version") == "qwen-finalist-failure-v1" for payload in failure_log_calls))
        tag_payloads = [call.args[0] for call in fake_mlflow.set_tags.call_args_list]
        self.assertTrue(
            any(
                tags.get("slm.trial.state") == "FAIL"
                and tags.get("slm.failure.classification") == "materialization_failure"
                for tags in tag_payloads
            )
        )

    def test_lean_finalist_benchmark_failure_records_details_and_report_artifact(self):
        quality_result = fake_quality_report(0.01)
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/finalist"), artifact_uri="s3://finalist", pruning={})
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_result = types.SimpleNamespace(
            failed_count=1,
            candidates=(types.SimpleNamespace(failure_modes=("list index out of range",)),),
        )

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.82,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.82, metrics={"acc,none": 0.82}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        resident_evaluator = FakeResidentQualityEvaluator(quality_result)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="finalist-benchmark-failure",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                    finalist_top_k=1,
                    latency_calibration_enabled=False,
                    use_optuna=False,
                    min_free_disk_gb=0.0,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            failure_artifact = json.loads(
                (Path(directory) / "qwen-finalist-failure-details.json").read_text(encoding="utf-8")
            )
            markdown = (Path(directory) / "qwen-finalist-summary.md").read_text(encoding="utf-8")

        failed = report.trials[0]
        self.assertEqual(failed.state, "FAIL")
        self.assertEqual(failed.failure_details["classification"], "benchmark_failure")
        self.assertEqual(failed.failure_details["category"], "benchmark")
        self.assertEqual(failed.failure_details["stage"], "finalist_benchmark")
        self.assertEqual(failed.failure_details["exception_type"], "RuntimeError")
        self.assertIn("list index out of range", failed.failure_details["exception_message"])
        self.assertIn("Traceback", failed.failure_details["traceback"])
        self.assertEqual(failure_artifact["failures"][0]["stage"], "finalist_benchmark")
        self.assertIn("finalist_benchmark", markdown)
        self.assertIn("list index out of range", markdown)

    def test_lean_finalist_materialization_can_use_width_dense_fallback_for_smoke(self):
        quality_result = fake_quality_report(0.01)
        manifest = types.SimpleNamespace(
            candidate_dir=Path("/tmp/finalist"),
            artifact_uri="s3://finalist",
            pruning={"width_materialization": "dense_mask_fallback"},
        )
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_candidate = types.SimpleNamespace(
            latency_p95_seconds=0.33,
            tokens_per_second=90.0,
            quality={"loss_regression": 0.01},
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.82,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.82, metrics={"acc,none": 0.82}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        resident_evaluator = FakeResidentQualityEvaluator(quality_result)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ) as materialize_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="width-dense-fallback",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                    finalist_top_k=1,
                    latency_calibration_enabled=False,
                    use_optuna=False,
                    search_space=QwenMultiObjectiveSearchSpace(
                        depth_layer_min=20,
                        depth_layer_max=20,
                        depth_layer_counts=(1,),
                        width_keep_ratios=(0.95,),
                    ),
                    width_group_discovery_enabled=False,
                    allow_width_dense_fallback=True,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )

        materialize_config = materialize_mock.call_args.args[0]
        self.assertTrue(materialize_config.allow_width_dense_fallback)
        self.assertEqual(report.trials[0].metrics["materialization.width_dense_fallback"], 1.0)

    def test_width_group_preflight_runs_once_before_search_when_width_enabled(self):
        quality_result = fake_quality_report(0.01)
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/finalist"), artifact_uri="s3://finalist")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_candidate = types.SimpleNamespace(
            latency_p95_seconds=0.33,
            tokens_per_second=90.0,
            quality={"loss_regression": 0.01},
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.82,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.82, metrics={"acc,none": 0.82}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        group_map = discover_qwen_width_pruning_groups(TinyPreflightQwen(), model_id="tiny-qwen", max_workers=1)
        resident_evaluator = FakeResidentQualityEvaluator(quality_result, width_group_map=group_map)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="width-preflight",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                    use_optuna=False,
                    min_free_disk_gb=0.0,
                    search_space=QwenMultiObjectiveSearchSpace(width_keep_ratios=(0.95,)),
                    latency_calibration_enabled=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            group_map_path = Path(report.width_pruning_group_map_path or "")
            group_map_written = group_map_path.exists()
            payload = json.loads((Path(directory) / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))

        self.assertTrue(group_map_written)
        self.assertTrue(report.width_pruning_group_map_hash)
        self.assertEqual(payload["width_pruning_group_map_hash"], report.width_pruning_group_map_hash)
        self.assertEqual(report.trials[0].recipe["pruning"]["width_pruning_group_map_hash"], report.width_pruning_group_map_hash)
        self.assertTrue(report.trials[0].params["width_group_ids"])
        self.assertTrue(report.trials[0].params["width_structured"])
        self.assertIn("width_target_family", report.trials[0].params)
        self.assertEqual(report.trials[0].params["width_group_count"], len(report.trials[0].params["width_group_ids"]))
        self.assertTrue(report.trials[0].recipe["pruning"]["width_structured"])
        search_config = resident_evaluator.evaluate.call_args.args[0]
        self.assertEqual(search_config.width_pruning_group_map_path, report.width_pruning_group_map_path)

    def test_root_width_group_map_is_available_to_trial_materialization(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            source = output_dir / "qwen-width-pruning-group-map.json"
            quality_dir = output_dir / "trial-0001" / "quality"
            quality_dir.mkdir(parents=True)
            source.write_text('{"schema_version":"test"}', encoding="utf-8")

            _ensure_quality_report_width_group_map(
                QwenMultiObjectiveConfig(
                    output_dir=output_dir,
                    width_pruning_group_map_path=str(source),
                ),
                quality_dir,
            )

            copied = quality_dir / "qwen-width-pruning-group-map.json"
            self.assertTrue(copied.exists())
            self.assertEqual(copied.read_text(encoding="utf-8"), source.read_text(encoding="utf-8"))

    def test_root_width_group_map_refreshes_stale_trial_materialization_map(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            source = output_dir / "qwen-width-pruning-group-map.json"
            quality_dir = output_dir / "trial-0001" / "quality"
            target = quality_dir / "qwen-width-pruning-group-map.json"
            quality_dir.mkdir(parents=True)
            source.write_text('{"schema_version":"current"}', encoding="utf-8")
            target.write_text('{"schema_version":"stale"}', encoding="utf-8")

            _ensure_quality_report_width_group_map(
                QwenMultiObjectiveConfig(
                    output_dir=output_dir,
                    width_pruning_group_map_path=str(source),
                ),
                quality_dir,
            )

            self.assertEqual(target.read_text(encoding="utf-8"), source.read_text(encoding="utf-8"))

    def test_lean_policy_proxy_score_prevents_every_trial_becoming_pareto(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.03, 0.05)]
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/finalist"), artifact_uri="s3://finalist")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_candidate = types.SimpleNamespace(
            latency_p95_seconds=0.29,
            tokens_per_second=95.0,
            quality={"loss_regression": 0.01},
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.83,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.83, metrics={"acc,none": 0.83}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ) as materialize_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ) as benchmark_mock:
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=1,
                    latency_calibration_enabled=False,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )

        self.assertEqual(materialize_mock.call_count, 2)
        self.assertEqual(benchmark_mock.call_count, 2)
        finalists = [trial for trial in report.trials if trial.finalist_candidate]
        non_finalists = [trial for trial in report.trials if not trial.finalist_candidate]
        self.assertEqual(len(finalists), 2)
        self.assertEqual(
            sorted(trial.metrics["quality.proxy_score"] for trial in finalists),
            [0.97, 0.99],
        )
        self.assertTrue(all(trial.benchmark_score == 0.83 for trial in finalists))
        self.assertEqual(len(non_finalists), 1)
        self.assertEqual(non_finalists[0].metrics["quality.proxy_score"], 0.95)
        self.assertEqual(report.pareto_count, 1)

    def test_latency_calibration_defaults_to_finalists_then_non_finalists_and_cleans_artifacts(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.02, 0.03)]
        materialization_dirs = []

        def fake_materialize(config):
            materialization_dirs.append(config.output_dir)
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.8,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.8, metrics={"acc,none": 0.8}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_results = [
            types.SimpleNamespace(
                failed_count=0,
                candidates=(
                    types.SimpleNamespace(
                        latency_p95_seconds=latency,
                        tokens_per_second=100.0,
                        quality={"loss_regression": 0.01},
                    ),
                ),
            )
            for latency in (0.25, 0.4)
        ]

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            side_effect=benchmark_results,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=0,
                    latency_calibration_count=2,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            finalist_dirs = [path for path in materialization_dirs if path.name == "finalist-materialization"]
            calibration_dirs = [path for path in materialization_dirs if path.name == "calibration-materialization"]
            finalist_dir_exists = finalist_dirs[0].exists()
            calibration_dir_exists = calibration_dirs[0].exists()

        calibrated = [trial for trial in report.trials if "deployment.latency_p95_seconds" in trial.metrics]
        finalists = [trial for trial in report.trials if trial.finalist_candidate]
        non_finalist_calibrated = [trial for trial in calibrated if not trial.finalist_candidate]
        self.assertEqual(len(calibrated), 2)
        self.assertEqual(len(finalists), 1)
        self.assertEqual(len(non_finalist_calibrated), 1)
        self.assertTrue(finalists[0].materialized)
        self.assertFalse(non_finalist_calibrated[0].materialized)
        self.assertIsNone(non_finalist_calibrated[0].artifact_uri)
        self.assertIn("latency.calibration.search_to_deployment_error_seconds", finalists[0].metrics)
        self.assertIn("latency.calibration.search_to_deployment_rank_correlation", finalists[0].metrics)
        self.assertTrue(finalist_dir_exists)
        self.assertFalse(calibration_dir_exists)

    def test_per_trial_latency_calibration_metrics_compare_search_and_deployment_p95(self):
        metrics = _metrics_with_single_latency_calibration(
            {
                "search.latency_p95_seconds": 0.25,
                "deployment.latency_p95_seconds": 0.3,
            },
            trial_latency_p95_seconds=0.3,
        )

        self.assertAlmostEqual(metrics["latency.calibration.search_to_deployment_error_seconds"], 0.05)
        self.assertAlmostEqual(metrics["latency.calibration.search_to_deployment_error_percent"], 20.0)

    def _latency_calibration_report(
        self,
        pairs: tuple[tuple[float, float], ...],
        *,
        finalist_indices: set[int] | None = None,
        run_parameters: dict[str, object] | None = None,
    ) -> QwenMultiObjectiveReport:
        if finalist_indices is None:
            finalist_indices = {0}
        trials = tuple(
            QwenMultiObjectiveTrialResult(
                trial_number=index,
                candidate_id=f"candidate-{index}",
                params={"depth_layer": 20, "width_targets": ("mlp",), "width_keep_ratio": 1.0},
                benchmark_score=1.0,
                latency_p95_seconds=search,
                state="COMPLETE",
                pareto_candidate=index == 0,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                finalist_candidate=index in finalist_indices,
                materialized=index in finalist_indices,
                metrics={
                    "search.latency_p95_seconds": search,
                    "deployment.latency_p95_seconds": deployment,
                    "deployment.tokens_per_second": 1.0 / deployment if deployment else 0.0,
                    "benchmark.tokens_per_second": 1.0 / deployment if deployment else 0.0,
                    "deployment.latency_p50_seconds": deployment / 2.0,
                    "tinybenchmarks.composite_score": 0.9 - index * 0.01,
                },
            )
            for index, (search, deployment) in enumerate(pairs)
        )
        return QwenMultiObjectiveReport(
            run_id="calibration",
            study_name="calibration",
            directions=("maximize", "minimize"),
            trial_count=len(trials),
            completed_count=len(trials),
            failed_count=0,
            pareto_count=1 if trials else 0,
            unique_candidate_count=len(trials),
            duplicate_candidate_count=0,
            duplicate_pruned_count=0,
            pruned_count=0,
            exhausted_search_space=False,
            requested_duration_seconds=None,
            effective_duration_gate=None,
            stop_reason="trial_count_reached",
            wall_clock_seconds=1.0,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_top_k=1,
            search_gpu_devices=(),
            search_parallelism=1,
            baseline_gpu_devices=(),
            baseline_max_parallelism=1,
            benchmark_gpu_devices=(),
            benchmark_max_parallelism=1,
            pareto_finalist_top_k=1,
            kd_mode=KD_MODE_DISABLED,
            kd_epochs=0,
            pareto_retained_count=1 if trials else 0,
            pareto_skipped_count=0,
            extra_quality_finalist_count=0,
            latency_calibration_enabled=True,
            latency_calibration_count=max(1, len(trials)),
            run_parameters=run_parameters or {},
            trials=trials,
        )

    def _quality_calibration_report(
        self,
        pairs: tuple[tuple[float, float], ...],
        *,
        materialized: bool = True,
        materialization_policy: str = MATERIALIZATION_POLICY_LEAN,
        include_quality_proxy: bool = True,
        per_trial_tinybenchmarks_enabled: bool = False,
        tinybenchmarks_skipped: float = 0.0,
    ) -> QwenMultiObjectiveReport:
        trials = []
        for index, (search_proxy, materialized_quality) in enumerate(pairs):
            metrics = {
                "tinybenchmarks.composite_score": materialized_quality,
                "tinybenchmarks.skipped": tinybenchmarks_skipped,
            }
            if include_quality_proxy:
                metrics["quality.proxy_score"] = search_proxy
            else:
                metrics["quality.loss_regression"] = 1.0 - search_proxy
            if per_trial_tinybenchmarks_enabled:
                metrics.update(
                    {
                        "per_trial.tinybenchmarks.enabled": 1.0,
                        "per_trial.tinybenchmarks.ran": 1.0,
                        "per_trial.tinybenchmarks.skipped": 0.0,
                        "objective.quality_source.search_proxy": 0.0,
                        "objective.quality_source.tinybenchmarks": 1.0,
                    }
                )
            trials.append(
                QwenMultiObjectiveTrialResult(
                    trial_number=index,
                    candidate_id=f"candidate-{index}",
                    params={"depth_layer": 20, "width_targets": ("mlp",), "width_keep_ratio": 1.0},
                    benchmark_score=materialized_quality,
                    latency_p95_seconds=0.1 + index * 0.01,
                    state="COMPLETE",
                    pareto_candidate=index == 0,
                    materialization_policy=materialization_policy,
                    finalist_candidate=index == 0,
                    materialized=materialized,
                    metrics=metrics,
                )
            )
        trials = tuple(trials)
        return QwenMultiObjectiveReport(
            run_id="quality-calibration",
            study_name="quality-calibration",
            directions=("maximize", "minimize"),
            trial_count=len(trials),
            completed_count=len(trials),
            failed_count=0,
            pareto_count=1 if trials else 0,
            unique_candidate_count=len(trials),
            duplicate_candidate_count=0,
            duplicate_pruned_count=0,
            pruned_count=0,
            exhausted_search_space=False,
            requested_duration_seconds=None,
            effective_duration_gate=None,
            stop_reason="trial_count_reached",
            wall_clock_seconds=1.0,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_top_k=1,
            search_gpu_devices=(),
            search_parallelism=1,
            baseline_gpu_devices=(),
            baseline_max_parallelism=1,
            benchmark_gpu_devices=(),
            benchmark_max_parallelism=1,
            pareto_finalist_top_k=1,
            kd_mode=KD_MODE_DISABLED,
            kd_epochs=0,
            pareto_retained_count=1 if trials else 0,
            pareto_skipped_count=0,
            extra_quality_finalist_count=0,
            latency_calibration_enabled=True,
            latency_calibration_count=max(1, len(trials)),
            per_trial_tinybenchmarks_enabled=per_trial_tinybenchmarks_enabled,
            run_parameters={},
            trials=trials,
        )

    def test_latency_calibration_analysis_detects_perfect_proportionality(self):
        report = self._latency_calibration_report(((0.1, 0.2), (0.2, 0.4), (0.3, 0.6)))

        analysis = _latency_calibration_analysis(report)
        summary = analysis["summary"]

        self.assertEqual(summary["sample_count"], 3)
        self.assertEqual(summary["pair_count"], 3)
        self.assertAlmostEqual(summary["pearson_correlation"], 1.0)
        self.assertAlmostEqual(summary["rank_correlation"], 1.0)
        self.assertAlmostEqual(summary["linear_slope"], 2.0)
        self.assertAlmostEqual(summary["linear_intercept"], 0.0)
        self.assertAlmostEqual(summary["r_squared"], 1.0)
        self.assertAlmostEqual(summary["directional_agreement_rate"], 1.0)
        self.assertEqual(summary["interpretation"], "strong_proxy_tracking")
        self.assertEqual(summary["calibration_health_status"], "strong")
        self.assertFalse(summary["weak_calibration"])
        self.assertEqual(summary["calibration_health_reasons"], [])

    def test_latency_calibration_analysis_detects_directional_disagreement(self):
        report = self._latency_calibration_report(((0.1, 0.3), (0.2, 0.2), (0.3, 0.1)))

        summary = _latency_calibration_analysis(report)["summary"]

        self.assertAlmostEqual(summary["rank_correlation"], -1.0)
        self.assertAlmostEqual(summary["directional_agreement_rate"], 0.0)
        self.assertEqual(summary["interpretation"], "weak_directional_agreement")
        self.assertEqual(summary["calibration_health_status"], "weak")
        self.assertTrue(summary["weak_calibration"])
        self.assertIn("directional_agreement_rate_below_threshold", summary["calibration_health_reasons"])
        self.assertIn("relative_gap_aligned_rate_below_threshold", summary["calibration_health_reasons"])

    def test_latency_calibration_pair_relative_gap_examples_align_under_threshold(self):
        def pair(left_id, right_id, left_search, right_search, left_deployment, right_deployment):
            rows = _latency_calibration_pair_rows(
                (
                    {
                        "trial_number": int(left_id),
                        "candidate_id": f"trial-{left_id}",
                        "intervention_family": "depth-only",
                        "search_latency_p95_seconds": left_search,
                        "deployment_latency_p95_seconds": left_deployment,
                    },
                    {
                        "trial_number": int(right_id),
                        "candidate_id": f"trial-{right_id}",
                        "intervention_family": "depth-only",
                        "search_latency_p95_seconds": right_search,
                        "deployment_latency_p95_seconds": right_deployment,
                    },
                ),
                threshold=2.0,
            )
            return rows[0]

        aligned = pair("0310", "0394", 99.0, 101.0, 98.4736, 101.5264)
        direction_mismatch = pair("0394", "0717", 99.0, 101.0, 100.0712, 99.9288)
        near_tie_mismatch = pair("1544", "1615", 99.0, 101.0, 100.3836, 99.6164)

        self.assertAlmostEqual(aligned["relative_delta_gap_percent_points"], 0.5264, places=4)
        self.assertIs(aligned["relative_gap_within_threshold"], True)
        self.assertIs(aligned["same_direction"], True)
        self.assertAlmostEqual(direction_mismatch["relative_delta_gap_percent_points"], 1.0712, places=4)
        self.assertIs(direction_mismatch["relative_gap_within_threshold"], True)
        self.assertIs(direction_mismatch["same_direction"], False)
        self.assertAlmostEqual(near_tie_mismatch["relative_delta_gap_percent_points"], 1.3836, places=4)
        self.assertIs(near_tie_mismatch["relative_gap_within_threshold"], True)
        self.assertIs(near_tie_mismatch["same_direction"], False)

    def test_latency_calibration_signed_relative_gap_rejects_equal_size_reversal(self):
        rows = _latency_calibration_pair_rows(
            (
                {
                    "trial_number": 1,
                    "candidate_id": "left",
                    "intervention_family": "depth-only",
                    "search_latency_p95_seconds": 90.0,
                    "deployment_latency_p95_seconds": 110.0,
                },
                {
                    "trial_number": 2,
                    "candidate_id": "right",
                    "intervention_family": "depth-only",
                    "search_latency_p95_seconds": 110.0,
                    "deployment_latency_p95_seconds": 90.0,
                },
            ),
            threshold=2.0,
        )

        row = rows[0]

        self.assertAlmostEqual(row["search_relative_delta_percent"], -10.0)
        self.assertAlmostEqual(row["deployment_relative_delta_percent"], 10.0)
        self.assertAlmostEqual(row["relative_delta_gap_percent_points"], 20.0)
        self.assertIs(row["relative_gap_within_threshold"], False)
        self.assertIs(row["same_direction"], False)

    def test_latency_calibration_analysis_handles_nonzero_intercept(self):
        report = self._latency_calibration_report(((0.1, 1.2), (0.2, 1.4), (0.3, 1.6)))

        summary = _latency_calibration_analysis(report)["summary"]

        self.assertAlmostEqual(summary["linear_slope"], 2.0)
        self.assertAlmostEqual(summary["linear_intercept"], 1.0)
        self.assertAlmostEqual(summary["r_squared"], 1.0)

    def test_latency_calibration_analysis_treats_non_comparable_ties_as_weak(self):
        report = self._latency_calibration_report(((0.1, 0.2), (0.1, 0.2), (0.1, 0.2)))

        summary = _latency_calibration_analysis(report)["summary"]

        self.assertEqual(summary["sample_count"], 3)
        self.assertEqual(summary["direction_comparable_pair_count"], 0)
        self.assertIsNone(summary["rank_correlation"])
        self.assertIsNone(summary["r_squared"])
        self.assertIsNone(summary["directional_agreement_rate"])
        self.assertEqual(summary["interpretation"], "weak_non_comparable_tracking")
        self.assertEqual(summary["calibration_health_status"], "weak")
        self.assertTrue(summary["weak_calibration"])
        self.assertIn("directional_agreement_rate_below_threshold", summary["calibration_health_reasons"])

    def test_latency_calibration_analysis_handles_insufficient_samples(self):
        report = self._latency_calibration_report(((0.1, 0.2),))

        summary = _latency_calibration_analysis(report)["summary"]

        self.assertEqual(summary["sample_count"], 1)
        self.assertTrue(summary["insufficient_samples"])
        self.assertIsNone(summary["pearson_correlation"])
        self.assertEqual(summary["interpretation"], "insufficient_samples")
        self.assertEqual(summary["calibration_health_status"], "insufficient")
        self.assertFalse(summary["weak_calibration"])
        self.assertTrue(summary["calibration_health_warning"])
        self.assertEqual(summary["calibration_health_reasons"], ["insufficient_calibration_pairs"])

    def test_latency_calibration_health_treats_one_pair_as_insufficient(self):
        report = self._latency_calibration_report(((0.1, 0.2), (0.2, 0.4)))

        summary = _latency_calibration_analysis(report)["summary"]

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["pair_count"], 1)
        self.assertEqual(summary["calibration_health_status"], "insufficient")
        self.assertFalse(summary["weak_calibration"])
        self.assertTrue(summary["calibration_health_warning"])
        self.assertEqual(summary["calibration_health_reasons"], ["insufficient_calibration_pairs"])

    def test_latency_calibration_thresholds_and_deployment_ranking_from_run_parameters(self):
        report = self._latency_calibration_report(
            ((0.1, 0.4), (0.2, 0.2), (0.3, 0.1)),
            finalist_indices={0, 1, 2},
            run_parameters={
                "latency_calibration_min_relative_gap_aligned_rate": 0.5,
                "latency_calibration_min_directional_agreement_rate": 0.6,
                "latency_calibration_min_r_squared": 0.25,
                "deployment_confirmed_finalist_ranking_enabled": True,
            },
        )

        summary = _latency_calibration_analysis(report)["summary"]
        finalists = _finalist_performance_summary(report)

        self.assertEqual(summary["calibration_health_status"], "weak")
        self.assertTrue(summary["deployment_confirmed_finalist_ranking_enabled"])
        self.assertEqual([row["candidate_id"] for row in finalists], ["candidate-2", "candidate-1", "candidate-0"])
        self.assertEqual([row["deployment_confirmed_rank"] for row in finalists], [1, 2, 3])
        self.assertTrue(all(row["selection_confirmation"] == "deployment_reordered" for row in finalists))

    def test_latency_calibration_artifacts_metrics_and_markdown_are_written(self):
        report = self._latency_calibration_report(((0.1, 0.2), (0.2, 0.4), (0.3, 0.6)))

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            _write_reports(output_dir, report, _compute_pareto_front(report.trials))
            final_report = json.loads((output_dir / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))
            analysis = json.loads((output_dir / "qwen-latency-calibration-analysis.json").read_text(encoding="utf-8"))
            pairs_csv = (output_dir / "qwen-latency-calibration-pairs.csv").read_text(encoding="utf-8")
            summary_md = (output_dir / "qwen-finalist-summary.md").read_text(encoding="utf-8")
            metrics = _mlflow_summary_metrics(output_dir, report)
            params = _mlflow_summary_params(report)
            prometheus = _prometheus_metrics(output_dir, report)

        self.assertIn("qwen-latency-calibration-analysis.json", final_report["latency_calibration_artifacts"].values())
        self.assertEqual(analysis["summary"]["sample_count"], 3)
        self.assertEqual(analysis["summary"]["relative_gap_threshold_percent_points"], 2.0)
        self.assertEqual(analysis["summary"]["calibration_health_status"], "strong")
        self.assertFalse(analysis["summary"]["weak_calibration"])
        self.assertEqual(final_report["latency_calibration_analysis_summary"]["calibration_health_status"], "strong")
        self.assertEqual(analysis["summary"]["relative_gap_aligned_pair_count"], 3)
        self.assertAlmostEqual(analysis["summary"]["relative_gap_aligned_rate"], 1.0)
        self.assertEqual(analysis["summary"]["near_tie_pair_count"], 0)
        self.assertEqual(analysis["summary"]["practical_interpretation"], "relative_gap_aligned")
        self.assertIn("search_relative_delta_percent", pairs_csv)
        self.assertIn("deployment_relative_delta_percent", pairs_csv)
        self.assertIn("relative_delta_gap_percent_points", pairs_csv)
        self.assertIn("relative_gap_within_threshold", pairs_csv)
        self.assertIn("direction_comparable", pairs_csv)
        self.assertIn("True", pairs_csv)
        pair_rows = list(csv.DictReader(io.StringIO(pairs_csv)))
        self.assertTrue(pair_rows)
        for row in pair_rows:
            self.assertIn(row["same_direction"], {"True", "False"})
            self.assertIn(row["direction_comparable"], {"True", "False"})
            self.assertIn(row["relative_gap_within_threshold"], {"True", "False"})
        self.assertIn("Latency Calibration Proportionality", summary_md)
        self.assertIn("| health status | strong |", summary_md)
        self.assertIn("| weak calibration | False |", summary_md)
        self.assertIn("| minimum R-squared | 0.25 |", summary_md)
        self.assertIn("relative gap threshold percentage points", summary_md)
        self.assertIn("practical interpretation", summary_md)
        self.assertIn("directional interpretation", summary_md)
        self.assertAlmostEqual(metrics["latency.calibration.linear_slope"], 2.0)
        self.assertAlmostEqual(metrics["latency.calibration.relative_gap_threshold_percent_points"], 2.0)
        self.assertAlmostEqual(metrics["latency.calibration.relative_gap_aligned_rate"], 1.0)
        self.assertAlmostEqual(metrics["latency.calibration.relative_gap_p95_percent_points"], 0.0)
        self.assertEqual(metrics["latency.calibration.weak_calibration"], 0.0)
        self.assertEqual(metrics["latency.calibration.calibration_health_warning"], 0.0)
        self.assertEqual(params["latency_calibration_health_status"], "strong")
        self.assertIn("slm_qwen_optimizer_latency_calibration_weak 0.0", prometheus)
        self.assertIn('slm_qwen_optimizer_latency_calibration_health_status{status="strong"} 1.0', prometheus)
        self.assertIn("slm_qwen_optimizer_latency_calibration_min_r_squared 0.25", prometheus)

    def test_quality_calibration_analysis_detects_aligned_ordering(self):
        report = self._quality_calibration_report(((0.95, 0.70), (0.90, 0.65), (0.80, 0.55)))

        summary = _quality_calibration_analysis(report)["summary"]

        self.assertEqual(summary["sample_count"], 3)
        self.assertEqual(summary["pair_count"], 3)
        self.assertEqual(summary["direction_comparable_pair_count"], 3)
        self.assertEqual(summary["same_direction_pair_count"], 3)
        self.assertAlmostEqual(summary["rank_correlation"], 1.0)
        self.assertAlmostEqual(summary["directional_agreement_rate"], 1.0)
        self.assertEqual(summary["interpretation"], "strong_ordering_alignment")
        self.assertEqual(summary["calibration_health_status"], "strong")
        self.assertFalse(summary["weak_calibration"])

    def test_quality_calibration_analysis_detects_inverted_ordering(self):
        report = self._quality_calibration_report(((0.95, 0.55), (0.90, 0.65), (0.80, 0.70)))

        summary = _quality_calibration_analysis(report)["summary"]

        self.assertAlmostEqual(summary["rank_correlation"], -1.0)
        self.assertAlmostEqual(summary["directional_agreement_rate"], 0.0)
        self.assertEqual(summary["interpretation"], "weak_directional_agreement")
        self.assertEqual(summary["calibration_health_status"], "weak")
        self.assertTrue(summary["weak_calibration"])
        self.assertIn("directional_agreement_rate_below_threshold", summary["calibration_health_reasons"])
        self.assertIn("rank_correlation_below_threshold", summary["calibration_health_reasons"])

    def test_quality_calibration_analysis_handles_insufficient_samples(self):
        report = self._quality_calibration_report(((0.95, 0.70),))

        summary = _quality_calibration_analysis(report)["summary"]

        self.assertEqual(summary["sample_count"], 1)
        self.assertEqual(summary["pair_count"], 0)
        self.assertTrue(summary["insufficient_samples"])
        self.assertIsNone(summary["rank_correlation"])
        self.assertIsNone(summary["directional_agreement_rate"])
        self.assertEqual(summary["interpretation"], "insufficient_samples")
        self.assertEqual(summary["calibration_health_status"], "insufficient")
        self.assertFalse(summary["weak_calibration"])
        self.assertTrue(summary["calibration_health_warning"])
        self.assertEqual(summary["calibration_health_reasons"], ["insufficient_quality_calibration_samples"])

    def test_quality_calibration_includes_per_trial_tinybenchmarks_samples_without_persisted_proxy(self):
        report = self._quality_calibration_report(
            ((0.95, 0.70), (0.90, 0.65), (0.80, 0.55)),
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            include_quality_proxy=False,
            per_trial_tinybenchmarks_enabled=True,
        )

        analysis = _quality_calibration_analysis(report)
        summary = analysis["summary"]

        self.assertEqual(summary["sample_count"], 3)
        self.assertEqual(summary["pair_count"], 3)
        self.assertEqual(summary["calibration_health_status"], "strong")
        self.assertAlmostEqual(summary["rank_correlation"], 1.0)
        self.assertAlmostEqual(summary["directional_agreement_rate"], 1.0)
        self.assertEqual([row["search_quality_proxy_score"] for row in analysis["samples"]], [0.95, 0.9, 0.8])
        self.assertTrue(all(row["materialized"] == 1 for row in analysis["samples"]))

    def test_quality_calibration_includes_lean_calibrated_samples_with_stale_skipped_flag(self):
        report = self._quality_calibration_report(
            ((0.95, 0.70), (0.90, 0.65), (0.80, 0.55)),
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            tinybenchmarks_skipped=1.0,
        )

        analysis = _quality_calibration_analysis(report)
        summary = analysis["summary"]

        self.assertEqual(summary["sample_count"], 3)
        self.assertEqual(summary["pair_count"], 3)
        self.assertEqual(summary["calibration_health_status"], "strong")
        self.assertAlmostEqual(summary["rank_correlation"], 1.0)
        self.assertAlmostEqual(summary["directional_agreement_rate"], 1.0)
        self.assertEqual(
            [row["materialized_tinybenchmarks_quality_score"] for row in analysis["samples"]],
            [0.70, 0.65, 0.55],
        )

    def test_quality_calibration_outputs_exclude_mismatched_unit_absolute_error_and_r_squared(self):
        report = self._quality_calibration_report(((0.95, 0.70), (0.90, 0.65), (0.80, 0.55)))

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            _write_reports(output_dir, report, _compute_pareto_front(report.trials))
            final_report = json.loads((output_dir / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))
            analysis = json.loads((output_dir / "qwen-quality-calibration-analysis.json").read_text(encoding="utf-8"))
            summary_csv = (output_dir / "qwen-quality-calibration-summary.csv").read_text(encoding="utf-8")
            pairs_csv = (output_dir / "qwen-quality-calibration-pairs.csv").read_text(encoding="utf-8")
            summary_md = (output_dir / "qwen-finalist-summary.md").read_text(encoding="utf-8")
            metrics = _mlflow_summary_metrics(output_dir, report)
            params = _mlflow_summary_params(report)
            prometheus = _prometheus_metrics(output_dir, report)

        self.assertIn("qwen-quality-calibration-analysis.json", final_report["quality_calibration_artifacts"].values())
        self.assertIn("qwen-quality-calibration-summary.csv", final_report["quality_calibration_artifacts"].values())
        self.assertEqual(final_report["quality_calibration_analysis_summary"]["calibration_health_status"], "strong")
        self.assertEqual(analysis["summary"]["metric_policy"], "ordering_only_mismatched_units")
        self.assertEqual(analysis["summary"]["calibration_health_status"], "strong")
        self.assertIn("calibration_health_status", summary_csv)
        self.assertIn("strong", summary_csv)
        self.assertIn("search_quality_proxy_delta", pairs_csv)
        self.assertIn("materialized_tinybenchmarks_quality_delta", pairs_csv)
        self.assertIn("direction_comparable", pairs_csv)
        quality_section = summary_md.split("## Quality Calibration Ordering", 1)[1].split(
            "## Adaptive Reject Learning", 1
        )[0]
        self.assertIn("| health status | strong |", quality_section)
        self.assertIn("ordering_only_mismatched_units", quality_section)
        self.assertAlmostEqual(metrics["quality.calibration.rank_correlation"], 1.0)
        self.assertAlmostEqual(metrics["quality.calibration.directional_agreement_rate"], 1.0)
        self.assertEqual(params["quality_calibration_health_status"], "strong")
        self.assertIn("slm_qwen_optimizer_quality_calibration_weak 0.0", prometheus)
        self.assertIn('slm_qwen_optimizer_quality_calibration_health_status{status="strong"} 1.0', prometheus)
        forbidden_fragments = ("r_squared", "absolute_error", "mean_absolute")
        quality_metric_names = [key for key in metrics if key.startswith("quality.calibration.")]
        for fragment in forbidden_fragments:
            self.assertNotIn(fragment, json.dumps(analysis["summary"], sort_keys=True).lower())
            self.assertNotIn(fragment, pairs_csv.lower())
            self.assertNotIn(fragment.replace("_", " "), quality_section.lower())
            self.assertFalse(any(fragment in key for key in quality_metric_names))

    def test_objective_priority_default_preserves_raw_objective_values(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="candidate-1",
            params={"depth_layers": (20,)},
            benchmark_score=0.72,
            latency_p95_seconds=0.42,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )

        scored = _with_objective_scores(
            QwenMultiObjectiveConfig(),
            trial,
            {"baseline.tinybenchmarks.composite_score": 0.80},
        )

        self.assertEqual(scored.objective_priority_mode, OBJECTIVE_PRIORITY_MODE_PARETO)
        self.assertAlmostEqual(scored.objective_quality_score, 0.72)
        self.assertAlmostEqual(scored.objective_latency_score, 0.42)
        self.assertAlmostEqual(scored.objective_quality_retention, 0.72)
        self.assertFalse(scored.objective_quality_saturated)
        self.assertAlmostEqual(scored.metrics["objective.raw_benchmark_score"], 0.72)
        self.assertAlmostEqual(scored.metrics["objective.raw_latency_p95_seconds"], 0.42)

    def test_objective_priority_quality_saturation_applies_target_and_weights(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=2,
            candidate_id="candidate-2",
            params={"depth_layers": (20,)},
            benchmark_score=0.76,
            latency_p95_seconds=0.50,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )
        config = QwenMultiObjectiveConfig(
            objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
            objective_quality_target_retention=0.85,
            objective_quality_weight=1.5,
            objective_latency_weight=2.0,
        )

        scored = _with_objective_scores(
            config,
            trial,
            {"baseline.tinybenchmarks.composite_score": 0.80},
        )

        self.assertEqual(scored.objective_priority_mode, OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY)
        self.assertAlmostEqual(scored.objective_quality_retention, 0.76)
        self.assertFalse(scored.objective_quality_saturated)
        self.assertAlmostEqual(scored.objective_quality_score, 0.76 * 1.5)
        self.assertAlmostEqual(scored.objective_latency_score, 1.0)
        self.assertAlmostEqual(scored.metrics["objective.quality_target_retention"], 0.85)
        self.assertEqual(scored.metrics["objective.quality_saturated"], 0.0)

    def test_objective_priority_lean_quality_saturation_uses_proxy_scale(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=3,
            candidate_id="candidate-3",
            params={"depth_layers": (20,)},
            benchmark_score=0.95,
            latency_p95_seconds=0.50,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )

        scored = _with_objective_scores(
            QwenMultiObjectiveConfig(
                objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
                objective_quality_target_retention=0.85,
            ),
            trial,
            {"baseline.tinybenchmarks.composite_score": 0.80},
        )

        self.assertAlmostEqual(scored.objective_quality_retention, 0.95)
        self.assertTrue(scored.objective_quality_saturated)
        self.assertAlmostEqual(scored.objective_quality_score, 0.85)

    def test_objective_priority_per_trial_skipped_tinybenchmarks_uses_proxy_scale(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=3,
            candidate_id="candidate-3",
            params={"depth_layers": (20,)},
            benchmark_score=0.95,
            latency_p95_seconds=0.50,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            metrics={
                "tinybenchmarks.skipped": 1.0,
                "tinybenchmarks.skipped_per_trial_disabled": 1.0,
                "objective.quality_source.search_proxy": 1.0,
                "objective.quality_source.tinybenchmarks": 0.0,
            },
        )

        scored = _with_objective_scores(
            QwenMultiObjectiveConfig(
                objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
                objective_quality_target_retention=0.85,
            ),
            trial,
            {"baseline.tinybenchmarks.composite_score": 0.80},
        )

        self.assertAlmostEqual(scored.objective_quality_retention, 0.95)
        self.assertTrue(scored.objective_quality_saturated)
        self.assertAlmostEqual(scored.objective_quality_score, 0.85)

    def test_objective_priority_materialized_lean_quality_uses_benchmark_baseline_scale(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=3,
            candidate_id="candidate-3",
            params={"depth_layers": (20,)},
            benchmark_score=0.80,
            latency_p95_seconds=0.50,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            metrics={"tinybenchmarks.composite_score": 0.80},
        )

        scored = _with_objective_scores(
            QwenMultiObjectiveConfig(
                objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
                objective_quality_target_retention=0.85,
            ),
            trial,
            {"baseline.tinybenchmarks.composite_score": 0.80},
        )

        self.assertAlmostEqual(scored.objective_quality_retention, 1.0)
        self.assertTrue(scored.objective_quality_saturated)
        self.assertAlmostEqual(scored.objective_quality_score, 0.80 * 0.85)

    def test_objective_priority_pruned_trials_keep_selected_mode(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=4,
            candidate_id="candidate-4",
            params={"depth_layers": (20,)},
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="PRUNED",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            metrics={"search_space.duplicate_pruned": 1.0},
        )

        scored = _with_objective_scores(
            QwenMultiObjectiveConfig(objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY),
            trial,
            {"baseline.tinybenchmarks.composite_score": 0.80},
        )

        self.assertEqual(scored.objective_priority_mode, OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY)
        self.assertEqual(scored.metrics["objective.quality_saturated"], 0.0)
        self.assertIn("objective.quality_score", scored.metrics)

    def test_optuna_stored_study_records_objective_config_signature(self):
        class FakeStudy:
            def __init__(self):
                self.user_attrs = {}
                self.trials = []

            def set_user_attr(self, key, value):
                self.user_attrs[key] = value

        config = QwenMultiObjectiveConfig(optuna_storage_url="sqlite:///study.db")
        study = FakeStudy()

        _validate_or_set_optuna_objective_config(study, config)

        self.assertEqual(study.user_attrs[OPTUNA_OBJECTIVE_CONFIG_HASH_ATTR], _objective_config_hash(config))

    def test_optuna_pareto_objective_config_signature_ignores_unused_priority_knobs(self):
        base = QwenMultiObjectiveConfig(
            optuna_storage_url="sqlite:///study.db",
            objective_priority_mode=OBJECTIVE_PRIORITY_MODE_PARETO,
        )
        changed_ignored_knobs = QwenMultiObjectiveConfig(
            optuna_storage_url="sqlite:///study.db",
            objective_priority_mode=OBJECTIVE_PRIORITY_MODE_PARETO,
            objective_quality_target_retention=0.75,
            objective_quality_weight=3.0,
            objective_latency_weight=4.0,
        )

        self.assertEqual(_objective_config_hash(base), _objective_config_hash(changed_ignored_knobs))
        self.assertEqual(
            _objective_config_hash(base, {"baseline.tinybenchmarks.composite_score": 0.8}),
            _objective_config_hash(changed_ignored_knobs, {"baseline.tinybenchmarks.composite_score": 0.9}),
        )

    def test_optuna_lean_objective_config_signature_ignores_per_trial_stage_toggles(self):
        base = QwenMultiObjectiveConfig(
            optuna_storage_url="sqlite:///study.db",
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )

        self.assertEqual(
            _objective_config_hash(base),
            _objective_config_hash(replace(base, per_trial_kd_enabled=True)),
        )
        self.assertEqual(
            _objective_config_hash(base),
            _objective_config_hash(replace(base, per_trial_tinybenchmarks_enabled=True)),
        )

    def test_optuna_per_trial_objective_config_signature_includes_stage_toggles(self):
        base = QwenMultiObjectiveConfig(
            optuna_storage_url="sqlite:///study.db",
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
        )

        self.assertNotEqual(
            _objective_config_hash(base),
            _objective_config_hash(replace(base, per_trial_kd_enabled=True)),
        )
        self.assertNotEqual(
            _objective_config_hash(base),
            _objective_config_hash(replace(base, per_trial_tinybenchmarks_enabled=True)),
        )
        self.assertNotEqual(
            _objective_config_hash(base),
            _objective_config_hash(
                replace(base, per_trial_deployment_benchmark_mode=PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE)
            ),
        )
        self.assertNotEqual(
            _objective_config_hash(base),
            _objective_config_hash(replace(base, deferred_benchmark_objective_latency_source="placeholder")),
        )

    def test_optuna_quality_saturated_signature_includes_baseline_quality_scale(self):
        config = QwenMultiObjectiveConfig(
            optuna_storage_url="sqlite:///study.db",
            objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
            objective_quality_target_retention=0.85,
        )

        self.assertNotEqual(
            _objective_config_hash(config, {"baseline.tinybenchmarks.composite_score": 0.8}),
            _objective_config_hash(config, {"baseline.tinybenchmarks.composite_score": 0.9}),
        )

    def test_optuna_stored_study_rejects_mismatched_objective_config(self):
        class FakeStudy:
            def __init__(self):
                self.user_attrs = {
                    OPTUNA_OBJECTIVE_CONFIG_HASH_ATTR: _objective_config_hash(QwenMultiObjectiveConfig())
                }
                self.trials = [object()]

            def set_user_attr(self, key, value):
                self.user_attrs[key] = value

        with self.assertRaisesRegex(RuntimeError, "optuna_objective_config_mismatch"):
            _validate_or_set_optuna_objective_config(
                FakeStudy(),
                QwenMultiObjectiveConfig(
                    optuna_storage_url="sqlite:///study.db",
                    objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
                ),
            )

    def test_optuna_stored_study_rejects_mismatched_baseline_quality_scale(self):
        class FakeStudy:
            def __init__(self):
                config = QwenMultiObjectiveConfig(
                    optuna_storage_url="sqlite:///study.db",
                    objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
                    objective_quality_target_retention=0.85,
                )
                self.user_attrs = {
                    OPTUNA_OBJECTIVE_CONFIG_HASH_ATTR: _objective_config_hash(
                        config,
                        {"baseline.tinybenchmarks.composite_score": 0.8},
                    )
                }
                self.trials = [object()]

            def set_user_attr(self, key, value):
                self.user_attrs[key] = value

        with self.assertRaisesRegex(RuntimeError, "optuna_objective_config_mismatch"):
            _validate_or_set_optuna_objective_config(
                FakeStudy(),
                QwenMultiObjectiveConfig(
                    optuna_storage_url="sqlite:///study.db",
                    objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
                    objective_quality_target_retention=0.85,
                ),
                {"baseline.tinybenchmarks.composite_score": 0.9},
            )

    def test_optuna_empty_stored_study_allows_objective_config_resignature(self):
        class FakeStudy:
            def __init__(self):
                self.user_attrs = {
                    OPTUNA_OBJECTIVE_CONFIG_HASH_ATTR: _objective_config_hash(QwenMultiObjectiveConfig())
                }
                self.trials = []

            def set_user_attr(self, key, value):
                self.user_attrs[key] = value

        config = QwenMultiObjectiveConfig(
            optuna_storage_url="sqlite:///study.db",
            objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
        )
        study = FakeStudy()

        _validate_or_set_optuna_objective_config(study, config)

        self.assertEqual(study.user_attrs[OPTUNA_OBJECTIVE_CONFIG_HASH_ATTR], _objective_config_hash(config))

    def test_optuna_legacy_pareto_study_with_trials_gets_objective_config_signature(self):
        class FakeStudy:
            def __init__(self):
                self.user_attrs = {}
                self.trials = [object()]

            def set_user_attr(self, key, value):
                self.user_attrs[key] = value

        config = QwenMultiObjectiveConfig(
            optuna_storage_url="sqlite:///study.db",
            objective_priority_mode=OBJECTIVE_PRIORITY_MODE_PARETO,
        )
        study = FakeStudy()

        _validate_or_set_optuna_objective_config(study, config)

        self.assertEqual(study.user_attrs[OPTUNA_OBJECTIVE_CONFIG_HASH_ATTR], _objective_config_hash(config))

    def test_optuna_stored_study_rejects_unsigned_existing_trials(self):
        class FakeStudy:
            user_attrs = {}
            trials = [object()]

            def set_user_attr(self, key, value):
                self.user_attrs[key] = value

        with self.assertRaisesRegex(RuntimeError, "optuna_objective_config_missing"):
            _validate_or_set_optuna_objective_config(
                FakeStudy(),
                QwenMultiObjectiveConfig(
                    optuna_storage_url="sqlite:///study.db",
                    objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
                ),
            )

    def test_objective_priority_artifacts_metrics_and_markdown_are_written(self):
        trial = _with_objective_scores(
            QwenMultiObjectiveConfig(
                objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
                objective_quality_target_retention=0.85,
                objective_quality_weight=1.25,
                objective_latency_weight=2.0,
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=3,
                candidate_id="candidate-3",
                params={"depth_layers": (20,)},
                benchmark_score=0.95,
                latency_p95_seconds=0.50,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
            ),
            {"baseline.tinybenchmarks.composite_score": 0.80},
        )
        report = qwen_report_with_trials(
            [trial],
            objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
            objective_quality_target_retention=0.85,
            objective_quality_weight=1.25,
            objective_latency_weight=2.0,
            baseline_metrics={"baseline.tinybenchmarks.composite_score": 0.80},
            run_parameters={
                "objective_priority_mode": OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
                "objective_quality_target_retention": 0.85,
                "objective_quality_weight": 1.25,
                "objective_latency_weight": 2.0,
            },
        )

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            _write_reports(output_dir, report, _compute_pareto_front([trial]))
            final_report = json.loads((output_dir / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))
            pareto_front = json.loads((output_dir / "qwen-pareto-front.json").read_text(encoding="utf-8"))
            trials_csv = (output_dir / "qwen-multi-objective-trials.csv").read_text(encoding="utf-8")
            tradeoff = json.loads((output_dir / "qwen-ranked-tradeoff-table.json").read_text(encoding="utf-8"))
            summary_md = (output_dir / "qwen-finalist-summary.md").read_text(encoding="utf-8")
            metrics = _mlflow_summary_metrics(output_dir, report)
            params = _mlflow_summary_params(report)
            prometheus = _prometheus_metrics(output_dir, report)

        self.assertEqual(final_report["objective_priority_mode"], OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY)
        self.assertEqual(final_report["objective_quality_target_retention"], 0.85)
        self.assertAlmostEqual(pareto_front[0]["benchmark_score"], 0.95)
        self.assertAlmostEqual(pareto_front[0]["latency_p95"], 0.50)
        self.assertAlmostEqual(pareto_front[0]["objective_quality_score"], 0.85 * 1.25)
        self.assertAlmostEqual(pareto_front[0]["objective_latency_score"], 1.0)
        self.assertIn("objective_quality_score", trials_csv)
        self.assertIn("objective_latency_score", trials_csv)
        self.assertEqual(tradeoff[0]["objective_priority_mode"], OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY)
        self.assertAlmostEqual(tradeoff[0]["objective_latency_score"], 1.0)
        self.assertIn("| objective priority mode | quality_saturated_latency |", summary_md)
        self.assertEqual(params["objective_priority_mode"], OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY)
        self.assertEqual(params["objective_quality_weight"], "1.25")
        self.assertAlmostEqual(metrics["summary.objective_latency_weight"], 2.0)
        self.assertAlmostEqual(metrics["summary.objective_quality_saturated_trial_count"], 1.0)
        self.assertIn('slm_qwen_optimizer_objective_priority_mode{mode="quality_saturated_latency"} 1.0', prometheus)
        self.assertIn("slm_qwen_optimizer_objective_latency_weight 2.0", prometheus)


    def test_replay_source_priority_falls_back_to_job_dir_report(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=7,
            candidate_id="candidate-7",
            params={"depth_layers": (20,), "width_keep_ratio": 1.0, "width_targets": ("mlp",)},
            benchmark_score=0.70,
            latency_p95_seconds=0.40,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )
        report = qwen_report_with_trials([trial])

        with tempfile.TemporaryDirectory() as directory:
            source_dir = Path(directory) / "source"
            _write_reports(source_dir, report, ())
            resolved = _resolve_replay_source_report(
                QwenMultiObjectiveConfig(output_dir=Path(directory) / "replay"),
                QwenReplayConfig(
                    enabled=True,
                    source_priority=REPLAY_SOURCE_PRIORITY_MLFLOW_THEN_JOB_DIR,
                    source_job_dir=source_dir,
                ),
            )

        self.assertEqual(resolved.source_type, "job_dir")
        self.assertEqual(resolved.report_path.name, "qwen-multi-objective-report.json")

    def test_replay_source_output_dir_honors_resolved_mlflow_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job_dir = root / "stale-job"
            job_dir.mkdir()
            mlflow_report = root / "replay" / "replay-source" / "mlflow" / "qwen-multi-objective-report.json"
            mlflow_report.parent.mkdir(parents=True)
            mlflow_report.write_text("{}", encoding="utf-8")

            source_output_dir = _replay_source_output_dir(
                QwenReplayConfig(
                    enabled=True,
                    source_priority=REPLAY_SOURCE_PRIORITY_MLFLOW_THEN_JOB_DIR,
                    source_job_dir=job_dir,
                    source_mlflow_run_id="source-run",
                ),
                _ReplaySourceReport(report_path=mlflow_report, source_type="mlflow"),
            )

        self.assertIsNone(source_output_dir)

    def test_replay_explicit_selection_validates_completed_trials(self):
        complete = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="candidate-1",
            params={"depth_layers": (20,), "width_keep_ratio": 1.0, "width_targets": ("mlp",)},
            benchmark_score=0.70,
            latency_p95_seconds=0.40,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )
        failed = replace(complete, trial_number=2, candidate_id="candidate-2", state="FAIL")

        selected = _select_replay_trial_numbers(
            [complete, failed],
            QwenReplayConfig(
                enabled=True,
                selection_mode=REPLAY_SELECTION_MODE_EXPLICIT,
                trial_numbers=(1,),
                source_priority=REPLAY_SOURCE_PRIORITY_JOB_DIR_ONLY,
                source_job_dir=Path("/tmp/source"),
            ),
            finalist_top_k=1,
            pareto_finalist_top_k=None,
            finalist_selection_mode=FINALIST_SELECTION_QUALITY_FIRST,
        )
        self.assertEqual(selected, {1})

        with self.assertRaisesRegex(ValueError, "non-complete"):
            _select_replay_trial_numbers(
                [complete, failed],
                QwenReplayConfig(
                    enabled=True,
                    selection_mode=REPLAY_SELECTION_MODE_EXPLICIT,
                    trial_numbers=(2,),
                    source_priority=REPLAY_SOURCE_PRIORITY_JOB_DIR_ONLY,
                    source_job_dir=Path("/tmp/source"),
                ),
                finalist_top_k=1,
                pareto_finalist_top_k=None,
                finalist_selection_mode=FINALIST_SELECTION_QUALITY_FIRST,
            )

    def test_replay_heuristic_selection_matches_existing_finalist_path(self):
        trials = [
            QwenMultiObjectiveTrialResult(
                trial_number=index,
                candidate_id=f"candidate-{index}",
                params={"depth_layers": (20 + index,), "width_keep_ratio": 1.0, "width_targets": ("mlp",)},
                benchmark_score=score,
                latency_p95_seconds=latency,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
            )
            for index, (score, latency) in enumerate(((0.72, 0.50), (0.70, 0.30), (0.68, 0.25)))
        ]
        pareto_numbers = {point.trial_number for point in _compute_pareto_front(trials)}
        expected = _select_finalist_trial_numbers(
            trials,
            pareto_numbers,
            finalist_top_k=1,
            pareto_finalist_top_k=1,
            finalist_selection_mode=FINALIST_SELECTION_QUALITY_FIRST,
        )

        selected = _select_replay_trial_numbers(
            trials,
            QwenReplayConfig(
                enabled=True,
                selection_mode=REPLAY_SELECTION_MODE_HEURISTIC,
                source_priority=REPLAY_SOURCE_PRIORITY_JOB_DIR_ONLY,
                source_job_dir=Path("/tmp/source"),
            ),
            finalist_top_k=1,
            pareto_finalist_top_k=1,
            finalist_selection_mode=FINALIST_SELECTION_QUALITY_FIRST,
        )

        self.assertEqual(selected, expected)

    def test_replay_hydrates_persisted_objective_scores_for_selection(self):
        payload = QwenMultiObjectiveTrialResult(
            trial_number=7,
            candidate_id="candidate-7",
            params={"depth_layers": (20,), "width_keep_ratio": 1.0, "width_targets": ("mlp",)},
            benchmark_score=0.95,
            latency_p95_seconds=0.90,
            objective_quality_score=0.68,
            objective_latency_score=0.30,
            objective_quality_retention=1.1875,
            objective_quality_saturated=True,
            objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        ).to_dict()

        hydrated = _trial_result_from_report_payload(payload)

        self.assertAlmostEqual(hydrated.objective_quality_score, 0.68)
        self.assertAlmostEqual(hydrated.objective_latency_score, 0.30)
        self.assertAlmostEqual(hydrated.objective_quality_retention, 1.1875)
        self.assertTrue(hydrated.objective_quality_saturated)
        self.assertEqual(hydrated.objective_priority_mode, OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY)

    def test_replay_run_writes_metadata_without_rerunning_search(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=5,
            candidate_id="candidate-5",
            params={"depth_layers": (20,), "width_keep_ratio": 1.0, "width_targets": ("mlp",)},
            benchmark_score=0.75,
            latency_p95_seconds=0.35,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            metrics={"tinybenchmarks.composite_score": 0.75, "search.latency_p95_seconds": 0.35},
        )
        source_report = qwen_report_with_trials(
            [trial],
            objective_priority_mode=OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
            objective_quality_target_retention=0.85,
            objective_quality_weight=1.25,
            objective_latency_weight=2.0,
            baseline_metrics={"baseline.tinybenchmarks.composite_score": 0.80, "baseline.latency_p95_seconds": 0.50},
            run_parameters={
                "finalist_top_k": 3,
                "benchmark_max_new_tokens": 16,
                "objective_priority_mode": OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
                "objective_quality_target_retention": 0.85,
                "objective_quality_weight": 1.25,
                "objective_latency_weight": 2.0,
            },
        )

        materialization_source_output_dirs = []
        materialization_objective_configs = []
        materialization_benchmark_prompts = []

        def fake_materialize(config, ranked, tinybenchmarks_runner, baseline_metrics, source_output_dir=None):
            materialization_source_output_dirs.append(source_output_dir)
            materialization_benchmark_prompts.append(config.benchmark_prompts)
            materialization_objective_configs.append(
                (
                    config.objective_priority_mode,
                    config.objective_quality_target_retention,
                    config.objective_quality_weight,
                    config.objective_latency_weight,
                )
            )
            return tuple(
                replace(item, materialized=item.finalist_candidate, artifact_uri="s3://replay/candidate-5")
                if item.finalist_candidate
                else item
                for item in ranked
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_dir = root / "source"
            output_dir = root / "replay"
            _write_reports(source_dir, source_report, ())
            with mock.patch(
                "slm_optimizer.optimization.qwen_multi_objective._materialize_lean_finalists",
                side_effect=fake_materialize,
            ):
                replay_report = run_qwen_multi_objective_replay(
                    QwenMultiObjectiveConfig(
                        run_id="qwen-replay-source",
                        output_dir=output_dir,
                        finalist_top_k=1,
                        pareto_finalist_top_k=0,
                    ),
                    QwenReplayConfig(
                        enabled=True,
                        source_priority=REPLAY_SOURCE_PRIORITY_JOB_DIR_ONLY,
                        source_job_dir=source_dir,
                        selection_mode=REPLAY_SELECTION_MODE_EXPLICIT,
                        trial_numbers=(5,),
                    ),
                )
            payload = json.loads((output_dir / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))
            summary_md = (output_dir / "qwen-finalist-summary.md").read_text(encoding="utf-8")
            params = _mlflow_summary_params(replay_report)

        self.assertEqual(replay_report.stop_reason, "replay_materialization_complete")
        self.assertEqual(payload["objective_priority_mode"], OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY)
        self.assertEqual(payload["objective_quality_target_retention"], 0.85)
        self.assertEqual(payload["objective_quality_weight"], 1.25)
        self.assertEqual(payload["objective_latency_weight"], 2.0)
        self.assertEqual(payload["replay_metadata"]["run_type"], "replay")
        self.assertEqual(payload["replay_metadata"]["selection_mode"], REPLAY_SELECTION_MODE_EXPLICIT)
        self.assertEqual(payload["replay_metadata"]["selected_trial_numbers"], [5])
        self.assertIn("## Replay", summary_md)
        self.assertEqual(params["replay.run_type"], "replay")
        self.assertEqual(params["replay.selection_mode"], REPLAY_SELECTION_MODE_EXPLICIT)
        self.assertEqual(params["objective_priority_mode"], OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY)
        self.assertEqual(params["objective_quality_target_retention"], "0.85")
        self.assertEqual(params["objective_quality_weight"], "1.25")
        self.assertEqual(params["objective_latency_weight"], "2.0")
        self.assertEqual(materialization_source_output_dirs, [source_dir])
        self.assertEqual(materialization_benchmark_prompts, [("multi objective heldout prompt",)])
        self.assertEqual(
            materialization_objective_configs,
            [(OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY, 0.85, 1.25, 2.0)],
        )

    def test_replay_run_materializes_with_source_model_id(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=6,
            candidate_id="candidate-6",
            params={"depth_layers": (20,), "width_keep_ratio": 1.0, "width_targets": ("mlp",)},
            benchmark_score=0.75,
            latency_p95_seconds=0.35,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            metrics={"tinybenchmarks.composite_score": 0.75, "search.latency_p95_seconds": 0.35},
        )
        source_report = qwen_report_with_trials(
            [trial],
            model_id="source-qwen-model",
            baseline_metrics={"baseline.tinybenchmarks.composite_score": 0.80, "baseline.latency_p95_seconds": 0.50},
            run_parameters={"model_id": "source-qwen-model", "finalist_top_k": 1},
        )
        materialization_model_ids = []

        def fake_materialize(config, ranked, tinybenchmarks_runner, baseline_metrics, source_output_dir=None):
            materialization_model_ids.append(config.model_id)
            return tuple(
                replace(item, materialized=item.finalist_candidate, artifact_uri="s3://replay/candidate-6")
                if item.finalist_candidate
                else item
                for item in ranked
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_dir = root / "source"
            output_dir = root / "replay"
            _write_reports(source_dir, source_report, ())
            with mock.patch(
                "slm_optimizer.optimization.qwen_multi_objective._materialize_lean_finalists",
                side_effect=fake_materialize,
            ):
                replay_report = run_qwen_multi_objective_replay(
                    QwenMultiObjectiveConfig(
                        run_id="qwen-replay-source",
                        output_dir=output_dir,
                        model_id="current-qwen-model",
                        finalist_top_k=1,
                        pareto_finalist_top_k=0,
                    ),
                    QwenReplayConfig(
                        enabled=True,
                        source_priority=REPLAY_SOURCE_PRIORITY_JOB_DIR_ONLY,
                        source_job_dir=source_dir,
                        selection_mode=REPLAY_SELECTION_MODE_EXPLICIT,
                        trial_numbers=(6,),
                    ),
                )
            payload = json.loads((output_dir / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))

        self.assertEqual(materialization_model_ids, ["source-qwen-model"])
        self.assertEqual(replay_report.model_id, "source-qwen-model")
        self.assertEqual(payload["replay_metadata"]["source_model_id"], "source-qwen-model")
        self.assertEqual(payload["replay_metadata"]["requested_model_id"], "current-qwen-model")
        self.assertEqual(payload["replay_metadata"]["effective_model_id"], "source-qwen-model")

    def test_replay_source_output_dir_ignores_job_dir_for_mlflow_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job_dir = root / "job"
            mlflow_dir = root / "mlflow"
            job_dir.mkdir()
            mlflow_dir.mkdir()
            source_dir = _replay_source_output_dir(
                QwenReplayConfig(
                    enabled=True,
                    source_priority=REPLAY_SOURCE_PRIORITY_MLFLOW_THEN_JOB_DIR,
                    source_job_dir=job_dir,
                    source_mlflow_run_id="mlflow-run",
                ),
                _ReplaySourceReport(source_type="mlflow", report_path=mlflow_dir / "qwen-multi-objective-report.json"),
            )

        self.assertIsNone(source_dir)

    def test_prepare_replay_quality_dir_copies_source_without_mutating_it(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=7,
            candidate_id="candidate-7",
            params={},
            benchmark_score=0.75,
            latency_p95_seconds=0.35,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_quality = root / "source" / "trial-0007" / "quality"
            source_quality.mkdir(parents=True)
            (source_quality / "qwen-quality-search-report.json").write_text('{"source": true}', encoding="utf-8")
            (source_quality / "qwen-width-pruning-group-map.json").write_text('{"source_map": true}', encoding="utf-8")
            external_map = root / "external-map.json"
            external_map.write_text('{"replay_map": true}', encoding="utf-8")

            quality_dir = _prepare_replay_quality_dir(
                QwenMultiObjectiveConfig(output_dir=root / "replay", width_pruning_group_map_path=str(external_map)),
                trial,
                root / "source",
            )
            _ensure_quality_report_width_group_map(
                QwenMultiObjectiveConfig(output_dir=root / "replay", width_pruning_group_map_path=str(external_map)),
                quality_dir,
            )

            self.assertEqual(
                (root / "source" / "trial-0007" / "quality" / "qwen-width-pruning-group-map.json").read_text(
                    encoding="utf-8"
                ),
                '{"source_map": true}',
            )
            self.assertEqual((quality_dir / "qwen-quality-search-report.json").read_text(encoding="utf-8"), '{"source": true}')
            self.assertEqual((quality_dir / "qwen-width-pruning-group-map.json").read_text(encoding="utf-8"), '{"replay_map": true}')

    def test_replay_mlflow_source_downloads_selected_trial_quality_artifacts(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=9,
            candidate_id="candidate-9",
            params={},
            benchmark_score=0.75,
            latency_p95_seconds=0.35,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
            mlflow_run_id="trial-run-9",
        )

        class FakeArtifacts:
            def __init__(self):
                self.calls = []

            def download_artifacts(self, *, run_id, artifact_path, dst_path):
                self.calls.append((run_id, artifact_path, dst_path))
                target = Path(dst_path) / Path(artifact_path).name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"{run_id}:{artifact_path}", encoding="utf-8")
                return str(target)

        fake_artifacts = FakeArtifacts()
        fake_mlflow = types.SimpleNamespace(set_tracking_uri=mock.MagicMock(), artifacts=fake_artifacts)

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}):
            source_dir = _download_replay_trial_quality_artifacts_from_mlflow(
                QwenMultiObjectiveConfig(
                    output_dir=Path(directory),
                    mlflow_tracking_uri="http://mlflow",
                    latency_calibration_enabled=False,
                ),
                (trial,),
            )

            quality_dir = source_dir / "trial-0009" / "quality"
            self.assertEqual(
                (quality_dir / "qwen-quality-search-report.json").read_text(encoding="utf-8"),
                "trial-run-9:qwen-candidates/candidate-9/qwen-quality-search-report.json",
            )
            self.assertEqual(
                (quality_dir / "qwen-width-pruning-group-map.json").read_text(encoding="utf-8"),
                "trial-run-9:qwen-candidates/candidate-9/qwen-width-pruning-group-map.json",
            )
            self.assertEqual(
                fake_artifacts.calls,
                [
                    (
                        "trial-run-9",
                        "qwen-candidates/candidate-9/qwen-quality-search-report.json",
                        str(quality_dir),
                    ),
                    (
                        "trial-run-9",
                        "qwen-candidates/candidate-9/qwen-width-pruning-group-map.json",
                        str(quality_dir),
                    ),
                ],
            )

    def test_checkpoint_materialization_runs_periodically_and_prunes_old_local_artifacts(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.02, 0.03)]
        materialization_dirs = []

        def fake_materialize(config):
            materialization_dirs.append(config.output_dir)
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.8,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.8, metrics={"acc,none": 0.8}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p95_seconds=0.25,
                    tokens_per_second=100.0,
                    quality={"loss_regression": 0.01},
                ),
            ),
        )

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="checkpoint-smoke",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=0,
                    pareto_finalist_top_k=0,
                    latency_calibration_enabled=False,
                    checkpoint_materialization_enabled=True,
                    checkpoint_interval_trials=1,
                    checkpoint_top_k=1,
                    checkpoint_retention_limit=1,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            checkpoint_report = json.loads(
                (Path(directory) / "qwen-checkpoint-materialization-report.json").read_text(encoding="utf-8")
            )
            first_checkpoint_dir_exists = any(path.name == "checkpoint-0001-materialization" and path.exists() for path in materialization_dirs)
            second_checkpoint_dir_exists = any(path.name == "checkpoint-0002-materialization" and path.exists() for path in materialization_dirs)
            third_checkpoint_dir_exists = any(path.name == "checkpoint-0003-materialization" and path.exists() for path in materialization_dirs)

        self.assertEqual(len(report.checkpoint_materializations), 3)
        self.assertFalse(report.checkpoint_materializations[0].retained)
        self.assertFalse(report.checkpoint_materializations[1].retained)
        self.assertTrue(report.checkpoint_materializations[2].retained)
        self.assertEqual(checkpoint_report["checkpoint_count"], 3)
        self.assertFalse(checkpoint_report["checkpoints"][0]["retained"])
        self.assertFalse(checkpoint_report["checkpoints"][1]["retained"])
        self.assertTrue(checkpoint_report["checkpoints"][2]["retained"])
        self.assertTrue(all(checkpoint["target_trial_number"] is None for checkpoint in checkpoint_report["checkpoints"]))
        self.assertFalse(first_checkpoint_dir_exists)
        self.assertFalse(second_checkpoint_dir_exists)
        self.assertTrue(third_checkpoint_dir_exists)
        self.assertTrue(any(trial.metrics.get("checkpoint.materialized") == 1.0 for trial in report.trials))
        self.assertTrue(all(not trial.materialized for trial in report.trials if not trial.finalist_candidate))

    def test_trial_interval_checkpoint_materializes_interval_aligned_trial(self):
        quality_results = [
            fake_quality_report(0.01, search_latency=0.1),
            fake_quality_report(0.05, search_latency=0.5),
            fake_quality_report(0.02, search_latency=0.2),
        ]
        materialized_trial_numbers = []

        def fake_materialize(config):
            materialized_trial_numbers.append(config.output_dir.parent.name)
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.8,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.8, metrics={"acc,none": 0.8}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p95_seconds=0.25,
                    tokens_per_second=100.0,
                    quality={"loss_regression": 0.02},
                ),
            ),
        )

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="checkpoint-interval-aligned",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=0,
                    pareto_finalist_top_k=0,
                    latency_calibration_enabled=False,
                    checkpoint_materialization_enabled=True,
                    checkpoint_selection_mode=CHECKPOINT_SELECTION_INTERVAL_ALIGNED,
                    checkpoint_interval_trials=2,
                    checkpoint_top_k=2,
                    checkpoint_retention_limit=1,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            checkpoint_report = json.loads(
                (Path(directory) / "qwen-checkpoint-materialization-report.json").read_text(encoding="utf-8")
            )

        self.assertEqual(materialized_trial_numbers, ["trial-0002"])
        self.assertEqual(len(report.checkpoint_materializations), 1)
        self.assertEqual(report.checkpoint_materializations[0].target_trial_number, 2)
        self.assertEqual(checkpoint_report["checkpoints"][0]["trigger_type"], "trials")
        self.assertEqual(checkpoint_report["checkpoints"][0]["interval_boundary"], 2)
        self.assertEqual(checkpoint_report["checkpoints"][0]["selected_trials"][0]["trial_number"], 2)

    def test_trial_interval_checkpoint_defaults_to_best_so_far_selection(self):
        quality_results = [
            fake_quality_report(0.01, search_latency=0.1),
            fake_quality_report(0.05, search_latency=0.5),
            fake_quality_report(0.02, search_latency=0.2),
        ]
        materialized_trial_numbers = []

        def fake_materialize(config):
            materialized_trial_numbers.append(config.output_dir.parent.name)
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.8,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.8, metrics={"acc,none": 0.8}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p95_seconds=0.25,
                    tokens_per_second=100.0,
                    quality={"loss_regression": 0.01},
                ),
            ),
        )

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="checkpoint-best-so-far-default",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=0,
                    pareto_finalist_top_k=0,
                    latency_calibration_enabled=False,
                    checkpoint_materialization_enabled=True,
                    checkpoint_interval_trials=2,
                    checkpoint_top_k=1,
                    checkpoint_retention_limit=1,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            checkpoint_report = json.loads(
                (Path(directory) / "qwen-checkpoint-materialization-report.json").read_text(encoding="utf-8")
            )

        self.assertEqual(materialized_trial_numbers, ["trial-0000"])
        self.assertEqual(report.checkpoint_selection_mode, CHECKPOINT_SELECTION_BEST_SO_FAR)
        self.assertIsNone(report.checkpoint_materializations[0].target_trial_number)
        self.assertEqual(checkpoint_report["checkpoints"][0]["trigger_type"], "trials")
        self.assertEqual(checkpoint_report["checkpoints"][0]["interval_boundary"], 2)
        self.assertIsNone(checkpoint_report["checkpoints"][0]["target_trial_number"])
        self.assertEqual(checkpoint_report["checkpoints"][0]["selected_trials"][0]["trial_number"], 0)

    def test_trial_interval_checkpoint_records_skip_for_rejected_interval_trial(self):
        quality_results = [
            fake_quality_report(0.01),
            fake_quality_report(0.02),
            fake_rejected_quality_report(),
        ]

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates"
        ) as materialize_mock:
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="checkpoint-interval-skip",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=0,
                    pareto_finalist_top_k=0,
                    latency_calibration_enabled=False,
                    checkpoint_materialization_enabled=True,
                    checkpoint_selection_mode=CHECKPOINT_SELECTION_INTERVAL_ALIGNED,
                    checkpoint_interval_trials=2,
                    checkpoint_top_k=1,
                    checkpoint_retention_limit=1,
                    use_optuna=False,
                )
            )
            checkpoint_report = json.loads(
                (Path(directory) / "qwen-checkpoint-materialization-report.json").read_text(encoding="utf-8")
            )

        materialize_mock.assert_not_called()
        self.assertEqual(len(report.checkpoint_materializations), 1)
        self.assertEqual(report.checkpoint_materializations[0].selected_trials, ())
        self.assertEqual(report.checkpoint_materializations[0].skipped_trials[0]["trial_number"], 2)
        self.assertEqual(report.checkpoint_materializations[0].skipped_trials[0]["reason"], "interval_trial_not_accepted")
        self.assertEqual(checkpoint_report["checkpoints"][0]["skipped_trials"][0]["reason"], "interval_trial_not_accepted")

    def test_time_checkpoint_keeps_ranked_current_candidate_selection(self):
        trial_results = (
            QwenMultiObjectiveTrialResult(
                trial_number=1,
                candidate_id="trial-0001",
                params={},
                benchmark_score=0.8,
                latency_p95_seconds=0.4,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=2,
                candidate_id="trial-0002",
                params={},
                benchmark_score=0.95,
                latency_p95_seconds=0.5,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
            ),
        )

        selected = _checkpoint_selection_for_trigger(
            trial_results,
            QwenMultiObjectiveConfig(checkpoint_top_k=1),
            _CheckpointTrigger(label="seconds:60", trigger_type="seconds"),
        )

        self.assertEqual([trial.trial_number for trial in selected], [2, 1])

    def test_checkpoint_materialization_does_not_change_finalist_selection(self):
        quality_results = [
            fake_quality_report(0.01, search_latency=0.1),
            fake_quality_report(0.02, search_latency=0.2),
            fake_quality_report(0.03, search_latency=0.3),
        ]
        materialized_trial_numbers = []

        def fake_materialize(config):
            materialized_trial_numbers.append(config.output_dir.parent.name)
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.1,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.1, metrics={"acc,none": 0.1}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p95_seconds=0.25,
                    tokens_per_second=100.0,
                    quality={"loss_regression": 0.01},
                ),
            ),
        )

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="checkpoint-selection",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=1,
                    latency_calibration_enabled=False,
                    checkpoint_materialization_enabled=True,
                    checkpoint_interval_trials=1,
                    checkpoint_top_k=2,
                    checkpoint_retention_limit=1,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )

        finalists = {trial.trial_number for trial in report.trials if trial.finalist_candidate}
        self.assertEqual(finalists, {0, 1})
        self.assertIn("trial-0001", materialized_trial_numbers)
        self.assertFalse(report.trials[2].finalist_candidate)

    def test_checkpoint_materialization_keeps_canonical_search_metrics_isolated(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.02)]

        def fake_materialize(config):
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.1,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.1, metrics={"acc,none": 0.1}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p95_seconds=0.25,
                    tokens_per_second=100.0,
                    quality={"loss_regression": 0.01},
                ),
            ),
        )

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._materialize_lean_finalists",
            side_effect=lambda config, ranked, tinybenchmarks_runner, baseline_metrics: tuple(ranked),
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="checkpoint-isolated",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=2,
                    finalist_top_k=0,
                    latency_calibration_enabled=False,
                    checkpoint_materialization_enabled=True,
                    checkpoint_interval_trials=1,
                    checkpoint_top_k=1,
                    checkpoint_retention_limit=1,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )

        checkpointed = [trial for trial in report.trials if trial.metrics.get("checkpoint.materialized") == 1.0]
        self.assertTrue(checkpointed)
        self.assertTrue(all("tinybenchmarks.composite_score" not in trial.metrics for trial in checkpointed))
        self.assertTrue(all("deployment.latency_p95_seconds" not in trial.metrics for trial in checkpointed))
        self.assertTrue(all(trial.metrics["objective.latency_source.search_masked"] == 1.0 for trial in checkpointed))

    def test_checkpoint_materialization_can_skip_tinybenchmarks(self):
        quality_results = [fake_quality_report(0.01)]
        tinybenchmarks_calls = []

        def fake_materialize(config):
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            tinybenchmarks_calls.append(config.run_id)
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.1,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.1, metrics={"acc,none": 0.1}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p95_seconds=0.25,
                    tokens_per_second=100.0,
                    quality={"loss_regression": 0.01},
                ),
            ),
        )

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._materialize_lean_finalists",
            side_effect=lambda config, ranked, tinybenchmarks_runner, baseline_metrics: tuple(ranked),
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="checkpoint-skip-tinybenchmarks",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                    finalist_top_k=0,
                    latency_calibration_enabled=False,
                    checkpoint_materialization_enabled=True,
                    checkpoint_interval_trials=1,
                    checkpoint_top_k=1,
                    checkpoint_retention_limit=1,
                    checkpoint_tinybenchmarks_enabled=False,
                    baseline_enabled=False,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )

        self.assertEqual(tinybenchmarks_calls, [])
        self.assertFalse(report.checkpoint_tinybenchmarks_enabled)
        checkpointed = [trial for trial in report.trials if trial.metrics.get("checkpoint.materialized") == 1.0]
        self.assertEqual(len(checkpointed), 1)
        self.assertEqual(checkpointed[0].metrics["checkpoint.tinybenchmarks_enabled"], 0.0)
        self.assertEqual(checkpointed[0].metrics["checkpoint.tinybenchmarks_skipped"], 1.0)
        self.assertEqual(checkpointed[0].metrics["checkpoint.tinybenchmarks_ran"], 0.0)

    def test_checkpoint_tinybenchmarks_skip_does_not_disable_finalist_tinybenchmarks(self):
        quality_results = [fake_quality_report(0.01)]
        tinybenchmarks_calls = []

        def fake_materialize(config):
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            tinybenchmarks_calls.append(config.run_id)
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.9,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.9, metrics={"acc,none": 0.9}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p95_seconds=0.25,
                    tokens_per_second=100.0,
                    quality={"loss_regression": 0.01},
                ),
            ),
        )

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="checkpoint-skip-finalist-tinybenchmarks",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                    finalist_top_k=1,
                    latency_calibration_enabled=False,
                    checkpoint_materialization_enabled=True,
                    checkpoint_interval_trials=1,
                    checkpoint_top_k=1,
                    checkpoint_retention_limit=1,
                    checkpoint_tinybenchmarks_enabled=False,
                    baseline_enabled=False,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )

        self.assertEqual(len(tinybenchmarks_calls), 1)
        self.assertTrue(tinybenchmarks_calls[0].startswith("checkpoint-skip-finalist-tinybenchmarks-trial-0000-"))
        self.assertTrue(tinybenchmarks_calls[0].endswith("-finalist"))
        self.assertEqual(report.trials[0].benchmark_score, 0.9)
        self.assertEqual(report.trials[0].metrics["tinybenchmarks.composite_score"], 0.9)

    def test_structural_width_finalist_runs_tinybenchmarks(self):
        quality_results = [fake_quality_report(0.01)]
        tinybenchmarks_calls = []

        def fake_materialize(config):
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            (candidate_dir / "pruning_metadata.json").write_text(
                json.dumps(
                    {
                        "schema_version": "qwen-candidate-artifact-v1",
                        "base_model_id": "Qwen/Qwen2-1.5B",
                        "pruning": {"width_materialization": "structural_tensor_surgery"},
                    }
                ),
                encoding="utf-8",
            )
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            tinybenchmarks_calls.append(config.run_id)
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.9,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.9, metrics={"acc,none": 0.9}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p95_seconds=0.25,
                    tokens_per_second=100.0,
                    quality={"loss_regression": 0.01},
                ),
            ),
        )

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        class RunContext:
            def __init__(self, run_id):
                self.info = types.SimpleNamespace(run_id=run_id)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return None

        class FakeMlflow:
            def __init__(self):
                self.created_run_ids = []
                self.set_tracking_uri = mock.MagicMock()
                self.set_experiment = mock.MagicMock()
                self.log_params = mock.MagicMock()
                self.log_metrics = mock.MagicMock()
                self.set_tags = mock.MagicMock()
                self.log_artifact = mock.MagicMock()
                self.log_artifacts = mock.MagicMock()
                self.start_run = mock.MagicMock(side_effect=self._start_run)

            def _start_run(self, **kwargs):
                run_id = kwargs.get("run_id")
                if run_id is None:
                    run_id = f"mlflow-run-{len(self.created_run_ids)}"
                    self.created_run_ids.append(run_id)
                return RunContext(run_id)

        fake_mlflow = FakeMlflow()

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            sys.modules,
            {"mlflow": fake_mlflow},
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="structural-finalist-skip-generic-tinybenchmarks",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                    finalist_top_k=1,
                    latency_calibration_enabled=False,
                    checkpoint_materialization_enabled=False,
                    baseline_enabled=False,
                    use_optuna=False,
                    mlflow_tracking_uri="http://mlflow.example:5000",
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )

        self.assertEqual(len(tinybenchmarks_calls), 1)
        self.assertTrue(
            tinybenchmarks_calls[0].startswith("structural-finalist-skip-generic-tinybenchmarks-trial-0000-")
        )
        self.assertTrue(tinybenchmarks_calls[0].endswith("-finalist"))
        self.assertEqual(report.trials[0].benchmark_score, 0.9)
        self.assertEqual(report.trials[0].objective_quality_score, 0.9)
        self.assertEqual(report.trials[0].objective_latency_score, 0.25)
        self.assertEqual(report.trials[0].metrics["tinybenchmarks.composite_score"], 0.9)
        self.assertEqual(report.trials[0].metrics["tinybenchmarks.skipped_structural_manifest_loader"], 0.0)
        self.assertNotIn("tinybenchmarks.skipped", report.trials[0].metrics)
        self.assertEqual(report.trials[0].metrics["deployment.latency_p95_seconds"], 0.25)
        self.assertEqual(report.trials[0].metrics["objective.raw_benchmark_score"], 0.9)
        self.assertEqual(report.trials[0].metrics["objective.raw_latency_p95_seconds"], 0.25)
        self.assertEqual(report.trials[0].metrics["objective.quality_score"], 0.9)
        self.assertEqual(report.trials[0].metrics["objective.latency_score"], 0.25)
        objective_tag_payloads = [
            call.args[0] for call in fake_mlflow.set_tags.call_args_list if "slm.objective.quality_saturated" in call.args[0]
        ]
        self.assertIn(
            {
                "slm.objective.priority_mode": OBJECTIVE_PRIORITY_MODE_PARETO,
                "slm.objective.quality_saturated": "false",
            },
            objective_tag_payloads,
        )
        objective_run_ids = [
            call.kwargs.get("run_id")
            for call in fake_mlflow.start_run.call_args_list
            if call.kwargs.get("run_id") == report.trials[0].mlflow_run_id
        ]
        self.assertGreaterEqual(len(objective_run_ids), 2)

    def test_checkpoint_materialization_is_disabled_by_default(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.02)]

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates"
        ) as materialize_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._materialize_lean_finalists",
            side_effect=lambda config, ranked, tinybenchmarks_runner, baseline_metrics: tuple(ranked),
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="checkpoint-disabled",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=2,
                    finalist_top_k=0,
                    latency_calibration_enabled=False,
                    checkpoint_interval_trials=1,
                    use_optuna=False,
                )
            )
            checkpoint_report_exists = (Path(directory) / "qwen-checkpoint-materialization-report.json").exists()

        self.assertFalse(report.checkpoint_materialization_enabled)
        self.assertEqual(report.checkpoint_materializations, ())
        self.assertFalse(checkpoint_report_exists)
        materialize_mock.assert_not_called()

    def test_latency_calibration_failure_clears_non_finalist_artifact_state(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.02, 0.03)]
        materialization_dirs = []

        def fake_materialize(config):
            materialization_dirs.append(config.output_dir)
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.8,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.8, metrics={"acc,none": 0.8}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_results = [
            types.SimpleNamespace(
                failed_count=0,
                candidates=(
                    types.SimpleNamespace(
                        latency_p95_seconds=0.25,
                        tokens_per_second=100.0,
                        quality={"loss_regression": 0.01},
                    ),
                ),
            ),
            types.SimpleNamespace(
                failed_count=1,
                candidates=(types.SimpleNamespace(failure_modes=("benchmark_failed",)),),
            ),
        ]

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            side_effect=benchmark_results,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=0,
                    latency_calibration_count=2,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            calibration_dirs = [path for path in materialization_dirs if path.name == "calibration-materialization"]
            calibration_dir_exists = calibration_dirs[0].exists()

        non_finalist_calibrated = [
            trial for trial in report.trials if not trial.finalist_candidate and "latency.calibration_sample" in trial.metrics
        ]
        self.assertEqual(len(non_finalist_calibrated), 1)
        self.assertEqual(non_finalist_calibrated[0].state, "FAIL")
        self.assertFalse(non_finalist_calibrated[0].materialized)
        self.assertIsNone(non_finalist_calibrated[0].artifact_uri)
        self.assertEqual(non_finalist_calibrated[0].metrics["materialization.retained_artifact"], 0.0)
        self.assertIn("benchmark_failed", non_finalist_calibrated[0].failure_modes[0])
        self.assertFalse(calibration_dir_exists)

    def test_optimizer_owns_one_mlflow_candidate_run_per_trial(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.02, 0.03)]
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/finalist"), artifact_uri="s3://finalist")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_candidate = types.SimpleNamespace(
            latency_p95_seconds=0.31,
            tokens_per_second=99.0,
            quality={"loss_regression": 0.01},
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))

        class RunContext:
            def __init__(self, run_id):
                self.info = types.SimpleNamespace(run_id=run_id)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return None

        class FakeMlflow:
            def __init__(self):
                self.created_run_ids = []
                self.set_tracking_uri = mock.MagicMock()
                self.set_experiment = mock.MagicMock()
                self.log_params = mock.MagicMock()
                self.log_metrics = mock.MagicMock()
                self.set_tags = mock.MagicMock()
                self.log_artifacts = mock.MagicMock()
                self.start_run = mock.MagicMock(side_effect=self._start_run)

            def _start_run(self, **kwargs):
                run_id = kwargs.get("run_id")
                if run_id is None:
                    run_id = f"mlflow-run-{len(self.created_run_ids)}"
                    self.created_run_ids.append(run_id)
                return RunContext(run_id)

        fake_mlflow = FakeMlflow()

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.8,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.8, metrics={"acc,none": 0.8}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        resident_evaluator = FakeResidentQualityEvaluator(quality_results)
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ) as materialize_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ) as benchmark_mock:
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=0,
                    latency_calibration_enabled=False,
                    use_optuna=False,
                    mlflow_tracking_uri="http://mlflow.example:5000",
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )

        candidate_creates = [
            call.kwargs
            for call in fake_mlflow.start_run.call_args_list
            if call.kwargs.get("run_id") is None and call.kwargs.get("run_name", "").startswith("trial-")
        ]
        summary_creates = [
            call.kwargs
            for call in fake_mlflow.start_run.call_args_list
            if call.kwargs.get("run_name") == "lean-summary"
        ]
        self.assertEqual(len(candidate_creates), 3)
        self.assertEqual(len(summary_creates), 1)
        self.assertEqual({call["run_name"] for call in candidate_creates}, {trial.candidate_id for trial in report.trials})
        self.assertEqual(len({trial.mlflow_run_id for trial in report.trials}), 3)
        self.assertTrue(all(call.args[0].mlflow_logging_mode == "caller-owned" for call in resident_evaluator.evaluate.call_args_list))
        self.assertTrue(all(call.args[0].mlflow_logging_mode == "caller-owned" for call in materialize_mock.call_args_list))
        self.assertTrue(all(call.args[0].mlflow_logging_mode == "caller-owned" for call in benchmark_mock.call_args_list))
        tag_payloads = [call.args[0] for call in fake_mlflow.set_tags.call_args_list]
        candidate_tags = [tags for tags in tag_payloads if tags.get("slm.run_type") == "candidate"]
        summary_tags = [tags for tags in tag_payloads if tags.get("slm.run_type") == "summary"]
        self.assertEqual({tags["slm.candidate_id"] for tags in candidate_tags}, {trial.candidate_id for trial in report.trials})
        self.assertEqual({tags["slm.run_id"] for tags in candidate_tags}, {"multi"})
        self.assertEqual({tags["slm.job_name"] for tags in candidate_tags}, {"multi"})
        self.assertEqual(len(summary_tags), 1)
        self.assertNotIn("slm.candidate_id", summary_tags[0])
        self.assertEqual(summary_tags[0]["slm.run_id"], "multi")

    def test_failed_trial_records_dominated_objectives(self):
        resident_evaluator = FakeResidentQualityEvaluator(RuntimeError("cuda_unavailable"))
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            return_value=resident_evaluator,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cuda",
                    trial_count=1,
                    use_optuna=False,
                )
            )

        self.assertEqual(report.failed_count, 1)
        self.assertEqual(report.trials[0].benchmark_score, 0.0)
        self.assertGreater(report.trials[0].latency_p95_seconds, 1000.0)
        self.assertIn("cuda_unavailable", report.trials[0].failure_modes[0])

    def test_resident_runtime_init_failure_is_reported_as_trial_failure(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.QwenResidentQualityEvaluator.from_config",
            side_effect=RuntimeError("missing_local_model_files"),
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="resident-init-failure",
                    output_dir=Path(directory),
                    device="cuda",
                    trial_count=2,
                    use_optuna=False,
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                    finalist_top_k=0,
                    latency_calibration_enabled=False,
                )
            )
            payload = json.loads((Path(directory) / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))

        self.assertEqual(report.failed_count, 2)
        self.assertEqual(report.completed_count, 0)
        self.assertEqual(payload["failed_count"], 2)
        self.assertEqual(payload["trial_count"], 2)
        self.assertTrue(
            all("resident_quality_runtime_init_failed" in trial.failure_modes[0] for trial in report.trials)
        )
        self.assertTrue(all("missing_local_model_files" in trial.failure_modes[0] for trial in report.trials))

    def test_optuna_path_creates_nsga_ii_study_with_multi_objective_directions(self):
        class FakeSampler:
            def __init__(self, population_size, seed):
                self.population_size = population_size
                self.seed = seed

        class FakeStudy:
            def __init__(self):
                self.objectives = []

            def optimize(self, objective, n_trials):
                for number in range(n_trials):
                    trial = FakeTrial()
                    trial.number = number
                    self.objectives.append(objective(trial))

        fake_study = FakeStudy()
        fake_optuna = types.SimpleNamespace(
            samplers=types.SimpleNamespace(NSGAIISampler=FakeSampler),
            create_study=mock.MagicMock(return_value=fake_study),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"optuna": fake_optuna}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial",
            side_effect=[
                types.SimpleNamespace(
                    trial_number=0,
                    candidate_id="trial-0",
                    params={"depth_layer": 20},
                    benchmark_score=0.8,
                    latency_p95_seconds=0.5,
                    state="COMPLETE",
                    pareto_candidate=False,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    finalist_candidate=False,
                    materialized=True,
                    artifact_uri="s3://candidate",
                    recipe={"candidate_id": "trial-0"},
                    metrics={},
                    failure_modes=(),
                )
            ],
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    trial_count=1,
                    use_optuna=True,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                )
            )

        fake_optuna.create_study.assert_called_once()
        kwargs = fake_optuna.create_study.call_args.kwargs
        self.assertEqual(kwargs["directions"], ["maximize", "minimize"])
        self.assertEqual(fake_study.objectives, [(0.8, 0.5)])
        self.assertEqual(report.completed_count, 1)

    def test_finalists_include_pareto_and_top_quality_candidates(self):
        trial_results = [
            types.SimpleNamespace(
                trial_number=0,
                candidate_id="slow-good",
                params={"depth_layer": 20},
                benchmark_score=0.9,
                latency_p95_seconds=10.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                finalist_candidate=False,
                materialized=False,
                artifact_uri=None,
                recipe={"candidate_id": "slow-good"},
                metrics={"quality.proxy_score": 0.9},
                failure_modes=(),
            ),
            types.SimpleNamespace(
                trial_number=1,
                candidate_id="fast-ok",
                params={"depth_layer": 21},
                benchmark_score=0.8,
                latency_p95_seconds=1.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                finalist_candidate=False,
                materialized=False,
                artifact_uri=None,
                recipe={"candidate_id": "fast-ok"},
                metrics={"quality.proxy_score": 0.8},
                failure_modes=(),
            ),
            types.SimpleNamespace(
                trial_number=2,
                candidate_id="dominated",
                params={"depth_layer": 22},
                benchmark_score=0.7,
                latency_p95_seconds=9.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                finalist_candidate=False,
                materialized=False,
                artifact_uri=None,
                recipe={"candidate_id": "dominated"},
                metrics={"quality.proxy_score": 0.7},
                failure_modes=(),
            ),
        ]

        class FakeSampler:
            def __init__(self, population_size, seed):
                self.population_size = population_size
                self.seed = seed

        class FakeStudy:
            def __init__(self):
                self.next_trial_number = 0

            def optimize(self, objective, n_trials):
                for _ in range(n_trials):
                    trial = FakeTrial()
                    trial.number = self.next_trial_number
                    self.next_trial_number += 1
                    trial.suggest_int = lambda name, low, high, *, trial=trial: min(high, low + trial.number)
                    trial.suggest_categorical = (
                        lambda name, choices, *, trial=trial: choices[min(len(choices) - 1, trial.number)]
                    )
                    objective(trial)

        fake_optuna = types.SimpleNamespace(
            samplers=types.SimpleNamespace(NSGAIISampler=FakeSampler),
            create_study=mock.MagicMock(return_value=FakeStudy()),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"optuna": fake_optuna}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial",
            side_effect=trial_results,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    trial_count=3,
                    finalist_top_k=1,
                    use_optuna=True,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                )
            )

        finalists = {trial.candidate_id for trial in report.trials if trial.finalist_candidate}
        self.assertEqual(finalists, {"slow-good", "fast-ok", "dominated"})
        self.assertEqual(report.finalist_top_k, 1)

    def test_finalist_top_k_adds_non_pareto_budget_after_pareto_trials(self):
        trial_results = [
            QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="pareto-best-quality",
                params={},
                benchmark_score=0.99,
                latency_p95_seconds=5.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.99},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=1,
                candidate_id="pareto-best-latency",
                params={},
                benchmark_score=0.8,
                latency_p95_seconds=1.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.8},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=2,
                candidate_id="additional-quality-finalist",
                params={},
                benchmark_score=0.95,
                latency_p95_seconds=6.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.95},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=3,
                candidate_id="dominated",
                params={},
                benchmark_score=0.7,
                latency_p95_seconds=8.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.7},
            ),
        ]

        finalists = _select_finalist_trial_numbers(trial_results, {0, 1}, finalist_top_k=1)

        self.assertEqual(finalists, {0, 1, 2})

    def test_pareto_finalist_top_k_caps_pareto_candidates_deterministically(self):
        trial_results = [
            QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="pareto-low-quality",
                params={},
                benchmark_score=0.7,
                latency_p95_seconds=1.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.7},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=1,
                candidate_id="pareto-best-quality",
                params={},
                benchmark_score=0.95,
                latency_p95_seconds=9.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.95},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=2,
                candidate_id="pareto-tiebreak-latency",
                params={},
                benchmark_score=0.95,
                latency_p95_seconds=2.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.95},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=3,
                candidate_id="non-pareto-quality",
                params={},
                benchmark_score=0.9,
                latency_p95_seconds=3.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.9},
            ),
        ]

        finalists = _select_finalist_trial_numbers(
            trial_results,
            {0, 1, 2},
            finalist_top_k=1,
            pareto_finalist_top_k=2,
        )

        self.assertEqual(finalists, {1, 2, 3})

    def test_finalist_selection_keeps_one_candidate_per_architecture_hash(self):
        trial_results = [
            QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="pareto-duplicate-a",
                params={},
                benchmark_score=0.96,
                latency_p95_seconds=2.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.96},
                architecture_hash="duplicate-hash",
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=1,
                candidate_id="pareto-duplicate-b",
                params={},
                benchmark_score=0.95,
                latency_p95_seconds=1.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.95},
                architecture_hash="duplicate-hash",
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=2,
                candidate_id="pareto-unique",
                params={},
                benchmark_score=0.9,
                latency_p95_seconds=0.8,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.9},
                architecture_hash="unique-pareto-hash",
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=3,
                candidate_id="quality-duplicate",
                params={},
                benchmark_score=0.99,
                latency_p95_seconds=10.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.99},
                architecture_hash="duplicate-hash",
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=4,
                candidate_id="quality-unique",
                params={},
                benchmark_score=0.88,
                latency_p95_seconds=3.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.88},
                architecture_hash="unique-quality-hash",
            ),
        ]

        finalists = _select_finalist_trial_numbers(
            trial_results,
            {0, 1, 2},
            finalist_top_k=1,
            pareto_finalist_top_k=None,
        )

        self.assertEqual(finalists, {0, 2, 4})

    def test_pareto_finalist_top_k_zero_keeps_only_extra_quality_finalists(self):
        trial_results = [
            QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="pareto",
                params={},
                benchmark_score=1.0,
                latency_p95_seconds=1.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=1,
                candidate_id="non-pareto",
                params={},
                benchmark_score=0.9,
                latency_p95_seconds=2.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
            ),
        ]

        finalists = _select_finalist_trial_numbers(trial_results, {0}, finalist_top_k=1, pareto_finalist_top_k=0)
        ranked = _rank_trials(trial_results, {0}, finalists, retained_pareto_numbers=set())

        self.assertEqual(finalists, {1})
        self.assertTrue(ranked[0].pareto_candidate)
        self.assertTrue(ranked[0].pareto_finalist_skipped)
        self.assertFalse(ranked[0].finalist_candidate)
        self.assertTrue(ranked[1].extra_quality_finalist)

    def test_throughput_first_finalist_selection_prioritizes_fast_extra_candidates(self):
        trial_results = [
            QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="retained-pareto",
                params={"recipe_id": "pareto"},
                benchmark_score=0.9,
                latency_p95_seconds=1.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.9, "search.tokens_per_second": 90.0},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=1,
                candidate_id="quality-first-extra",
                params={"recipe_id": "quality"},
                benchmark_score=0.95,
                latency_p95_seconds=5.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.95, "search.tokens_per_second": 20.0},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=2,
                candidate_id="throughput-first-extra",
                params={"recipe_id": "throughput"},
                benchmark_score=0.8,
                latency_p95_seconds=0.5,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.8, "search.tokens_per_second": 200.0},
            ),
        ]

        quality_first = _select_finalist_trial_numbers(
            trial_results,
            {0},
            finalist_top_k=1,
            finalist_selection_mode=FINALIST_SELECTION_QUALITY_FIRST,
        )
        throughput_first = _select_finalist_trial_numbers(
            trial_results,
            {0},
            finalist_top_k=1,
            finalist_selection_mode=FINALIST_SELECTION_THROUGHPUT_FIRST,
        )

        self.assertEqual(quality_first, {0, 1})
        self.assertEqual(throughput_first, {0, 2})

    def test_rank_trials_reports_finalist_selection_reason(self):
        trial_results = [
            QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="retained-pareto",
                params={"recipe_id": "pareto"},
                benchmark_score=0.9,
                latency_p95_seconds=1.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.9},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=1,
                candidate_id="skipped-pareto",
                params={"recipe_id": "skipped-pareto"},
                benchmark_score=0.85,
                latency_p95_seconds=1.5,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.85},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=2,
                candidate_id="throughput-extra",
                params={"recipe_id": "throughput"},
                benchmark_score=0.8,
                latency_p95_seconds=0.5,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.8, "search.tokens_per_second": 200.0},
            ),
        ]

        ranked = _rank_trials(
            trial_results,
            {0, 1},
            {0, 2},
            retained_pareto_numbers={0},
            finalist_selection_mode=FINALIST_SELECTION_THROUGHPUT_FIRST,
        )
        by_trial = {trial.trial_number: trial for trial in ranked}

        self.assertEqual(by_trial[0].finalist_selection_reason, "pareto")
        self.assertEqual(by_trial[0].finalist_selection_mode, FINALIST_SELECTION_THROUGHPUT_FIRST)
        self.assertEqual(by_trial[1].finalist_selection_reason, "pareto_skipped")
        self.assertEqual(by_trial[1].finalist_selection_mode, "")
        self.assertEqual(by_trial[2].finalist_selection_reason, "top_k_throughput_first")
        self.assertEqual(by_trial[2].finalist_selection_mode, FINALIST_SELECTION_THROUGHPUT_FIRST)

    def test_cli_materialization_policy_defaults_from_environment(self):
        with mock.patch.dict("os.environ", {"SLM_QWEN_MATERIALIZATION_POLICY": MATERIALIZATION_POLICY_PER_TRIAL}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization"
        ) as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "env-policy", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.materialization_policy, MATERIALIZATION_POLICY_PER_TRIAL)

    def test_cli_benchmark_isolation_mode_alias_is_normalized(self):
        with mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(
                [
                    "--run-id",
                    "isolation-cli-alias",
                    "--deterministic-smoke",
                    "--benchmark-isolation-mode",
                    "cache-clear",
                ]
            )

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.benchmark_isolation_mode, BENCHMARK_ISOLATION_CACHE_CLEAR)
        self.assertEqual(_run_parameters(config)["benchmark_isolation_mode"], BENCHMARK_ISOLATION_CACHE_CLEAR)

    def test_cli_benchmark_isolation_mode_env_alias_is_normalized(self):
        with mock.patch.dict("os.environ", {"SLM_QWEN_BENCHMARK_ISOLATION_MODE": "FULL_UNLOAD"}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization"
        ) as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "isolation-env-alias", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.benchmark_isolation_mode, BENCHMARK_ISOLATION_FULL_UNLOAD)
        self.assertEqual(_run_parameters(config)["benchmark_isolation_mode"], BENCHMARK_ISOLATION_FULL_UNLOAD)

    def test_cli_fail_hard_on_candidate_failures_defaults_from_environment(self):
        with mock.patch.dict("os.environ", {"SLM_QWEN_FAIL_HARD_ON_CANDIDATE_FAILURES": "1"}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization"
        ) as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "fail-hard-env", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertTrue(config.fail_hard_on_candidate_failures)

    def test_parse_optional_int_env_returns_default_when_empty(self):
        with mock.patch.dict("os.environ", {"SLM_QWEN_DEPTH_LAYER_MIN": "", "SLM_QWEN_DEPTH_LAYER_MAX": "   "}):
            self.assertEqual(_parse_optional_int_env("SLM_QWEN_DEPTH_LAYER_MIN", default=20), 20)
            self.assertEqual(_parse_optional_int_env("SLM_QWEN_DEPTH_LAYER_MAX", default=26), 26)

        self.assertIsNone(_parse_optional_int_env("SLM_QWEN_DOES_NOT_EXIST", default=None))

    def test_parse_str_env_returns_default_when_empty(self):
        with mock.patch.dict("os.environ", {"SLM_QWEN_DEPTH_LAYER_COUNTS": "   "}):
            self.assertEqual(_parse_str_env("SLM_QWEN_DEPTH_LAYER_COUNTS", default="1,2"), "1,2")

    def test_cli_depth_layer_defaults_are_used_when_environment_values_are_empty(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_DEPTH_LAYER_MIN": "",
                "SLM_QWEN_DEPTH_LAYER_MAX": "",
                "SLM_QWEN_DEPTH_LAYER_COUNTS": "",
            },
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "depth-layer-empty", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.search_space.depth_layer_min, 20)
        self.assertEqual(config.search_space.depth_layer_max, 26)
        self.assertEqual(config.search_space.depth_layer_counts, (1, 2))

    def test_cli_accepts_kd_mode_and_epochs_from_environment_and_arguments(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_KD_MODE": KD_MODE_PRIMITIVE,
                "SLM_QWEN_KD_EPOCHS": "7",
                "SLM_QWEN_KD_DEVICE_STRATEGY": KD_DEVICE_STRATEGY_SPLIT,
                "SLM_QWEN_KD_OPTIMIZER": KD_OPTIMIZER_SGD,
                "SLM_QWEN_KD_TORCH_DTYPE": "float16",
                "SLM_QWEN_KD_MLFLOW_LOG_INTERVAL": "4",
                "SLM_QWEN_KD_GPU_DEVICES": "0,1",
                "SLM_QWEN_FINALIST_MATERIALIZATION_PARALLELISM": "2",
                "SLM_QWEN_PER_TRIAL_KD_ENABLED": "1",
                "SLM_QWEN_PER_TRIAL_TINYBENCHMARKS_ENABLED": "1",
                "SLM_QWEN_PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE": "inline",
                "SLM_QWEN_PER_TRIAL_QUALITY_GATE_STAGE": PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED,
                "SLM_QWEN_DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE": "placeholder",
                "SLM_QWEN_PER_TRIAL_OPTIMIZER_LATENCY_SOURCE": PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_MATERIALIZED_PROBE,
                "SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_ITERATIONS": "2",
                "SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_WARMUP_ITERATIONS": "0",
                "SLM_QWEN_MATERIALIZED_PROBE_MAX_NEW_TOKENS": "8",
            },
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "kd-env", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.kd_mode, KD_MODE_PRIMITIVE)
        self.assertEqual(config.kd_epochs, 7)
        self.assertEqual(config.kd_device_strategy, KD_DEVICE_STRATEGY_SPLIT)
        self.assertEqual(config.kd_optimizer, KD_OPTIMIZER_SGD)
        self.assertEqual(config.kd_torch_dtype, "float16")
        self.assertEqual(config.kd_mlflow_log_interval, 4)
        self.assertEqual(config.kd_gpu_devices, ("0", "1"))
        self.assertEqual(config.finalist_materialization_parallelism, 2)
        self.assertTrue(config.per_trial_kd_enabled)
        self.assertTrue(config.per_trial_tinybenchmarks_enabled)
        self.assertEqual(config.per_trial_deployment_benchmark_mode, PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE)
        self.assertEqual(config.per_trial_quality_gate_stage, PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED)
        self.assertEqual(config.deferred_benchmark_objective_latency_source, "placeholder")
        self.assertEqual(
            config.per_trial_optimizer_latency_source,
            PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_MATERIALIZED_PROBE,
        )
        self.assertEqual(config.materialized_probe_benchmark_iterations, 2)
        self.assertEqual(config.materialized_probe_benchmark_warmup_iterations, 0)
        self.assertEqual(config.materialized_probe_max_new_tokens, 8)

        with mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(
                [
                    "--run-id",
                    "kd-cli",
                    "--deterministic-smoke",
                    "--kd-mode",
                    KD_MODE_DISABLED,
                    "--kd-epochs",
                    "3",
                    "--kd-device-strategy",
                    KD_DEVICE_STRATEGY_AUTO,
                    "--kd-teacher-device",
                    "cuda:0",
                    "--kd-student-device",
                    "cuda:1",
                    "--kd-optimizer",
                    KD_OPTIMIZER_ADAMW,
                    "--kd-torch-dtype",
                    "default",
                    "--kd-allow-high-memory",
                    "--kd-mlflow-log-interval",
                    "2",
                    "--per-trial-kd-enabled",
                    "--per-trial-tinybenchmarks-enabled",
                    "--per-trial-deployment-benchmark-mode",
                    "disabled",
                    "--per-trial-quality-gate-stage",
                    "post_materialization",
                    "--deferred-benchmark-objective-latency-source",
                    "search_proxy",
                    "--per-trial-optimizer-latency-source",
                    PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_SEARCH_PROXY,
                    "--materialized-probe-benchmark-iterations",
                    "4",
                    "--materialized-probe-benchmark-warmup-iterations",
                    "1",
                    "--materialized-probe-max-new-tokens",
                    "12",
                ]
            )

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.kd_mode, KD_MODE_DISABLED)
        self.assertEqual(config.kd_epochs, 3)
        self.assertEqual(config.kd_teacher_device, "cuda:0")
        self.assertEqual(config.kd_student_device, "cuda:1")
        self.assertEqual(config.kd_optimizer, KD_OPTIMIZER_ADAMW)
        self.assertEqual(config.kd_torch_dtype, "default")
        self.assertTrue(config.kd_allow_high_memory)
        self.assertEqual(config.kd_mlflow_log_interval, 2)
        self.assertTrue(config.per_trial_kd_enabled)
        self.assertTrue(config.per_trial_tinybenchmarks_enabled)
        self.assertEqual(config.per_trial_deployment_benchmark_mode, PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DISABLED)
        self.assertEqual(config.per_trial_quality_gate_stage, PER_TRIAL_QUALITY_GATE_STAGE_POST_MATERIALIZATION)
        self.assertEqual(config.deferred_benchmark_objective_latency_source, "search_proxy")
        self.assertEqual(config.per_trial_optimizer_latency_source, PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_SEARCH_PROXY)
        self.assertEqual(config.materialized_probe_benchmark_iterations, 4)
        self.assertEqual(config.materialized_probe_benchmark_warmup_iterations, 1)
        self.assertEqual(config.materialized_probe_max_new_tokens, 12)

    def test_default_kd_mode_is_qwen_teacher_student(self):
        config = QwenMultiObjectiveConfig()

        self.assertEqual(config.kd_mode, KD_MODE_QWEN_TEACHER_STUDENT)
        self.assertEqual(config.kd_epochs, 100)
        self.assertFalse(config.per_trial_kd_enabled)
        self.assertFalse(config.per_trial_tinybenchmarks_enabled)
        self.assertEqual(config.per_trial_deployment_benchmark_mode, PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED)
        self.assertEqual(config.per_trial_optimizer_latency_source, PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_SEARCH_PROXY)
        self.assertEqual(_effective_per_trial_quality_gate_stage(config), PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY)

    def test_kd_device_resolution_splits_auto_when_two_cuda_devices_are_visible(self):
        teacher_device, student_device = _resolve_kd_devices(
            FakeTorchRuntime(available=True, device_count=2),
            QwenMultiObjectiveConfig(device="cuda", kd_device_strategy=KD_DEVICE_STRATEGY_AUTO),
        )

        self.assertEqual(teacher_device, "cuda:0")
        self.assertEqual(student_device, "cuda:1")

    def test_kd_device_resolution_keeps_single_strategy_on_one_device(self):
        teacher_device, student_device = _resolve_kd_devices(
            FakeTorchRuntime(available=True, device_count=2),
            QwenMultiObjectiveConfig(device="cuda", kd_device_strategy=KD_DEVICE_STRATEGY_SINGLE),
        )

        self.assertEqual(teacher_device, "cuda")
        self.assertEqual(student_device, "cuda")

    def test_kd_device_resolution_rejects_split_without_two_cuda_devices(self):
        with self.assertRaisesRegex(RuntimeError, "requires_two_cuda_devices"):
            _resolve_kd_devices(
                FakeTorchRuntime(available=True, device_count=1),
                QwenMultiObjectiveConfig(device="cuda", kd_device_strategy=KD_DEVICE_STRATEGY_SPLIT),
            )

    def test_kd_device_resolution_preserves_explicit_teacher_and_student_devices(self):
        teacher_device, student_device = _resolve_kd_devices(
            FakeTorchRuntime(available=True, device_count=2),
            QwenMultiObjectiveConfig(
                device="cuda",
                kd_device_strategy=KD_DEVICE_STRATEGY_AUTO,
                kd_teacher_device="cuda:1",
                kd_student_device="cuda:0",
            ),
        )

        self.assertEqual(teacher_device, "cuda:1")
        self.assertEqual(student_device, "cuda:0")

    def test_move_batch_to_device_returns_copy_for_mutable_batch_encoding(self):
        encoded = FakeMutableBatchEncoding(
            {
                "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
            }
        )

        teacher_encoded = _move_batch_to_device(encoded, "cpu")
        student_encoded = _move_batch_to_device(encoded, "cpu")

        self.assertIsNot(teacher_encoded, encoded)
        self.assertIsNot(student_encoded, encoded)
        self.assertIsNot(teacher_encoded, student_encoded)
        self.assertEqual(teacher_encoded["input_ids"].device.type, "cpu")
        self.assertEqual(student_encoded["input_ids"].device.type, "cpu")

    def test_kd_mlflow_log_interval_fails_fast_above_maximum(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "cannot exceed 1000"):
                run_qwen_multi_objective_optimization(
                    QwenMultiObjectiveConfig(
                        run_id="invalid-kd-interval",
                        output_dir=Path(directory),
                        kd_mlflow_log_interval=1001,
                    )
                )
            self.assertFalse((Path(directory) / "qwen-multi-objective-report.json").exists())

    def test_primitive_kd_logs_synthetic_metrics_without_qwen_artifact_claim(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="trial-0001",
            params={"width_keep_ratio": 0.95, "width_targets": ("self_attn",), "depth_layers": (20,)},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )

        metrics = _run_primitive_kd(QwenMultiObjectiveConfig(kd_mode=KD_MODE_PRIMITIVE, kd_epochs=3), result)

        self.assertEqual(metrics["kd.enabled"], 1.0)
        self.assertEqual(metrics["kd.mode.primitive"], 1.0)
        self.assertEqual(metrics["kd.mode.qwen_teacher_student"], 0.0)
        self.assertEqual(metrics["kd.epochs"], 3.0)
        self.assertIn("kd.loss_initial", metrics)
        self.assertIn("kd.loss_final", metrics)

    def test_qwen_teacher_student_kd_saves_student_and_logs_metrics(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="trial-0001",
            params={"width_keep_ratio": 0.95, "width_targets": ("self_attn",), "depth_layers": (20,)},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._require_hf_runtime",
            return_value=(torch, TinyKDTokenizer, TinyKDModel),
        ):
            metrics = _run_qwen_teacher_student_kd(
                QwenMultiObjectiveConfig(
                    kd_mode=KD_MODE_QWEN_TEACHER_STUDENT,
                    kd_epochs=2,
                    device="cpu",
                    kd_prompts=("kd heldout prompt",),
                ),
                Path(directory),
                result,
            )

            kd_payload = json.loads((Path(directory) / "kd_metadata.json").read_text(encoding="utf-8"))
            self.assertTrue((Path(directory) / "tiny-kd-model.txt").exists())

        self.assertEqual(metrics["kd.enabled"], 1.0)
        self.assertEqual(metrics["kd.mode.qwen_teacher_student"], 1.0)
        self.assertEqual(metrics["kd.epochs"], 2.0)
        self.assertEqual(metrics["kd.optimizer.sgd"], 1.0)
        self.assertEqual(metrics["kd.teacher_student_same_device"], 1.0)
        self.assertEqual(metrics["kd.teacher_logits_transfer_count"], 0.0)
        self.assertEqual(metrics["kd.teacher_logits_transfer_latency_p95_seconds"], 0.0)
        self.assertGreater(metrics["kd.wall_clock_seconds"], 0.0)
        self.assertLessEqual(metrics["kd.started_at"], metrics["kd.finished_at"])
        self.assertEqual(kd_payload["mode"], KD_MODE_QWEN_TEACHER_STUDENT)
        self.assertEqual(kd_payload["loss_curve"], [kd_payload["loss_initial"], kd_payload["loss_final"]])
        self.assertEqual(kd_payload["kd.loss.delta"], kd_payload["kd.loss.final"] - kd_payload["kd.loss.initial"])
        self.assertEqual(kd_payload["kd_proxy_loss"], kd_payload["kd.loss.delta"])
        self.assertEqual(kd_payload["kd.wall_clock_seconds"], metrics["kd.wall_clock_seconds"])
        self.assertEqual(kd_payload["kd.started_at"], metrics["kd.started_at"])
        self.assertEqual(kd_payload["kd.finished_at"], metrics["kd.finished_at"])
        self.assertIn("started_at", kd_payload)
        self.assertIn("finished_at", kd_payload)
        self.assertEqual(kd_payload["epochs"], 2)
        self.assertEqual(kd_payload["optimizer"], KD_OPTIMIZER_SGD)
        self.assertTrue(kd_payload["teacher_student_same_device"])

    def test_qwen_kd_logits_align_to_common_sequence_length(self):
        teacher_logits = torch.randn(2, 12, 8)
        student_logits = torch.randn(2, 11, 8)
        token_mask = torch.ones(2, 12, dtype=torch.bool)

        aligned_teacher, aligned_student, aligned_mask = _align_qwen_kd_logits_and_mask(
            teacher_logits,
            student_logits,
            token_mask,
        )

        self.assertEqual(tuple(aligned_teacher.shape), (2, 11, 8))
        self.assertEqual(tuple(aligned_student.shape), (2, 11, 8))
        self.assertEqual(tuple(aligned_mask.shape), (2, 11))

    def test_qwen_kd_logits_reject_vocab_size_mismatch(self):
        with self.assertRaisesRegex(RuntimeError, "qwen_kd_vocab_size_mismatch"):
            _align_qwen_kd_logits_and_mask(
                torch.randn(2, 11, 8),
                torch.randn(2, 11, 7),
                torch.ones(2, 11, dtype=torch.bool),
            )

    def test_qwen_teacher_student_kd_rejects_single_gpu_adamw_without_override(self):
        with self.assertRaisesRegex(RuntimeError, "single_gpu_adamw"):
            _validate_kd_memory_mode(
                torch,
                QwenMultiObjectiveConfig(
                    kd_mode=KD_MODE_QWEN_TEACHER_STUDENT,
                    kd_epochs=1,
                    kd_optimizer=KD_OPTIMIZER_ADAMW,
                ),
                "cuda:0",
                "cuda:0",
            )

    def test_teacher_logit_transfer_timing_records_split_device_samples(self):
        fake_logits = FakeLogits(elements=10, element_size=4)

        moved, latency = _move_teacher_logits_to_student_device(
            types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
            fake_logits,
            "teacher-device",
            "student-device",
        )

        self.assertIs(moved, fake_logits)
        self.assertEqual(fake_logits.device, "student-device")
        self.assertFalse(fake_logits.non_blocking)
        self.assertIsNotNone(latency)
        self.assertGreaterEqual(latency, 0.0)

    def _write_reusable_baseline_source(
        self,
        source_dir: Path,
        *,
        benchmark_max_new_tokens: int = 16,
        benchmark_iterations: int = 3,
        benchmark_device: str = "cpu",
        benchmark_prompt_batch_size: int = 1,
        heldout_prompt_hash: str | None = None,
        heldout_prompt_count: int | None = None,
        benchmark_prompt_hash: str | None = None,
        benchmark_prompt_count: int | None = None,
    ) -> None:
        baseline_dir = source_dir / "baseline"
        baseline_dir.mkdir(parents=True, exist_ok=True)
        if heldout_prompt_hash is None or heldout_prompt_count is None:
            prompts = tuple(
                prompt.strip()
                for prompt in self.heldout_prompt_file.read_text(encoding="utf-8").splitlines()
                if prompt.strip()
            )
            heldout_prompt_hash = _heldout_prompt_hash(prompts)
            heldout_prompt_count = len(prompts)
        if benchmark_prompt_hash is None:
            benchmark_prompt_hash = heldout_prompt_hash
        if benchmark_prompt_count is None:
            benchmark_prompt_count = heldout_prompt_count
        metrics = {
            "baseline.tinybenchmarks.composite_score": 0.91,
            "baseline.objective.benchmark_score": 0.91,
            "baseline.latency_p95_seconds": 0.42,
            "baseline.latency_p50_seconds": 0.31,
            "baseline.tokens_per_second": 123.0,
        }
        baseline_contract = {
            "device": benchmark_device,
            "max_new_tokens": benchmark_max_new_tokens,
            "benchmark_iterations": benchmark_iterations,
            "prompt_batch_size": benchmark_prompt_batch_size,
            "requested_torch_dtype": "auto",
            "latency_semantics": "per_prompt_generation_complete",
        }
        benchmark_settings = {
            "model_id": "Qwen/Qwen2-1.5B",
            "local_files_only": True,
            "model_config_hash": "",
            "heldout_prompt_hash": heldout_prompt_hash,
            "heldout_prompt_count": heldout_prompt_count,
            "benchmark_prompt_hash": benchmark_prompt_hash,
            "benchmark_prompt_count": benchmark_prompt_count,
            "benchmark_prompt_batch_size": benchmark_prompt_batch_size,
            "tinybenchmarks_tasks": ["tinyBenchmarks"],
            "tinybenchmarks_limit": None,
            "tinybenchmarks_generation_max_tokens": None,
            "benchmark_iterations": benchmark_iterations,
            "benchmark_max_new_tokens": benchmark_max_new_tokens,
            "benchmark_torch_dtype": "auto",
            "baseline_gpu_devices": [],
            "baseline_max_parallelism": 1,
        }
        (baseline_dir / "qwen-baseline-report.json").write_text(
            json.dumps(
                {
                    "schema_version": "qwen-baseline-report-v1",
                    "metrics": metrics,
                    "model_identity": {
                        "model_id": "Qwen/Qwen2-1.5B",
                        "local_files_only": True,
                        "model_config_hash": "",
                    },
                    "benchmark_settings": benchmark_settings,
                    "baseline_benchmark_contract": baseline_contract,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        (source_dir / "qwen-multi-objective-report.json").write_text(
            json.dumps(
                {
                    "schema_version": "qwen-multi-objective-report-v1",
                    "model_id": "Qwen/Qwen2-1.5B",
                    "run_parameters": benchmark_settings,
                    "baseline_benchmark_contract": baseline_contract,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    def test_reuse_baseline_evaluation_loads_verified_source_metrics(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            self._write_reusable_baseline_source(source_dir)
            result = _reuse_baseline_evaluation(
                QwenMultiObjectiveConfig(
                    output_dir=Path(output),
                    device="cpu",
                    skip_baseline_benchmark=True,
                    baseline_reuse_source_job="source-job",
                    baseline_reuse_source_dir=source_dir,
                )
            )
            validation = json.loads(
                (Path(output) / "baseline" / "qwen-baseline-reuse-validation.json").read_text(encoding="utf-8")
            )

        self.assertEqual(result["metrics"]["baseline.tinybenchmarks.composite_score"], 0.91)
        self.assertEqual(result["metrics"]["baseline.reuse.skipped"], 1.0)
        self.assertEqual(result["baseline_benchmark_contract"]["max_new_tokens"], 16)
        self.assertEqual(result["reuse"]["verification_result"], "matched")
        self.assertEqual(result["reuse"]["source_job"], "source-job")
        self.assertEqual(validation["verification_result"], "matched")
        self.assertFalse(validation["mismatched_fields"])

    def test_reuse_baseline_evaluation_accepts_matching_heldout_prompt_metadata(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            self._write_reusable_baseline_source(source_dir)
            result = _reuse_baseline_evaluation(
                QwenMultiObjectiveConfig(
                    output_dir=Path(output),
                    device="cpu",
                    skip_baseline_benchmark=True,
                    baseline_reuse_source_dir=source_dir,
                )
            )

        self.assertEqual(result["reuse"]["verification_result"], "matched")
        self.assertIn("heldout_prompt_hash", result["reuse"]["matched_fields"])
        self.assertIn("heldout_prompt_count", result["reuse"]["matched_fields"])
        self.assertIn("benchmark_prompt_hash", result["reuse"]["matched_fields"])
        self.assertIn("benchmark_prompt_count", result["reuse"]["matched_fields"])
        self.assertIn("benchmark_prompt_batch_size", result["reuse"]["matched_fields"])
        self.assertIn("baseline_benchmark_contract.prompt_batch_size", result["reuse"]["matched_fields"])

    def test_reuse_baseline_evaluation_rejects_mismatched_heldout_prompt_metadata(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            self._write_reusable_baseline_source(
                source_dir,
                heldout_prompt_hash="different-heldout-hash",
                heldout_prompt_count=99,
            )
            with self.assertRaisesRegex(RuntimeError, "heldout_prompt_hash_mismatch"):
                _reuse_baseline_evaluation(
                    QwenMultiObjectiveConfig(
                        output_dir=Path(output),
                        device="cpu",
                        skip_baseline_benchmark=True,
                        baseline_reuse_source_dir=source_dir,
                    )
                )
            validation = json.loads(
                (Path(output) / "baseline" / "qwen-baseline-reuse-validation.json").read_text(encoding="utf-8")
            )

        self.assertEqual(validation["verification_result"], "rejected")
        self.assertTrue(
            any(reason["code"] == "heldout_prompt_hash_mismatch" for reason in validation["reasons"])
        )
        self.assertTrue(
            any(reason["code"] == "heldout_prompt_count_mismatch" for reason in validation["reasons"])
        )
        self.assertTrue(
            any(field["field"] == "heldout_prompt_hash" for field in validation["mismatched_fields"])
        )
        self.assertTrue(
            any(field["field"] == "heldout_prompt_count" for field in validation["mismatched_fields"])
        )

    def test_reuse_baseline_evaluation_rejects_mismatched_benchmark_prompt_metadata(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            self._write_reusable_baseline_source(
                source_dir,
                benchmark_prompt_hash="different-benchmark-hash",
                benchmark_prompt_count=99,
            )
            with self.assertRaisesRegex(RuntimeError, "benchmark_prompt_hash_mismatch"):
                _reuse_baseline_evaluation(
                    QwenMultiObjectiveConfig(
                        output_dir=Path(output),
                        device="cpu",
                        skip_baseline_benchmark=True,
                        baseline_reuse_source_dir=source_dir,
                    )
                )
            validation = json.loads(
                (Path(output) / "baseline" / "qwen-baseline-reuse-validation.json").read_text(encoding="utf-8")
            )

        self.assertEqual(validation["verification_result"], "rejected")
        self.assertTrue(
            any(reason["code"] == "benchmark_prompt_hash_mismatch" for reason in validation["reasons"])
        )
        self.assertTrue(
            any(reason["code"] == "benchmark_prompt_count_mismatch" for reason in validation["reasons"])
        )
        self.assertTrue(
            any(field["field"] == "benchmark_prompt_hash" for field in validation["mismatched_fields"])
        )
        self.assertTrue(
            any(field["field"] == "benchmark_prompt_count" for field in validation["mismatched_fields"])
        )

    def test_reuse_baseline_evaluation_rejects_mismatched_benchmark_prompt_batch_size(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            self._write_reusable_baseline_source(source_dir, benchmark_prompt_batch_size=2)
            with self.assertRaisesRegex(RuntimeError, "benchmark_prompt_batch_size_mismatch"):
                _reuse_baseline_evaluation(
                    QwenMultiObjectiveConfig(
                        output_dir=Path(output),
                        device="cpu",
                        skip_baseline_benchmark=True,
                        baseline_reuse_source_dir=source_dir,
                        benchmark_prompt_batch_size=1,
                    )
                )
            validation = json.loads(
                (Path(output) / "baseline" / "qwen-baseline-reuse-validation.json").read_text(encoding="utf-8")
            )

        self.assertEqual(validation["verification_result"], "rejected")
        self.assertTrue(
            any(reason["code"] == "benchmark_prompt_batch_size_mismatch" for reason in validation["reasons"])
        )
        self.assertTrue(
            any(field["field"] == "benchmark_prompt_batch_size" for field in validation["mismatched_fields"])
        )
        self.assertTrue(
            any(field["field"] == "baseline_benchmark_contract.prompt_batch_size" for field in validation["mismatched_fields"])
        )

    def test_reuse_baseline_evaluation_fails_with_descriptive_reason_on_mismatch(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            self._write_reusable_baseline_source(source_dir, benchmark_max_new_tokens=16)
            with self.assertRaisesRegex(RuntimeError, "benchmark_max_tokens_mismatch.*64.*16.*token budget"):
                _reuse_baseline_evaluation(
                    QwenMultiObjectiveConfig(
                        output_dir=Path(output),
                        device="cpu",
                        benchmark_max_new_tokens=64,
                        skip_baseline_benchmark=True,
                        baseline_reuse_source_dir=source_dir,
                    )
                )
            validation = json.loads(
                (Path(output) / "baseline" / "qwen-baseline-reuse-validation.json").read_text(encoding="utf-8")
            )

        self.assertEqual(validation["verification_result"], "rejected")
        self.assertTrue(
            any(reason["code"] == "benchmark_max_tokens_mismatch" for reason in validation["reasons"])
        )
        self.assertTrue(validation["mismatched_fields"])

    def test_reuse_baseline_evaluation_rejects_different_benchmark_device(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            self._write_reusable_baseline_source(source_dir, benchmark_device="cpu")
            with self.assertRaisesRegex(RuntimeError, "device_mismatch.*cuda.*cpu"):
                _reuse_baseline_evaluation(
                    QwenMultiObjectiveConfig(
                        output_dir=Path(output),
                        device="cuda",
                        skip_baseline_benchmark=True,
                        baseline_reuse_source_dir=source_dir,
                    )
                )
            validation = json.loads(
                (Path(output) / "baseline" / "qwen-baseline-reuse-validation.json").read_text(encoding="utf-8")
            )

        self.assertEqual(validation["verification_result"], "rejected")
        self.assertTrue(
            any(reason["code"] == "device_mismatch" for reason in validation["reasons"])
        )
        self.assertTrue(
            any(field["field"] == "baseline_benchmark_contract.device" for field in validation["mismatched_fields"])
        )

    def test_reuse_baseline_evaluation_fails_with_descriptive_reason_when_source_report_missing(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            with self.assertRaisesRegex(RuntimeError, "source_report_missing.*qwen-baseline-report.json"):
                _reuse_baseline_evaluation(
                    QwenMultiObjectiveConfig(
                        output_dir=Path(output),
                        device="cpu",
                        skip_baseline_benchmark=True,
                        baseline_reuse_source_dir=source_dir,
                    )
                )
            validation = json.loads(
                (Path(output) / "baseline" / "qwen-baseline-reuse-validation.json").read_text(encoding="utf-8")
            )

        self.assertEqual(validation["verification_result"], "rejected")
        self.assertTrue(any(reason["code"] == "source_report_missing" for reason in validation["reasons"]))

    def test_reuse_baseline_evaluation_warn_policy_still_fails_when_source_report_missing(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            with self.assertRaisesRegex(RuntimeError, "source_report_missing.*qwen-baseline-report.json"):
                _reuse_baseline_evaluation(
                    QwenMultiObjectiveConfig(
                        output_dir=Path(output),
                        device="cpu",
                        skip_baseline_benchmark=True,
                        baseline_reuse_source_dir=source_dir,
                        baseline_reuse_mismatch_policy="warn",
                    )
                )

    def test_reuse_baseline_evaluation_fails_with_descriptive_reason_when_metrics_missing(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            self._write_reusable_baseline_source(source_dir)
            baseline_report = source_dir / "baseline" / "qwen-baseline-report.json"
            payload = json.loads(baseline_report.read_text(encoding="utf-8"))
            payload["metrics"] = {}
            baseline_report.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "source_baseline_metrics_missing.*baseline metrics"):
                _reuse_baseline_evaluation(
                    QwenMultiObjectiveConfig(
                        output_dir=Path(output),
                        device="cpu",
                        skip_baseline_benchmark=True,
                        baseline_reuse_source_dir=source_dir,
                    )
                )
            validation = json.loads(
                (Path(output) / "baseline" / "qwen-baseline-reuse-validation.json").read_text(encoding="utf-8")
            )

        self.assertEqual(validation["verification_result"], "rejected")
        self.assertTrue(
            any(reason["code"] == "source_baseline_metrics_missing" for reason in validation["reasons"])
        )

    def test_reuse_baseline_evaluation_warn_policy_still_fails_when_metrics_missing(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            self._write_reusable_baseline_source(source_dir)
            baseline_report = source_dir / "baseline" / "qwen-baseline-report.json"
            payload = json.loads(baseline_report.read_text(encoding="utf-8"))
            payload["metrics"] = {}
            baseline_report.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "source_baseline_metrics_missing.*baseline metrics"):
                _reuse_baseline_evaluation(
                    QwenMultiObjectiveConfig(
                        output_dir=Path(output),
                        device="cpu",
                        skip_baseline_benchmark=True,
                        baseline_reuse_source_dir=source_dir,
                        baseline_reuse_mismatch_policy="warn",
                    )
                )

    def test_reuse_baseline_evaluation_warn_policy_records_mismatch_and_continues(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as output:
            source_dir = Path(source)
            self._write_reusable_baseline_source(source_dir, benchmark_iterations=3)
            result = _reuse_baseline_evaluation(
                QwenMultiObjectiveConfig(
                    output_dir=Path(output),
                    device="cpu",
                    benchmark_iterations=5,
                    skip_baseline_benchmark=True,
                    baseline_reuse_source_dir=source_dir,
                    baseline_reuse_mismatch_policy="warn",
                )
            )

        self.assertEqual(result["reuse"]["verification_result"], "warning")
        self.assertEqual(result["metrics"]["baseline.reuse.warning"], 1.0)
        self.assertGreater(result["metrics"]["baseline.reuse.mismatch_count"], 0.0)

    def test_reuse_baseline_evaluation_rejects_warning_source_under_strict_policy(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as warning_output, tempfile.TemporaryDirectory() as strict_output:
            source_dir = Path(source)
            warning_dir = Path(warning_output)
            self._write_reusable_baseline_source(source_dir, benchmark_iterations=3)
            _reuse_baseline_evaluation(
                QwenMultiObjectiveConfig(
                    output_dir=warning_dir,
                    device="cpu",
                    benchmark_iterations=5,
                    skip_baseline_benchmark=True,
                    baseline_reuse_source_dir=source_dir,
                    baseline_reuse_mismatch_policy="warn",
                )
            )

            with self.assertRaisesRegex(RuntimeError, "source_baseline_reuse_warning"):
                _reuse_baseline_evaluation(
                    QwenMultiObjectiveConfig(
                        output_dir=Path(strict_output),
                        device="cpu",
                        benchmark_iterations=5,
                        skip_baseline_benchmark=True,
                        baseline_reuse_source_dir=warning_dir,
                    )
                )
            validation = json.loads(
                (Path(strict_output) / "baseline" / "qwen-baseline-reuse-validation.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(validation["verification_result"], "rejected")
        self.assertTrue(any(reason["code"] == "source_baseline_reuse_warning" for reason in validation["reasons"]))

    def test_reuse_baseline_evaluation_propagates_warning_source_under_warn_policy(self):
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as warning_output, tempfile.TemporaryDirectory() as next_output:
            source_dir = Path(source)
            warning_dir = Path(warning_output)
            self._write_reusable_baseline_source(source_dir, benchmark_iterations=3)
            _reuse_baseline_evaluation(
                QwenMultiObjectiveConfig(
                    output_dir=warning_dir,
                    device="cpu",
                    benchmark_iterations=5,
                    skip_baseline_benchmark=True,
                    baseline_reuse_source_dir=source_dir,
                    baseline_reuse_mismatch_policy="warn",
                )
            )
            result = _reuse_baseline_evaluation(
                QwenMultiObjectiveConfig(
                    output_dir=Path(next_output),
                    device="cpu",
                    benchmark_iterations=5,
                    skip_baseline_benchmark=True,
                    baseline_reuse_source_dir=warning_dir,
                    baseline_reuse_mismatch_policy="warn",
                )
            )

        self.assertEqual(result["reuse"]["verification_result"], "warning")
        self.assertTrue(any(reason["code"] == "source_baseline_reuse_warning" for reason in result["reuse"]["reasons"]))

    def test_cli_accepts_baseline_reuse_settings_from_environment_and_args(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_SKIP_BASELINE_BENCHMARK": "1",
                "SLM_QWEN_BASELINE_REUSE_SOURCE_JOB": "source-env",
                "SLM_QWEN_BASELINE_REUSE_SOURCE_DIR": "/tmp/source-env",
                "SLM_QWEN_BASELINE_REUSE_MISMATCH_POLICY": "warn",
            },
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "baseline-reuse-env", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertTrue(config.skip_baseline_benchmark)
        self.assertEqual(config.baseline_reuse_source_job, "source-env")
        self.assertEqual(config.baseline_reuse_source_dir, Path("/tmp/source-env"))
        self.assertEqual(config.baseline_reuse_mismatch_policy, "warn")

        with mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(
                [
                    "--run-id",
                    "baseline-reuse-cli",
                    "--deterministic-smoke",
                    "--skip-baseline-benchmark",
                    "--baseline-reuse-source-job",
                    "source-cli",
                    "--baseline-reuse-source-dir",
                    "/tmp/source-cli",
                    "--baseline-reuse-mismatch-policy",
                    "fail",
                ]
            )

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertTrue(config.skip_baseline_benchmark)
        self.assertEqual(config.baseline_reuse_source_job, "source-cli")
        self.assertEqual(config.baseline_reuse_source_dir, Path("/tmp/source-cli"))
        self.assertEqual(config.baseline_reuse_mismatch_policy, "fail")

    def test_cli_latency_calibration_can_be_disabled_and_count_configured(self):
        with mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(
                [
                    "--run-id",
                    "calibration",
                    "--job-name",
                    "calibration-job",
                    "--deterministic-smoke",
                    "--disable-latency-calibration",
                    "--latency-calibration-count",
                    "5",
                    "--min-free-disk-gb",
                    "12.5",
                ]
            )

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertFalse(config.latency_calibration_enabled)
        self.assertEqual(config.latency_calibration_count, 5)
        self.assertEqual(config.latency_calibration_pct_gap_threshold, 2.0)
        self.assertEqual(config.min_free_disk_gb, 12.5)
        self.assertEqual(config.job_name, "calibration-job")

    def test_cli_latency_calibration_thresholds_use_env_and_arg(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD": "3.5",
                "SLM_QWEN_LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE": "0.7",
                "SLM_QWEN_LATENCY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE": "0.8",
                "SLM_QWEN_LATENCY_CALIBRATION_MIN_R_SQUARED": "0.4",
                "SLM_QWEN_ENABLE_DEPLOYMENT_CONFIRMED_FINALIST_RANKING": "1",
            },
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization"
        ) as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "calibration-env", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.latency_calibration_pct_gap_threshold, 3.5)
        self.assertEqual(config.latency_calibration_min_relative_gap_aligned_rate, 0.7)
        self.assertEqual(config.latency_calibration_min_directional_agreement_rate, 0.8)
        self.assertEqual(config.latency_calibration_min_r_squared, 0.4)
        self.assertTrue(config.deployment_confirmed_finalist_ranking_enabled)

        with mock.patch.dict("os.environ", {"SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD": "3.5"}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization"
        ) as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(
                [
                    "--run-id",
                    "calibration-arg",
                    "--deterministic-smoke",
                    "--latency-calibration-pct-gap-threshold",
                    "1.25",
                    "--latency-calibration-min-relative-gap-aligned-rate",
                    "0.55",
                    "--latency-calibration-min-directional-agreement-rate",
                    "0.65",
                    "--latency-calibration-min-r-squared",
                    "0.3",
                    "--enable-deployment-confirmed-finalist-ranking",
                ]
            )

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.latency_calibration_pct_gap_threshold, 1.25)
        self.assertEqual(config.latency_calibration_min_relative_gap_aligned_rate, 0.55)
        self.assertEqual(config.latency_calibration_min_directional_agreement_rate, 0.65)
        self.assertEqual(config.latency_calibration_min_r_squared, 0.3)
        self.assertTrue(config.deployment_confirmed_finalist_ranking_enabled)

    def test_config_defaults_populate_tinybenchmarks_prompt_split_env(self):
        env = {
            "SLM_QWEN_PROMPT_SOURCE": "tinybenchmarks",
            "SLM_QWEN_TINYBENCHMARK_SPLIT_DATASETS": "mmlu,winogrande,gsm8k",
            "SLM_QWEN_TINYBENCHMARK_SPLIT_DATASET_WEIGHTS": "mmlu=0.4,winogrande=0.3,gsm8k=0.3",
            "SLM_QWEN_TINYBENCHMARK_SPLIT_RATIOS": "quality_proxy=0.2,kd=0.3,benchmark=0.5",
        }
        with mock.patch.dict("os.environ", env):
            config = QwenMultiObjectiveConfig()

        self.assertEqual(config.prompt_source, "tinybenchmarks")
        self.assertEqual(config.tinybenchmarks_split_datasets, ("mmlu", "winogrande", "gsm8k"))
        self.assertEqual(
            config.tinybenchmarks_split_dataset_weights,
            {"mmlu": 0.4, "winogrande": 0.3, "gsm8k": 0.3},
        )
        self.assertEqual(
            config.tinybenchmarks_split_ratios,
            {"quality_proxy": 0.2, "kd": 0.3, "benchmark": 0.5},
        )

    def test_optimizer_exit_code_allows_expected_quality_gate_rejections(self):
        report = self._report_for_exit_code(
            completed_count=1,
            failed_trials=(
                QwenMultiObjectiveTrialResult(
                    trial_number=1,
                    candidate_id="reject",
                    params={},
                    benchmark_score=0.0,
                    latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
                    state="FAIL",
                    pareto_candidate=False,
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                    failure_details={"classification": "quality_gate_rejection", "category": "quality_gate"},
                ),
            ),
        )

        decision = _optimizer_exit_decision(report)
        self.assertEqual(decision.exit_code, 0)
        self.assertEqual(decision.reason, "completed_with_classified_candidate_failures")
        self.assertEqual(decision.classified_failure_count, 1)
        self.assertEqual(decision.unclassified_failure_count, 0)
        self.assertEqual(_optimizer_exit_code(report), 0)

    def test_optimizer_exit_code_contract_for_completed_and_strict_failure_modes(self):
        quality_gate_only = self._report_for_exit_code(
            completed_count=0,
            failed_trials=(
                QwenMultiObjectiveTrialResult(
                    trial_number=1,
                    candidate_id="reject",
                    params={},
                    benchmark_score=0.0,
                    latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
                    state="FAIL",
                    pareto_candidate=False,
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                    failure_details={"classification": "quality_gate_rejection", "category": "quality_gate"},
                ),
            ),
        )
        classified_runtime_failure = self._report_for_exit_code(
            completed_count=1,
            failed_trials=(
                QwenMultiObjectiveTrialResult(
                    trial_number=2,
                    candidate_id="runtime",
                    params={},
                    benchmark_score=0.0,
                    latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
                    state="FAIL",
                    pareto_candidate=False,
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                    failure_details={"classification": "pruning_runtime_exception", "category": "pruning_runtime"},
                ),
            ),
        )
        strict_runtime_failure = self._report_for_exit_code(
            completed_count=1,
            fail_hard_on_candidate_failures=True,
            failed_trials=(
                QwenMultiObjectiveTrialResult(
                    trial_number=2,
                    candidate_id="runtime",
                    params={},
                    benchmark_score=0.0,
                    latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
                    state="FAIL",
                    pareto_candidate=False,
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                    failure_details={"classification": "pruning_runtime_exception", "category": "pruning_runtime"},
                ),
            ),
        )
        unclassified_failure = self._report_for_exit_code(
            completed_count=1,
            failed_trials=(
                QwenMultiObjectiveTrialResult(
                    trial_number=3,
                    candidate_id="unknown",
                    params={},
                    benchmark_score=0.0,
                    latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
                    state="FAIL",
                    pareto_candidate=False,
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                    failure_details={},
                ),
            ),
        )
        failure_modes_only = self._report_for_exit_code(
            completed_count=1,
            failed_trials=(
                QwenMultiObjectiveTrialResult(
                    trial_number=4,
                    candidate_id="failure-mode-only",
                    params={},
                    benchmark_score=0.0,
                    latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
                    state="FAIL",
                    pareto_candidate=False,
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                    failure_modes=("benchmark_failed",),
                    failure_details={},
                ),
            ),
        )
        non_success_stop = self._report_for_exit_code(
            completed_count=1,
            stop_reason="fatal_runtime_error",
            failed_trials=(),
        )

        self.assertEqual(_optimizer_exit_code(quality_gate_only), 1)
        self.assertEqual(_optimizer_exit_decision(quality_gate_only).reason, "no_completed_candidates")
        self.assertEqual(_optimizer_exit_code(classified_runtime_failure), 0)
        self.assertEqual(
            _optimizer_exit_decision(classified_runtime_failure).reason,
            "completed_with_classified_candidate_failures",
        )
        self.assertEqual(_optimizer_exit_code(strict_runtime_failure), 1)
        self.assertEqual(_optimizer_exit_decision(strict_runtime_failure).reason, "fail_hard_candidate_failures")
        self.assertEqual(_optimizer_exit_code(unclassified_failure), 1)
        self.assertEqual(_optimizer_exit_decision(unclassified_failure).reason, "unclassified_candidate_failures")
        self.assertEqual(_optimizer_exit_code(failure_modes_only), 0)
        self.assertEqual(
            _optimizer_exit_decision(failure_modes_only).reason,
            "completed_with_classified_candidate_failures",
        )
        self.assertEqual(_optimizer_exit_code(non_success_stop), 1)
        self.assertEqual(_optimizer_exit_decision(non_success_stop).reason, "non_success_stop_reason")

    def test_optimizer_exit_code_fails_benchmark_equivalence_mismatch(self):
        baseline_contract = {
            "prompt_hash": "baseline",
            "prompt_count": 2,
            "max_new_tokens": 64,
            "warmup_iterations": 1,
            "benchmark_iterations": 10,
            "requested_torch_dtype": "auto",
            "resolved_torch_dtype": "float16",
            "device": "cuda",
            "tokenizer_padding_side": "left",
            "generation_kwargs": {"pad_token_id": 151643},
            "latency_semantics": "generation_complete",
        }
        candidate_contract = {**baseline_contract, "prompt_hash": "candidate"}
        trial = QwenMultiObjectiveTrialResult(
            trial_number=7,
            candidate_id="mismatched-benchmark",
            params={},
            benchmark_score=1.0,
            latency_p95_seconds=0.25,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            metrics={"deployment.latency_p95_seconds": 0.25},
            benchmark_contract=candidate_contract,
        )
        report = replace(
            self._report_for_exit_code(completed_count=0, failed_trials=()),
            trial_count=1,
            completed_count=1,
            unique_candidate_count=1,
            baseline_benchmark_contract=baseline_contract,
            trials=(trial,),
        )

        summary = _benchmark_equivalence_summary(report)

        self.assertFalse(summary["equivalent"])
        self.assertEqual(summary["mismatch_count"], 1)
        self.assertEqual(_optimizer_exit_code(report), 1)
        self.assertEqual(_optimizer_exit_decision(report).reason, "benchmark_equivalence_failed")

    def test_optimizer_exit_code_skips_benchmark_equivalence_when_baseline_disabled(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=8,
            candidate_id="no-baseline-benchmark",
            params={},
            benchmark_score=1.0,
            latency_p95_seconds=0.25,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            metrics={"deployment.latency_p95_seconds": 0.25},
        )
        report = replace(
            self._report_for_exit_code(completed_count=0, failed_trials=()),
            trial_count=1,
            completed_count=1,
            unique_candidate_count=1,
            baseline_enabled=False,
            baseline_benchmark_contract={},
            trials=(trial,),
        )

        summary = _benchmark_equivalence_summary(report)

        self.assertTrue(summary["equivalent"])
        self.assertTrue(summary["skipped"])
        self.assertEqual(summary["skip_reason"], "baseline_disabled")
        self.assertEqual(summary["checked_candidate_count"], 0)
        self.assertEqual(_optimizer_exit_code(report), 0)
        self.assertEqual(_optimizer_exit_decision(report).reason, "completed_without_candidate_failures")

    def test_benchmark_gpu_devices_parse_and_parallelism(self):
        self.assertEqual(_parse_benchmark_gpu_devices("1, 2,GPU-abc:def"), ("1", "2", "GPU-abc:def"))
        self.assertEqual(_parse_benchmark_gpu_devices(""), ())
        with self.assertRaises(ValueError):
            _parse_benchmark_gpu_devices("1,1")
        with self.assertRaises(ValueError):
            _parse_benchmark_gpu_devices("1;rm")

        config = QwenMultiObjectiveConfig(benchmark_gpu_devices=("1", "2"), benchmark_max_parallelism=4)
        self.assertEqual(_effective_benchmark_parallelism(config, 3), 2)
        self.assertEqual(_effective_benchmark_parallelism(config, 1), 1)
        self.assertEqual(_effective_benchmark_parallelism(QwenMultiObjectiveConfig(), 3), 1)

    def test_kd_gpu_devices_parse_and_materialization_parallelism(self):
        self.assertEqual(_parse_kd_gpu_devices("0, 1,GPU-abc:def"), ("0", "1", "GPU-abc:def"))
        self.assertEqual(_parse_kd_gpu_devices(""), ())
        with self.assertRaises(ValueError):
            _parse_kd_gpu_devices("0,0")
        with self.assertRaises(ValueError):
            _parse_kd_gpu_devices("0;rm")

        config = QwenMultiObjectiveConfig(finalist_materialization_parallelism=4)
        self.assertEqual(_effective_finalist_materialization_parallelism(config, 3), 3)
        self.assertEqual(_effective_finalist_materialization_parallelism(config, 1), 1)
        self.assertEqual(_effective_finalist_materialization_parallelism(config, 0), 0)
        with self.assertRaises(ValueError):
            _validate_config(QwenMultiObjectiveConfig(finalist_materialization_parallelism=0))

    def test_baseline_gpu_devices_parse_parallelism_and_task_batches(self):
        self.assertEqual(_parse_baseline_gpu_devices("0, 1,GPU-abc:def"), ("0", "1", "GPU-abc:def"))
        self.assertEqual(_parse_baseline_gpu_devices(""), ())
        with self.assertRaises(ValueError):
            _parse_baseline_gpu_devices("0,0")

        config = QwenMultiObjectiveConfig(baseline_gpu_devices=("0", "1"), baseline_max_parallelism=4)
        self.assertEqual(_effective_baseline_parallelism(config), 2)
        self.assertEqual(_effective_baseline_parallelism(QwenMultiObjectiveConfig()), 1)
        self.assertTrue(_use_parallel_baseline(config, run_tinybenchmarks))
        self.assertFalse(_use_parallel_baseline(config, lambda _config: None))
        self.assertEqual(_baseline_worker_task_batches(("a", "b", "c"), 2), (("a", "c"), ("b",)))
        self.assertEqual(_baseline_worker_task_batches(("tinyBenchmarks",), 2), (("tinyBenchmarks",), ("tinyBenchmarks",)))

    def test_benchmark_prompt_shards_split_prompts_once_and_replicate_when_requested(self):
        prompts = ("p0", "p1", "p2", "p3", "p4")
        split = _benchmark_prompt_shards(prompts, worker_count=2, mode=BENCHMARK_DATA_SHARDING_SPLIT)
        self.assertEqual(tuple(split[0]["prompt_indexes"]), (0, 2, 4))
        self.assertEqual(tuple(split[1]["prompt_indexes"]), (1, 3))
        self.assertEqual(tuple(split[0]["prompts"]), ("p0", "p2", "p4"))
        self.assertEqual(tuple(split[1]["prompts"]), ("p1", "p3"))
        self.assertEqual(sorted(index for shard in split for index in shard["prompt_indexes"]), [0, 1, 2, 3, 4])
        self.assertEqual(split[0]["full_prompt_hash"], split[1]["full_prompt_hash"])

        replicated = _benchmark_prompt_shards(prompts, worker_count=2, mode=BENCHMARK_DATA_SHARDING_REPLICATE)
        self.assertEqual(tuple(replicated[0]["prompt_indexes"]), (0, 1, 2, 3, 4))
        self.assertEqual(tuple(replicated[1]["prompt_indexes"]), (0, 1, 2, 3, 4))

    def test_parallel_baseline_metrics_merge_sharded_benchmark_results_from_raw_samples(self):
        full_hash = _heldout_prompt_hash(("p0", "p1", "p2"))
        shard0 = _benchmark_result_for_merge(
            candidate_id="baseline",
            device="cuda:0",
            prompt_indexes=(0, 2),
            full_prompt_hash=full_hash,
            latency_samples=(0.10, 0.20),
            generated_tokens=30,
            measured_latency=0.30,
            shard_index=0,
            shard_count=2,
            prompt_batch_count=2,
            peak_memory=1000.0,
        )
        shard1 = _benchmark_result_for_merge(
            candidate_id="baseline",
            device="cuda:1",
            prompt_indexes=(1,),
            full_prompt_hash=full_hash,
            latency_samples=(0.30,),
            generated_tokens=30,
            measured_latency=0.30,
            shard_index=1,
            shard_count=2,
            prompt_batch_count=1,
            peak_memory=1200.0,
        )
        merged = _merge_parallel_baseline_metrics(
            (
                ("0", {"tinybenchmarks.composite_score": 0.9, "baseline_worker.task_coverage_count": 1.0}, shard0),
                ("1", {"tinybenchmarks.composite_score": 0.9, "baseline_worker.task_coverage_count": 1.0}, shard1),
            )
        )

        self.assertEqual(merged["baseline.benchmark_data_sharding_effective"], 1.0)
        self.assertEqual(merged["baseline.benchmark_shard_count"], 2.0)
        self.assertAlmostEqual(merged["baseline.latency_p50_seconds"], 0.2)
        self.assertAlmostEqual(merged["baseline.latency_p95_seconds"], 0.29)
        self.assertAlmostEqual(merged["baseline.tokens_per_second"], 100.0)
        self.assertEqual(merged["baseline.benchmark_prompt_count"], 3.0)
        self.assertEqual(merged["baseline.benchmark_prompt_batch_count"], 3.0)
        self.assertEqual(merged["baseline.gpu_memory_peak_mb"], 1200.0)

    def test_parallel_baseline_quality_metrics_remain_weighted_when_benchmark_data_is_sharded(self):
        full_hash = _heldout_prompt_hash(("p0", "p1", "p2", "p3"))
        shard0 = _benchmark_result_for_merge(
            candidate_id="baseline",
            device="cuda:0",
            prompt_indexes=(0, 2),
            full_prompt_hash=full_hash,
            latency_samples=(0.10, 0.50),
            generated_tokens=40,
            measured_latency=0.60,
            shard_index=0,
            shard_count=2,
            prompt_batch_count=2,
            peak_memory=900.0,
        )
        shard1 = _benchmark_result_for_merge(
            candidate_id="baseline",
            device="cuda:1",
            prompt_indexes=(1, 3),
            full_prompt_hash=full_hash,
            latency_samples=(0.20, 0.30),
            generated_tokens=60,
            measured_latency=0.50,
            shard_index=1,
            shard_count=2,
            prompt_batch_count=2,
            peak_memory=1300.0,
        )
        merged = _merge_parallel_baseline_metrics(
            (
                (
                    "0",
                    {
                        "tinybenchmarks.composite_score": 0.75,
                        "objective.benchmark_score": 0.75,
                        "baseline_worker.task_coverage_count": 3.0,
                    },
                    shard0,
                ),
                (
                    "1",
                    {
                        "tinybenchmarks.composite_score": 0.95,
                        "objective.benchmark_score": 0.95,
                        "baseline_worker.task_coverage_count": 1.0,
                    },
                    shard1,
                ),
            )
        )

        self.assertAlmostEqual(merged["baseline.tinybenchmarks.composite_score"], 0.80)
        self.assertAlmostEqual(merged["baseline.objective.benchmark_score"], 0.80)
        self.assertAlmostEqual(merged["baseline.tokens_per_second"], 100.0 / 1.10, delta=1e-6)
        self.assertEqual(merged["baseline.benchmark_prompt_count"], 4.0)
        self.assertEqual(merged["baseline.benchmark_data_sharding_effective"], 1.0)

    def test_deployment_metrics_preserve_sharded_merge_for_finalist_and_deferred_paths(self):
        full_hash = _heldout_prompt_hash(("p0", "p1", "p2"))
        shard0 = _benchmark_result_for_merge(
            candidate_id="trial-0001",
            device="cuda:0",
            prompt_indexes=(0, 2),
            full_prompt_hash=full_hash,
            latency_samples=(0.10, 0.30),
            generated_tokens=50,
            measured_latency=0.40,
            shard_index=0,
            shard_count=2,
            prompt_batch_count=2,
            peak_memory=1000.0,
        )
        shard1 = _benchmark_result_for_merge(
            candidate_id="trial-0001",
            device="cuda:1",
            prompt_indexes=(1,),
            full_prompt_hash=full_hash,
            latency_samples=(0.20,),
            generated_tokens=25,
            measured_latency=0.20,
            shard_index=1,
            shard_count=2,
            prompt_batch_count=1,
            peak_memory=1500.0,
        )
        merged_benchmark = merge_sharded_benchmark_results((shard0, shard1))
        metrics = _deployment_benchmark_metrics(merged_benchmark)

        self.assertEqual(metrics["deployment.benchmark_data_sharding_effective"], 1.0)
        self.assertEqual(metrics["deployment.benchmark_shard_count"], 2.0)
        self.assertAlmostEqual(metrics["deployment.latency_p50_seconds"], 0.20)
        self.assertAlmostEqual(metrics["deployment.latency_p95_seconds"], 0.29)
        self.assertAlmostEqual(metrics["deployment.tokens_per_second"], 125.0)
        self.assertEqual(metrics["benchmark.prompt_batch_count"], 3.0)
        self.assertEqual(metrics["benchmark.max_prompt_tokens"], 8.0)
        self.assertEqual(metrics["benchmark.gpu_memory_peak_mb"], 1500.0)

    def test_parallel_baseline_metrics_preserve_gpu_metrics_and_aggregate_latency(self):
        merged = _merge_parallel_baseline_metrics(
            (
                (
                    "0",
                    {
                        "tinybenchmarks.composite_score": 0.9,
                        "objective.benchmark_score": 0.9,
                        "baseline_worker.task_coverage_count": 1.0,
                        "latency_p50_seconds": 0.08,
                        "latency_p95_seconds": 0.1,
                        "tokens_per_second": 100.0,
                        "load_time_seconds": 2.0,
                        "gpu_memory_peak_mb": 1000.0,
                    },
                ),
                (
                    "1",
                    {
                        "tinybenchmarks.composite_score": 0.94,
                        "objective.benchmark_score": 0.94,
                        "baseline_worker.task_coverage_count": 1.0,
                        "latency_p50_seconds": 0.09,
                        "latency_p95_seconds": 0.11,
                        "tokens_per_second": 110.0,
                        "load_time_seconds": 2.2,
                        "gpu_memory_peak_mb": 1200.0,
                    },
                ),
            )
        )

        self.assertEqual(merged["baseline.parallel_enabled"], 1.0)
        self.assertEqual(merged["baseline.parallel_worker_count"], 2.0)
        self.assertEqual(merged["baseline.gpu.0.tinybenchmarks.composite_score"], 0.9)
        self.assertEqual(merged["baseline.gpu.1.latency_p95_seconds"], 0.11)
        self.assertEqual(merged["baseline.tinybenchmarks.composite_score"], 0.92)
        self.assertEqual(merged["baseline.objective.benchmark_score"], 0.92)
        self.assertEqual(merged["baseline.gpu.latency_p95_spread_warning"], 0.0)
        self.assertAlmostEqual(merged["baseline.latency_p95_seconds"], 0.105)
        self.assertEqual(merged["baseline.gpu_memory_peak_mb"], 1200.0)

        warning = _merge_parallel_baseline_metrics(
            (
                ("0", {"latency_p95_seconds": 0.1}),
                ("1", {"latency_p95_seconds": 0.14}),
            )
        )
        self.assertEqual(warning["baseline.gpu.latency_p95_spread_warning"], 1.0)
        self.assertEqual(warning["baseline.latency_p95_seconds"], 0.14)

    def test_parallel_baseline_composite_score_is_weighted_by_task_coverage(self):
        merged = _merge_parallel_baseline_metrics(
            (
                (
                    "0",
                    {
                        "tinybenchmarks.composite_score": 0.8,
                        "objective.benchmark_score": 0.8,
                        "baseline_worker.task_coverage_count": 2.0,
                    },
                ),
                (
                    "1",
                    {
                        "tinybenchmarks.composite_score": 1.0,
                        "objective.benchmark_score": 1.0,
                        "baseline_worker.task_coverage_count": 1.0,
                    },
                ),
            )
        )

        self.assertEqual(merged["baseline.gpu.0.baseline_worker.task_coverage_count"], 2.0)
        self.assertEqual(merged["baseline.gpu.1.baseline_worker.task_coverage_count"], 1.0)
        self.assertEqual(merged["baseline.tinybenchmarks.composite_score"], 0.866667)
        self.assertEqual(merged["baseline.objective.benchmark_score"], 0.866667)

    def test_search_gpu_devices_parse_and_parallelism(self):
        self.assertEqual(_parse_search_gpu_devices("0, 1,GPU-abc:def"), ("0", "1", "GPU-abc:def"))
        self.assertEqual(_parse_search_gpu_devices(""), ())
        with self.assertRaises(ValueError):
            _parse_search_gpu_devices("0,0")

        config = QwenMultiObjectiveConfig(search_gpu_devices=("0", "1"), search_parallelism=4)
        self.assertEqual(_effective_search_parallelism(config, 10), 2)
        self.assertEqual(_effective_search_parallelism(config, 1), 1)
        self.assertEqual(_effective_search_parallelism(QwenMultiObjectiveConfig(), 10), 1)
        dense_config = QwenMultiObjectiveConfig(
            search_gpu_devices=("0", "1"),
            search_parallelism=4,
            search_workers_per_gpu=2,
        )
        self.assertEqual(_search_worker_gpu_assignments(dense_config, 10), ("0", "1", "0", "1"))
        self.assertEqual(_effective_search_parallelism(dense_config, 10), 4)
        self.assertEqual(_effective_search_parallelism(dense_config, 3), 3)
        aggressive_density_config = QwenMultiObjectiveConfig(
            search_gpu_devices=("0", "1"),
            search_parallelism=8,
            search_workers_per_gpu=4,
        )
        self.assertEqual(
            _search_worker_gpu_assignments(aggressive_density_config, 10),
            ("0", "1", "0", "1", "0", "1", "0", "1"),
        )
        self.assertEqual(_effective_search_parallelism(aggressive_density_config, 10), 8)
        partial_density_config = QwenMultiObjectiveConfig(
            search_gpu_devices=("0", "1"),
            search_parallelism=2,
            search_workers_per_gpu=2,
        )
        self.assertEqual(_search_worker_gpu_assignments(partial_density_config, 10), ("0", "1"))
        self.assertTrue(_use_parallel_search(config, run_tinybenchmarks))
        self.assertFalse(_use_parallel_search(config, lambda _config: None))

    def test_parallel_benchmarking_allowed_after_split_kd(self):
        config = QwenMultiObjectiveConfig(
            search_gpu_devices=(),
            search_parallelism=1,
            benchmark_gpu_devices=("0", "1"),
            benchmark_max_parallelism=2,
            kd_mode=KD_MODE_QWEN_TEACHER_STUDENT,
            kd_device_strategy=KD_DEVICE_STRATEGY_SPLIT,
            kd_teacher_device="cuda:0",
            kd_student_device="cuda:1",
            benchmark_data_sharding_mode=BENCHMARK_DATA_SHARDING_REPLICATE,
        )

        self.assertTrue(_use_parallel_benchmarking(config, run_tinybenchmarks, 2))

    def test_split_benchmark_data_mode_uses_sharded_path_not_candidate_parallel_queue(self):
        config = QwenMultiObjectiveConfig(
            benchmark_gpu_devices=("0", "1"),
            benchmark_max_parallelism=2,
            benchmark_prompts=("p0", "p1"),
        )

        self.assertFalse(_use_parallel_benchmarking(config, run_tinybenchmarks, 2))
        self.assertEqual(_effective_benchmark_shard_parallelism(config), 2)

    def test_parallel_benchmarking_allowed_for_single_device_kd(self):
        config = QwenMultiObjectiveConfig(
            benchmark_gpu_devices=("0", "1"),
            benchmark_max_parallelism=2,
            kd_mode=KD_MODE_QWEN_TEACHER_STUDENT,
            kd_device_strategy=KD_DEVICE_STRATEGY_SINGLE,
            kd_teacher_device="cuda:0",
            kd_student_device="cuda:0",
            benchmark_data_sharding_mode=BENCHMARK_DATA_SHARDING_REPLICATE,
        )

        self.assertTrue(_use_parallel_benchmarking(config, run_tinybenchmarks, 2))

    def test_parallel_benchmarking_respects_explicit_same_device_kd_override(self):
        config = QwenMultiObjectiveConfig(
            device="cuda",
            benchmark_gpu_devices=("0", "1"),
            benchmark_max_parallelism=2,
            kd_mode=KD_MODE_QWEN_TEACHER_STUDENT,
            kd_device_strategy=KD_DEVICE_STRATEGY_AUTO,
            kd_teacher_device="cuda:0",
            kd_student_device="cuda:0",
            benchmark_data_sharding_mode=BENCHMARK_DATA_SHARDING_REPLICATE,
        )

        self.assertTrue(_use_parallel_benchmarking(config, run_tinybenchmarks, 2))

    def test_parallel_benchmarking_allowed_after_explicit_split_kd_override(self):
        config = QwenMultiObjectiveConfig(
            device="cuda",
            benchmark_gpu_devices=("0", "1"),
            benchmark_max_parallelism=2,
            kd_mode=KD_MODE_QWEN_TEACHER_STUDENT,
            kd_device_strategy=KD_DEVICE_STRATEGY_AUTO,
            kd_teacher_device="cuda:0",
            kd_student_device="cuda:1",
            benchmark_data_sharding_mode=BENCHMARK_DATA_SHARDING_REPLICATE,
        )

        self.assertTrue(_use_parallel_benchmarking(config, run_tinybenchmarks, 2))

    def test_split_kd_runs_before_parallel_benchmark_queue(self):
        events = []
        candidate_dir = Path("/tmp/finalist")
        manifest = types.SimpleNamespace(
            candidate_id="candidate",
            candidate_dir=candidate_dir,
            artifact_uri="s3://candidate",
            pruning={},
        )
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        result = QwenMultiObjectiveTrialResult(
            trial_number=7,
            candidate_id="candidate",
            params={},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            finalist_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            metrics={},
        )
        result_2 = replace(result, trial_number=8, candidate_id="candidate-2")

        def fake_kd(*_args, **_kwargs):
            events.append("kd")
            return {"kd.wall_clock_seconds": 1.0}

        def fake_parallel(_config, work, _baseline_metrics):
            events.append("parallel_benchmark")
            self.assertEqual(len(work), 2)
            index, materialized, retain_artifact = work[0]
            self.assertTrue(retain_artifact)
            self.assertEqual(materialized.artifact_uri, "s3://candidate")
            self.assertEqual(materialized.metrics["kd.wall_clock_seconds"], 1.0)
            return {
                index: replace(materialized, benchmark_gpu_device="0"),
                work[1][0]: replace(work[1][1], benchmark_gpu_device="1"),
            }

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_candidate_kd",
            side_effect=fake_kd,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._materialize_lean_calibration_candidates_parallel",
            side_effect=fake_parallel,
        ):
            calibrated = _materialize_lean_finalists(
                QwenMultiObjectiveConfig(
                    run_id="split-kd-parallel-bench",
                    output_dir=Path(directory),
                    benchmark_gpu_devices=("0", "1"),
                    benchmark_max_parallelism=2,
                    kd_mode=KD_MODE_QWEN_TEACHER_STUDENT,
                    kd_device_strategy=KD_DEVICE_STRATEGY_SPLIT,
                    benchmark_data_sharding_mode=BENCHMARK_DATA_SHARDING_REPLICATE,
                ),
                (result, result_2),
                run_tinybenchmarks,
                {},
            )

        self.assertEqual(events, ["kd", "kd", "parallel_benchmark"])
        self.assertEqual(calibrated[0].benchmark_gpu_device, "0")

    def test_benchmark_worker_does_not_run_kd_for_materialized_candidates(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=7,
            candidate_id="candidate",
            params={},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            finalist_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            materialized=True,
            artifact_uri="s3://candidate",
            metrics={"kd.wall_clock_seconds": 1.0},
        )
        benchmark_candidate = types.SimpleNamespace(
            latency_p95_seconds=0.33,
            tokens_per_second=90.0,
            quality={"loss_regression": 0.01},
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.82,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.82, metrics={"acc,none": 0.82}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_tinybenchmarks",
            side_effect=fake_tinybenchmarks,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_candidate_kd",
            side_effect=AssertionError("KD must not run in benchmark worker"),
        ):
            root = Path(directory)
            candidate_dir = root / "trial-0007" / "finalist-materialization" / "candidate"
            candidate_dir.mkdir(parents=True)
            report_path = root / "trial-0007" / "finalist-materialization" / "qwen-candidate-materialization-report.json"
            report_path.write_text(
                json.dumps(
                    {
                        "schema_version": "qwen-candidate-materialization-report-v1",
                        "candidates": [
                            {
                                "candidate_id": "candidate",
                                "candidate_dir": str(candidate_dir),
                                "artifact_uri": "s3://candidate",
                                "pruning": {},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            worker_results = _materialize_lean_calibration_candidate_worker_batch(
                QwenMultiObjectiveConfig(run_id="worker", output_dir=root),
                ((0, result, True),),
                {},
                "1",
            )

        self.assertEqual(worker_results[0].benchmark_gpu_device, "1")
        self.assertEqual(worker_results[0].benchmark_score, 0.82)

    def test_release_kd_cuda_memory_clears_unique_cuda_devices(self):
        calls = []

        class FakeDeviceContext:
            def __init__(self, device):
                self.device = device

            def __enter__(self):
                calls.append(("enter", self.device))

            def __exit__(self, *_args):
                calls.append(("exit", self.device))

        class FakeCuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def device(device):
                return FakeDeviceContext(device)

            @staticmethod
            def empty_cache():
                calls.append(("empty_cache", None))

            @staticmethod
            def ipc_collect():
                calls.append(("ipc_collect", None))

        _release_kd_cuda_memory(types.SimpleNamespace(cuda=FakeCuda), "cuda:0", "cuda:1", "cuda:0", "cpu")

        self.assertEqual(
            calls,
            [
                ("enter", "cuda:0"),
                ("empty_cache", None),
                ("ipc_collect", None),
                ("exit", "cuda:0"),
                ("enter", "cuda:1"),
                ("empty_cache", None),
                ("ipc_collect", None),
                ("exit", "cuda:1"),
            ],
        )

    def test_benchmark_worker_failure_marks_trial_failed(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=7,
            candidate_id="candidate",
            params={},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
            materialized=True,
            artifact_uri="s3://candidate",
        )

        with tempfile.TemporaryDirectory() as directory:
            config = QwenMultiObjectiveConfig(run_id="worker-failure", output_dir=Path(directory))
            worker_log_path = Path(directory) / "benchmark-worker-evidence" / "worker-gpu-1.jsonl"
            failed = _benchmark_worker_failure_result(
                config,
                result,
                "1",
                RuntimeError("process died"),
                worker_log_path,
                ((0, result, True),),
            )
            evidence_dir = Path(directory) / "benchmark-worker-failures"

        self.assertEqual(failed.state, "FAIL")
        self.assertEqual(failed.benchmark_score, 0.0)
        self.assertEqual(failed.latency_p95_seconds, FAILED_TRIAL_LATENCY_P95_SECONDS)
        self.assertFalse(failed.materialized)
        self.assertIsNone(failed.artifact_uri)
        self.assertEqual(failed.benchmark_gpu_device, "1")
        self.assertIn("benchmark_worker_failed: process died", failed.failure_modes)
        self.assertEqual(failed.metrics["benchmark.worker_failed"], 1.0)
        self.assertEqual(failed.failure_details["classification"], "worker_exception")
        self.assertEqual(failed.failure_details["category"], "benchmark_worker")
        self.assertEqual(failed.failure_details["stage"], "finalist_benchmark")
        self.assertEqual(failed.failure_details["run_id"], "worker-failure")
        self.assertEqual(failed.failure_details["loki_hint"]["candidate_id"], "candidate")
        self.assertIn('namespace="slm-training"', failed.failure_details["loki_hint"]["query"])
        self.assertFalse(evidence_dir.exists())

    def test_materialization_worker_failure_marks_assigned_trial_failed(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=7,
            candidate_id="candidate",
            params={},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
        )

        with tempfile.TemporaryDirectory() as directory:
            config = QwenMultiObjectiveConfig(
                run_id="materialization-worker-failure",
                output_dir=Path(directory),
                kd_gpu_devices=("0", "1"),
            )
            failed = _materialization_worker_failure_result(
                config,
                result,
                1,
                RuntimeError("materialization_worker_exit_code:137"),
                Path(directory) / "materialization-worker-evidence" / "worker-1.jsonl",
                ((0, result, True),),
                failure_metadata={
                    "exit_code": 137,
                    "signal": None,
                    "worker_count": 2,
                    "thread_env": BENCHMARK_WORKER_THREAD_ENV,
                },
            )

        self.assertEqual(failed.state, "FAIL")
        self.assertEqual(failed.failure_details["category"], "materialization_worker")
        self.assertEqual(failed.failure_details["stage"], "finalist_materialization")
        self.assertEqual(failed.failure_details["worker_index"], 1)
        self.assertEqual(failed.failure_details["kd_gpu_devices"], ["0", "1"])
        self.assertIn("materialization_worker_failed", failed.failure_modes[0])
        self.assertEqual(failed.metrics["materialization.worker_failed"], 1.0)
        self.assertEqual(failed.metrics["materialization.worker_count"], 2.0)

    def test_benchmark_worker_failure_records_subprocess_evidence(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=9,
            candidate_id="candidate-subprocess",
            params={},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )

        with tempfile.TemporaryDirectory() as directory:
            config = QwenMultiObjectiveConfig(run_id="worker-failure", output_dir=Path(directory))
            failed = _benchmark_worker_failure_result(
                config,
                result,
                "0",
                RuntimeError("benchmark_worker_exit_code:139"),
                Path(directory) / "benchmark-worker-evidence" / "worker-gpu-0.jsonl",
                ((0, result, True),),
                failure_metadata={
                    "command": [sys.executable, "-m", "worker"],
                    "request_path": "/tmp/request.json",
                    "result_path": "/tmp/result.json",
                    "stdout_path": "/tmp/stdout.log",
                    "stderr_path": "/tmp/stderr.log",
                    "exit_code": 139,
                    "signal": None,
                    "thread_env": BENCHMARK_WORKER_THREAD_ENV,
                },
            )

        self.assertEqual(failed.failure_details["classification"], "worker_process_nonzero_exit")
        self.assertEqual(failed.failure_details["exit_code"], 139)
        self.assertNotIn("stdout_path", failed.failure_details)
        self.assertNotIn("stderr_path", failed.failure_details)
        self.assertNotIn("request_path", failed.failure_details)
        self.assertNotIn("thread_env", failed.failure_details)
        self.assertEqual(failed.failure_details["loki_hint"]["trial_number"], "9")

    def test_benchmark_worker_abrupt_failure_is_classified_and_logged_to_mlflow(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=8,
            candidate_id="candidate-abrupt",
            params={"depth_layer": 20},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
            mlflow_run_id="existing-run",
        )
        fake_run = mock.MagicMock()
        fake_run.info.run_id = "existing-run"
        fake_run.__enter__.return_value = fake_run
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_params=mock.MagicMock(),
            log_metrics=mock.MagicMock(),
            set_tags=mock.MagicMock(),
            log_dict=mock.MagicMock(),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}):
            config = QwenMultiObjectiveConfig(
                run_id="worker-failure",
                output_dir=Path(directory),
                mlflow_tracking_uri="http://mlflow",
            )
            failed = _benchmark_worker_failure_result(
                config,
                result,
                "2",
                RuntimeError("A process in the process pool was terminated abruptly while the future was running or pending."),
                Path(directory) / "benchmark-worker-evidence" / "worker-gpu-2.jsonl",
                ((0, result, True),),
            )

        self.assertEqual(failed.failure_details["classification"], "worker_process_abrupt_exit")
        self.assertEqual(failed.failure_details["category"], "benchmark_worker")
        self.assertEqual(failed.metrics["benchmark.worker_failure_abrupt_exit"], 1.0)
        fake_mlflow.start_run.assert_called_once_with(run_id="existing-run", run_name="candidate-abrupt")
        fake_mlflow.log_dict.assert_called_once()
        failure_payload = fake_mlflow.log_dict.call_args.args[0]
        self.assertEqual(fake_mlflow.log_dict.call_args.args[1], "failure-details.json")
        self.assertEqual(failure_payload["schema_version"], "qwen-benchmark-worker-failure-v1")
        self.assertEqual(failure_payload["stage"], "finalist_benchmark")
        self.assertEqual(failure_payload["loki_hint"]["run_id"], "worker-failure")
        self.assertIn("worker-failure", failure_payload["loki_hint"]["query"])
        tags = fake_mlflow.set_tags.call_args.args[0]
        self.assertEqual(tags["slm.trial.state"], "FAIL")
        self.assertEqual(tags["slm.trial.failed"], "true")
        self.assertEqual(tags["slm.failure.classification"], "worker_process_abrupt_exit")
        self.assertEqual(tags["slm.failure.category"], "benchmark_worker")
        self.assertEqual(tags["slm.benchmark.gpu_device"], "2")
        params = fake_mlflow.log_params.call_args.args[0]
        self.assertNotIn("benchmark.gpu_device", params)

    def test_empty_benchmark_report_failure_uses_clear_failure_mode(self):
        report = types.SimpleNamespace(failed_count=1, candidates=[])

        self.assertEqual(_benchmark_report_failure_modes(report), ("benchmark_report_failed_without_candidate_results",))

    def test_benchmark_worker_payload_round_trip(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=11,
            candidate_id="candidate-roundtrip",
            params={
                "depth_layer": 20,
                "depth_layers": (20,),
                "width_group_ids": (),
                "width_targets": ("self_attn", "mlp"),
            },
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            failure_modes=("existing",),
            metrics={"quality.loss_regression": 0.01},
        )
        config = QwenMultiObjectiveConfig(
            run_id="roundtrip",
            output_dir=Path("/tmp/roundtrip"),
            benchmark_gpu_devices=("0", "1"),
            kd_gpu_devices=("0", "1"),
            finalist_materialization_parallelism=2,
            search_space=QwenMultiObjectiveSearchSpace(
                width_keep_ratios=(0.9, 0.99),
                width_keep_ratios_by_target={"self_attn": (0.95,), "mlp": (0.9, 0.99)},
                width_group_choices=(QwenStructuredWidthGroupChoice("layer0.self_attn.head0", 0, "self_attn", 0),),
            ),
        )

        payload = _benchmark_worker_request_payload(config, ((3, result, True),), {"base": 1.0}, "0")
        materialization_payload = _materialization_worker_request_payload(config, ((3, result, True),), {"base": 1.0}, 1, 2)
        restored_config = _config_from_worker_payload(payload["config"])
        restored_results = _benchmark_worker_results_from_payload(
            {"schema_version": "qwen-benchmark-worker-result-v1", "results": {"3": result.to_dict()}}
        )
        restored_materialization_results = _materialization_worker_results_from_payload(
            {"schema_version": "qwen-materialization-worker-result-v1", "results": {"3": result.to_dict()}}
        )

        self.assertEqual(restored_config.output_dir, Path("/tmp/roundtrip"))
        self.assertEqual(restored_config.benchmark_gpu_devices, ("0", "1"))
        self.assertEqual(restored_config.kd_gpu_devices, ("0", "1"))
        self.assertEqual(materialization_payload["worker_index"], 1)
        self.assertEqual(materialization_payload["worker_count"], 2)
        self.assertEqual(restored_config.search_space.width_keep_ratios, (0.9, 0.99))
        self.assertEqual(
            restored_config.search_space.width_keep_ratios_by_target,
            {"self_attn": (0.95,), "mlp": (0.9, 0.99)},
        )
        self.assertEqual(restored_config.search_space.width_group_choices[0].group_id, "layer0.self_attn.head0")
        self.assertEqual(restored_results[3].candidate_id, "candidate-roundtrip")
        self.assertEqual(restored_results[3].params["depth_layers"], (20,))
        self.assertEqual(restored_results[3].params["width_group_ids"], ())
        self.assertEqual(restored_results[3].params["width_targets"], ("self_attn", "mlp"))
        self.assertEqual(restored_results[3].failure_modes, ("existing",))
        self.assertEqual(restored_materialization_results[3].candidate_id, "candidate-roundtrip")

    def test_launch_benchmark_worker_subprocess_sets_isolation_env(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=12,
            candidate_id="candidate-launch",
            params={},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )
        fake_process = mock.MagicMock()
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.subprocess.Popen",
            return_value=fake_process,
        ) as popen_mock:
            worker = _launch_benchmark_worker_subprocess(
                QwenMultiObjectiveConfig(run_id="launch", output_dir=Path(directory)),
                ((0, result, True),),
                {},
                "1",
            )
            self.assertTrue(Path(worker["request_path"]).exists())

        env = popen_mock.call_args.kwargs["env"]
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        self.assertEqual(env["MKL_NUM_THREADS"], "1")
        self.assertIn("qwen_multi_objective_benchmark_worker", " ".join(popen_mock.call_args.args[0]))

    def test_launch_materialization_worker_subprocess_sets_kd_gpu_visibility(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=12,
            candidate_id="candidate-materialization-launch",
            params={},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )
        fake_process = mock.MagicMock()
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.subprocess.Popen",
            return_value=fake_process,
        ) as popen_mock:
            worker = _launch_materialization_worker_subprocess(
                QwenMultiObjectiveConfig(run_id="launch", output_dir=Path(directory), kd_gpu_devices=("0", "1")),
                ((0, result, True),),
                {},
                1,
                2,
            )
            self.assertTrue(Path(worker["request_path"]).exists())

        env = popen_mock.call_args.kwargs["env"]
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        self.assertIn("--materialization-request-path", popen_mock.call_args.args[0])
        self.assertEqual(worker["worker_count"], 2)

    def test_serial_finalist_materialization_sets_kd_gpu_visibility(self):
        result = QwenMultiObjectiveTrialResult(
            trial_number=12,
            candidate_id="candidate-serial-materialization",
            params={},
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
        )

        def materialize_side_effect(*args, **kwargs):
            self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "0,1")
            return result

        def benchmark_side_effect(*args, **kwargs):
            return result

        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            "os.environ",
            {"CUDA_VISIBLE_DEVICES": "7"},
            clear=False,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._materialize_lean_calibration_candidate",
            side_effect=materialize_side_effect,
        ) as materialize_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._benchmark_materialized_lean_calibration_candidate",
            side_effect=benchmark_side_effect,
        ):
            ranked = _materialize_lean_finalists(
                QwenMultiObjectiveConfig(
                    run_id="serial-kd-gpu",
                    output_dir=Path(directory),
                    kd_gpu_devices=("0", "1"),
                    finalist_materialization_parallelism=1,
                    latency_calibration_enabled=False,
                ),
                (result,),
                lambda _: mock.MagicMock(),
                {},
            )

            self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "7")
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), previous)
        self.assertEqual(materialize_mock.call_count, 1)
        self.assertEqual(ranked[0].candidate_id, result.candidate_id)

    def test_cli_accepts_parallel_baseline_and_benchmark_settings_from_environment(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_BASELINE_GPU_DEVICES": "1,2",
                "SLM_QWEN_BASELINE_MAX_PARALLELISM": "2",
                "SLM_QWEN_BENCHMARK_GPU_DEVICES": "1,2",
                "SLM_QWEN_BENCHMARK_MAX_PARALLELISM": "2",
                "SLM_QWEN_BENCHMARK_TORCH_DTYPE": "bfloat16",
                "SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE": "2",
                "SLM_QWEN_BENCHMARK_DATA_SHARDING_MODE": "replicate",
                "SLM_QWEN_QUALITY_PROXY_BATCH_SIZE": "16",
                "SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS": "2",
                "SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS": "0",
                "SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS": "8",
            },
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "parallel-bench", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.baseline_gpu_devices, ("1", "2"))
        self.assertEqual(config.baseline_max_parallelism, 2)
        self.assertEqual(config.benchmark_gpu_devices, ("1", "2"))
        self.assertEqual(config.benchmark_max_parallelism, 2)
        self.assertEqual(config.benchmark_torch_dtype, "bfloat16")
        self.assertEqual(config.benchmark_prompt_batch_size, 2)
        self.assertEqual(config.benchmark_data_sharding_mode, "replicate")
        self.assertEqual(config.quality_proxy_batch_size, 16)
        self.assertEqual(config.search_benchmark_iterations, 2)
        self.assertEqual(config.search_benchmark_warmup_iterations, 0)
        self.assertEqual(config.search_benchmark_max_new_tokens, 8)

    def test_cli_accepts_parallel_search_settings_from_environment(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_SEARCH_GPU_DEVICES": "0,1",
                "SLM_QWEN_SEARCH_PARALLELISM": "2",
                "SLM_QWEN_SEARCH_WORKERS_PER_GPU": "2",
                "SLM_QWEN_MAX_LOSS_REGRESSION": "0.10",
                "SLM_QWEN_FINALIST_SELECTION_MODE": FINALIST_SELECTION_THROUGHPUT_FIRST,
            },
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "parallel-search", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.search_gpu_devices, ("0", "1"))
        self.assertEqual(config.search_parallelism, 2)
        self.assertEqual(config.search_workers_per_gpu, 2)
        self.assertEqual(config.max_loss_regression, 0.10)
        self.assertEqual(config.finalist_selection_mode, FINALIST_SELECTION_THROUGHPUT_FIRST)

    def test_cli_accepts_objective_priority_settings_from_environment(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_OBJECTIVE_PRIORITY_MODE": OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
                "SLM_QWEN_OBJECTIVE_QUALITY_TARGET_RETENTION": "0.85",
                "SLM_QWEN_OBJECTIVE_QUALITY_WEIGHT": "1.25",
                "SLM_QWEN_OBJECTIVE_LATENCY_WEIGHT": "2.0",
            },
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "objective-priority", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.objective_priority_mode, OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY)
        self.assertAlmostEqual(config.objective_quality_target_retention, 0.85)
        self.assertAlmostEqual(config.objective_quality_weight, 1.25)
        self.assertAlmostEqual(config.objective_latency_weight, 2.0)


    def test_cli_accepts_replay_settings_from_environment(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_REPLAY_ENABLED": "1",
                "SLM_QWEN_REPLAY_SOURCE_PRIORITY": REPLAY_SOURCE_PRIORITY_JOB_DIR_THEN_MLFLOW,
                "SLM_QWEN_REPLAY_SOURCE_JOB_DIR": "/tmp/source-job",
                "SLM_QWEN_REPLAY_TRIAL_NUMBERS": "12,87,203",
                "SLM_QWEN_REPLAY_STRICT_SOURCE_CONFIG": "1",
            },
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_replay") as replay_mock:
            replay_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "qwen-replay-source", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        run_config, replay_config = replay_mock.call_args.args
        self.assertEqual(run_config.run_id, "qwen-replay-source")
        self.assertEqual(replay_config.source_priority, REPLAY_SOURCE_PRIORITY_JOB_DIR_THEN_MLFLOW)
        self.assertEqual(replay_config.source_job_dir, Path("/tmp/source-job"))
        self.assertEqual(replay_config.selection_mode, REPLAY_SELECTION_MODE_EXPLICIT)
        self.assertEqual(replay_config.trial_numbers, (12, 87, 203))
        self.assertTrue(replay_config.strict_source_config)

    def test_cli_accepts_prefiltered_categorical_bundle_settings_from_environment(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_WIDTH_GROUP_SEARCH_MODE": WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
                "SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_SEED": "99",
                "SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_TARGET": "2000",
                "SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP": "50000",
                "SLM_QWEN_WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT": "16",
                "SLM_QWEN_WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED": "0",
            },
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "categorical-bundles", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        space = run_mock.call_args.args[0].search_space
        self.assertEqual(space.width_group_search_mode, WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES)
        self.assertEqual(space.width_recipe_bundle_catalog_seed, 99)
        self.assertEqual(space.width_recipe_bundle_catalog_target, 2000)
        self.assertEqual(space.width_recipe_bundle_catalog_hard_cap, 50000)
        self.assertEqual(space.width_recipe_bundle_per_stratum_limit, 16)
        self.assertFalse(space.width_recipe_bundle_ranked_selection_enabled)

    def test_cli_accepts_search_space_efficiency_settings_from_environment(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_STRICT_SEARCH_SPACE_EFFICIENCY": "1",
                "SLM_QWEN_SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING": "0.35",
                "SLM_QWEN_SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER": "3.5",
            },
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "search-space-efficiency", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertTrue(config.search_space_efficiency_strict)
        self.assertEqual(config.search_space_efficiency_duplicate_pruned_rate_warning, 0.35)
        self.assertEqual(config.search_space_efficiency_min_capacity_multiplier, 3.5)

        with mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "search-space-efficiency-default", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertFalse(config.search_space_efficiency_strict)
        self.assertEqual(config.search_space_efficiency_duplicate_pruned_rate_warning, 0.20)
        self.assertEqual(config.search_space_efficiency_min_capacity_multiplier, 2.0)

    def test_search_space_efficiency_strict_preflight_rejects_low_capacity(self):
        warning_only = QwenMultiObjectiveConfig(trial_count=100)
        _validate_config(warning_only)

        strict = QwenMultiObjectiveConfig(
            trial_count=100,
            search_space_efficiency_strict=True,
        )
        _validate_config(strict)
        with self.assertRaisesRegex(ValueError, "search-space efficiency preflight failed"):
            _enforce_search_space_efficiency_strict(strict)

    def test_cli_accepts_pareto_finalist_cap_from_argument_and_environment(self):
        with mock.patch.dict("os.environ", {"SLM_QWEN_PARETO_FINALIST_TOP_K": "4"}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization"
        ) as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "pareto-cap-env", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(run_mock.call_args.args[0].pareto_finalist_top_k, 4)

        with mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "pareto-cap-cli", "--deterministic-smoke", "--pareto-finalist-top-k", "2"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(run_mock.call_args.args[0].pareto_finalist_top_k, 2)

    def test_cli_accepts_checkpoint_materialization_controls(self):
        with mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(
                [
                    "--run-id",
                    "checkpoint",
                    "--deterministic-smoke",
                    "--enable-checkpoint-materialization",
                    "--checkpoint-interval-trials",
                    "10",
                    "--checkpoint-interval-seconds",
                    "60",
                    "--checkpoint-top-k",
                    "2",
                    "--checkpoint-retention-limit",
                    "3",
                    "--checkpoint-selection-mode",
                    "interval_aligned",
                    "--disable-checkpoint-tinybenchmarks",
                ]
            )

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertTrue(config.checkpoint_materialization_enabled)
        self.assertEqual(config.checkpoint_interval_trials, 10)
        self.assertEqual(config.checkpoint_interval_seconds, 60)
        self.assertEqual(config.checkpoint_top_k, 2)
        self.assertEqual(config.checkpoint_retention_limit, 3)
        self.assertEqual(config.checkpoint_selection_mode, CHECKPOINT_SELECTION_INTERVAL_ALIGNED)
        self.assertFalse(config.checkpoint_tinybenchmarks_enabled)

    def test_cli_accepts_width_search_space_and_dense_fallback_controls(self):
        with mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(
                [
                    "--run-id",
                    "width-random",
                    "--deterministic-smoke",
                    "--width-keep-ratios",
                    "0.95,1.0",
                    "--width-targets",
                    "self_attn,mlp",
                    "--width-group-max-groups-per-trial",
                    "2",
                    "--width-group-max-groups-per-trial-by-target",
                    "mlp=2;self_attn=0",
                    "--width-materialization-policy",
                    "search_safe",
                    "--enable-uniform-attention-width-pruning",
                    "--uniform-attention-heads-removed-per-layer",
                    "1,2",
                    "--enable-layer-local-attention-width-pruning",
                    "--enable-width-group-slots",
                    "--allow-width-dense-fallback",
                ]
            )

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.search_space.width_keep_ratios, (0.95, 1.0))
        self.assertEqual(config.search_space.width_targets, ("self_attn", "mlp"))
        self.assertEqual(config.search_space.width_group_max_groups_per_trial, 2)
        self.assertEqual(config.search_space.width_group_max_groups_per_trial_by_target, {"mlp": 2, "self_attn": 0})
        self.assertTrue(config.search_space.width_group_slots_enabled)
        self.assertEqual(config.width_materialization_policy, WIDTH_MATERIALIZATION_POLICY_SEARCH_SAFE)
        self.assertTrue(config.uniform_attention_width_pruning_enabled)
        self.assertEqual(config.uniform_attention_heads_removed_per_layer, (1, 2))
        self.assertTrue(config.layer_local_attention_width_pruning_enabled)
        self.assertTrue(config.allow_width_dense_fallback)

    def test_width_materialization_policy_defaults_to_hf_structural_and_parses_target_caps(self):
        self.assertEqual(QwenMultiObjectiveConfig().width_materialization_policy, WIDTH_MATERIALIZATION_POLICY_HF_STRUCTURAL)
        self.assertFalse(QwenMultiObjectiveConfig().allow_width_dense_fallback)
        self.assertEqual(_parse_width_group_caps_by_target("mlp=2;self_attn=0"), {"mlp": 2, "self_attn": 0})
        self.assertEqual(QwenMultiObjectiveConfig().width_group_discovery_cache_mode, "auto")
        self.assertEqual(QwenMultiObjectiveConfig().width_group_discovery_order, ("cache", "cuda", "cpu"))
        self.assertEqual(_parse_discovery_order("cache,gpu,cpu,cpu"), ("cache", "cuda", "cpu"))
        with self.assertRaisesRegex(ValueError, "counts cannot be negative"):
            _parse_width_group_caps_by_target("mlp=-1")
        with self.assertRaisesRegex(ValueError, "width_group_discovery_order"):
            _parse_discovery_order("cache,tpu")

    def test_cli_layer_local_attention_width_pruning_defaults_from_environment(self):
        with mock.patch.dict("os.environ", {"SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED": "1"}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization"
        ) as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "layer-local-env", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        self.assertTrue(run_mock.call_args.args[0].layer_local_attention_width_pruning_enabled)

    def test_cli_width_group_discovery_cache_controls_default_from_environment(self):
        env = {
            "SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_MODE": "overwrite",
            "SLM_QWEN_WIDTH_GROUP_DISCOVERY_ORDER": "cache,cpu",
            "SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_DIR": "/tmp/qwen-width-cache",
        }
        with mock.patch.dict("os.environ", env), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization"
        ) as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "width-cache-env", "--deterministic-smoke"])

        config = run_mock.call_args.args[0]
        self.assertEqual(exit_code, 0)
        self.assertEqual(config.width_group_discovery_cache_mode, "overwrite")
        self.assertEqual(config.width_group_discovery_order, ("cache", "cpu"))
        self.assertEqual(config.width_group_discovery_cache_dir, "/tmp/qwen-width-cache")

    def test_width_group_discovery_cache_parameters_report_to_run_and_mlflow(self):
        config = QwenMultiObjectiveConfig(
            width_group_discovery_cache_mode="auto",
            width_group_discovery_order=("cache", "cpu"),
            width_group_discovery_cache_dir="/tmp/qwen-width-cache",
            width_group_discovery_metadata={
                "source": "cache",
                "cache_status": "hit",
                "cache_path": "/tmp/qwen-width-cache/group-map.json",
                "scoring_device": "cpu",
                "duration_seconds": 0.123,
            },
        )
        width_params = _width_search_parameters(config)
        run_params = _run_parameters(config)
        report = qwen_report_with_trials(
            (),
            width_search_parameters=width_params,
            run_parameters=run_params,
        )
        mlflow_params = _mlflow_summary_params(report)

        self.assertEqual(width_params["width_group_discovery_cache_mode"], "auto")
        self.assertEqual(width_params["width_group_discovery_order"], ["cache", "cpu"])
        self.assertEqual(run_params["max_loss_regression"], 0.05)
        self.assertEqual(run_params["finalist_selection_mode"], FINALIST_SELECTION_QUALITY_FIRST)
        self.assertEqual(run_params["width_group_discovery_metadata"]["source"], "cache")
        self.assertEqual(mlflow_params["max_loss_regression"], "0.05")
        self.assertEqual(mlflow_params["finalist_selection_mode"], FINALIST_SELECTION_QUALITY_FIRST)
        self.assertEqual(mlflow_params["width_group_discovery_source"], "cache")
        self.assertEqual(mlflow_params["width_group_discovery_cache_status"], "hit")
        self.assertEqual(mlflow_params["width_group_discovery_scoring_device"], "cpu")

    def test_width_materialization_policy_is_reported_to_json_markdown_and_mlflow(self):
        layer_local_trial = QwenMultiObjectiveTrialResult(
            trial_number=7,
            candidate_id="gqa-layer-local",
            params={
                "depth_layer": 20,
                "depth_layers": (20,),
                "width_keep_ratio": 0.95,
                "width_targets": ("self_attn",),
                "width_layer_local_attention_pruning": True,
                "width_layer_local_attention": {
                    "choice_modes": ("gqa_layer_local_structural_attention",),
                    "expanded_group_count": 6,
                },
            },
            benchmark_score=0.92,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
            materialized=True,
            metrics={"materialization.width_structural_tensor_surgery": 1.0},
        )
        report = qwen_report_with_trials(
            (layer_local_trial,),
            width_search_parameters={
                "width_materialization_policy": "hf_structural",
                "width_group_search_mode": WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
                "width_group_max_groups_per_trial": 1,
                "width_group_max_groups_per_trial_by_target": {"mlp": 2, "self_attn": 0},
                "width_group_choice_count": 4,
                "width_recipe_bundle_catalog_summary": {
                    "enabled": True,
                    "mode": WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
                    "seed": 1347,
                    "target": 5000,
                    "hard_cap": 50000,
                    "per_stratum_limit": 32,
                    "ranked_selection_enabled": True,
                    "discovered_choice_count": 7,
                    "post_stratum_candidate_count": 4,
                    "bundle_count": 123,
                    "trait_count": 7,
                    "context_count": 2,
                    "catalog_target_reached": False,
                    "catalog_hard_cap_reached": False,
                },
                "uniform_attention_width_pruning_enabled": True,
                "uniform_attention_heads_removed_per_layer": [1],
                "layer_local_attention_width_pruning_enabled": True,
                "width_materialization_filter_summary": {
                    "policy": "hf_structural",
                    "raw_choice_count": 7,
                    "filtered_choice_count": 4,
                    "excluded_choice_count": 3,
                    "uniform_attention_generated_choice_count": 1,
                    "uniform_attention_summary": {
                        "availability_status": "available",
                        "attention_width_mode": "gqa",
                        "attention_query_heads_per_kv": 6,
                        "attention_materializable_unit_count": 56,
                        "requested_choice_count": 2,
                        "generated_choice_count": 1,
                        "filtered_choice_count": 1,
                        "materialization_safe": True,
                        "skipped": {"incomplete_kv_share_group_for_1_heads_per_layer": 1},
                    },
                    "layer_local_attention_generated_choice_count": 56,
                    "layer_local_attention_summary": {
                        "availability_status": "available",
                        "attention_width_mode": "gqa",
                        "attention_query_heads_per_kv": 6,
                        "attention_materializable_unit_count": 56,
                        "filtered_choice_count": 0,
                        "materialization_safe": True,
                        "skipped": {},
                    },
                    "filtered_counts_by_target": {"mlp": 4},
                    "excluded_reasons": {"sparse_attention_requires_uniform_all_layer_primitive": 3},
                },
            },
            run_parameters={"allow_width_dense_fallback": False},
        )

        viability = _attention_width_viability_summary(report)
        self.assertEqual(viability["uniform_attention"]["availability_status"], "available")
        self.assertEqual(viability["uniform_attention"]["filtered_choice_count"], 1)

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            _write_reports(output_dir, report, ())
            payload = json.loads((output_dir / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))
            catalog_payload = json.loads(
                (output_dir / "qwen-width-recipe-bundle-catalog.json").read_text(encoding="utf-8")
            )
            markdown = (output_dir / "qwen-finalist-summary.md").read_text(encoding="utf-8")
            metrics = _mlflow_summary_metrics(output_dir, report)
            params = _mlflow_summary_params(report)
            prometheus = _prometheus_metrics(output_dir, report)

        self.assertEqual(payload["width_search_parameters"]["width_materialization_policy"], "hf_structural")
        self.assertEqual(payload["width_recipe_bundle_catalog_artifact"], "qwen-width-recipe-bundle-catalog.json")
        self.assertEqual(catalog_payload["summary"]["bundle_count"], 123)
        self.assertEqual(catalog_payload["bundles"], [])
        self.assertEqual(payload["run_parameters"]["allow_width_dense_fallback"], False)
        self.assertEqual(payload["search_space_efficiency_summary"]["width_recipe_bundle_count"], 123)
        self.assertTrue(payload["search_space_efficiency_summary"]["warning"])
        self.assertIn(
            "width_recipe_bundle_catalog_target_missed",
            payload["search_space_efficiency_summary"]["warning_reasons"],
        )
        self.assertEqual(payload["attention_width_mode_outcome_summary"][0]["mode"], "gqa_layer_local_structural_attention")
        self.assertEqual(payload["attention_width_mode_outcome_summary"][0]["sample_count"], 1)
        self.assertEqual(payload["attention_width_viability_summary"]["uniform_attention"]["availability_status"], "available")
        self.assertEqual(payload["attention_width_viability_summary"]["uniform_attention"]["filtered_choice_count"], 1)
        self.assertTrue(payload["attention_width_viability_summary"]["uniform_attention"]["materialization_safe"])
        self.assertIn("## Width Search Materialization Policy", markdown)
        self.assertIn("| policy | hf_structural |", markdown)
        self.assertIn("| width search mode | prefiltered_categorical_bundles |", markdown)
        self.assertIn("| recipe bundle catalog size | 123 |", markdown)
        self.assertIn("| recipe bundle trait count | 7 |", markdown)
        self.assertIn("| recipe bundle context count | 2 |", markdown)
        self.assertIn("| recipe bundle discovered / post-stratum choices | 7/4 |", markdown)
        self.assertIn("| recipe bundle target reached | False |", markdown)
        self.assertIn("| search-space efficiency warning | True |", markdown)
        self.assertIn("width_recipe_bundle_catalog_target_missed", markdown)
        self.assertIn("| unique candidate rate | 1 |", markdown)
        self.assertIn("| uniform attention enabled | True |", markdown)
        self.assertIn("| uniform attention availability | available |", markdown)
        self.assertIn("| uniform attention mode | gqa |", markdown)
        self.assertIn("| uniform attention query heads per KV | 6 |", markdown)
        self.assertIn("| uniform attention filtered choices | 1 |", markdown)
        self.assertIn("| uniform attention materialization safe | True |", markdown)
        self.assertIn("| layer-local attention enabled | True |", markdown)
        self.assertIn("| layer-local attention availability | available |", markdown)
        self.assertIn("| layer-local attention generated choices | 56 |", markdown)
        self.assertIn("| layer-local attention mode | gqa |", markdown)
        self.assertIn("## Attention Width Mode Outcomes", markdown)
        self.assertIn("| gqa_layer_local_structural_attention | 1 | 1 | 0 | 0 | 1 | 0 | 1 | 1 | 0.92 |", markdown)
        self.assertEqual(params["width_materialization_policy"], "hf_structural")
        self.assertEqual(params["width_group_search_mode"], WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES)
        self.assertEqual(params["width_recipe_bundle_catalog_seed"], "1347")
        self.assertEqual(params["width_recipe_bundle_catalog_target"], "5000")
        self.assertEqual(params["search_space_efficiency_warning"], "true")
        self.assertIn("width_recipe_bundle_catalog_target_missed", params["search_space_efficiency_warning_reasons"])
        self.assertEqual(params["allow_width_dense_fallback"], "false")
        self.assertEqual(params["uniform_attention_width_pruning_enabled"], "true")
        self.assertEqual(params["uniform_attention_width_mode"], "gqa")
        self.assertEqual(params["uniform_attention_availability_status"], "available")
        self.assertEqual(params["uniform_attention_materialization_safe"], "true")
        self.assertEqual(params["uniform_attention_query_heads_per_kv"], "6")
        self.assertEqual(params["layer_local_attention_width_pruning_enabled"], "true")
        self.assertEqual(params["layer_local_attention_width_mode"], "gqa")
        self.assertEqual(params["layer_local_attention_availability_status"], "available")
        self.assertEqual(params["layer_local_attention_materialization_safe"], "true")
        self.assertEqual(params["layer_local_attention_query_heads_per_kv"], "6")
        self.assertEqual(metrics["summary.width_group_choice_count_raw"], 7.0)
        self.assertEqual(metrics["summary.width_recipe_bundle_catalog_enabled"], 1.0)
        self.assertEqual(metrics["summary.width_recipe_bundle_discovered_choice_count"], 7.0)
        self.assertEqual(metrics["summary.width_recipe_bundle_post_stratum_candidate_count"], 4.0)
        self.assertEqual(metrics["summary.width_recipe_bundle_count"], 123.0)
        self.assertEqual(metrics["summary.width_recipe_bundle_trait_count"], 7.0)
        self.assertEqual(metrics["summary.width_recipe_bundle_context_count"], 2.0)
        self.assertEqual(metrics["summary.width_recipe_bundle_catalog_target_reached"], 0.0)
        self.assertEqual(metrics["summary.width_recipe_bundle_catalog_hard_cap_reached"], 0.0)
        self.assertEqual(metrics["summary.unique_candidate_rate"], 1.0)
        self.assertEqual(metrics["summary.duplicate_candidate_rate"], 0.0)
        self.assertEqual(metrics["summary.duplicate_pruned_rate"], 0.0)
        self.assertEqual(metrics["summary.search_space_efficiency_warning"], 1.0)
        self.assertEqual(metrics["summary.width_group_choice_count_filtered"], 4.0)
        self.assertEqual(metrics["summary.width_group_choice_count_excluded"], 3.0)
        self.assertEqual(metrics["summary.uniform_attention_generated_choice_count"], 1.0)
        self.assertEqual(metrics["summary.uniform_attention_filtered_choice_count"], 1.0)
        self.assertEqual(metrics["summary.uniform_attention_materialization_safe"], 1.0)
        self.assertEqual(metrics["summary.uniform_attention_query_heads_per_kv"], 6.0)
        self.assertEqual(metrics["summary.uniform_attention_materializable_unit_count"], 56.0)
        self.assertEqual(metrics["summary.uniform_attention_sample_count"], 0.0)
        self.assertEqual(metrics["summary.uniform_attention_pass_count"], 0.0)
        self.assertEqual(metrics["summary.uniform_attention_reject_count"], 0.0)
        self.assertEqual(metrics["summary.uniform_attention_finalist_count"], 0.0)
        self.assertEqual(metrics["summary.uniform_attention_materialized_count"], 0.0)
        self.assertEqual(metrics["summary.layer_local_attention_generated_choice_count"], 56.0)
        self.assertEqual(metrics["summary.layer_local_attention_filtered_choice_count"], 0.0)
        self.assertEqual(metrics["summary.layer_local_attention_materialization_safe"], 1.0)
        self.assertEqual(metrics["summary.layer_local_attention_query_heads_per_kv"], 6.0)
        self.assertEqual(metrics["summary.layer_local_attention_materializable_unit_count"], 56.0)
        self.assertEqual(metrics["summary.layer_local_attention_sample_count"], 1.0)
        self.assertEqual(metrics["summary.layer_local_attention_pass_count"], 1.0)
        self.assertEqual(metrics["summary.layer_local_attention_reject_count"], 0.0)
        self.assertEqual(metrics["summary.layer_local_attention_finalist_count"], 1.0)
        self.assertEqual(metrics["summary.layer_local_attention_materialized_count"], 1.0)
        self.assertIn("slm_qwen_optimizer_uniform_attention_generated_choices 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_uniform_attention_filtered_choices 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_uniform_attention_materialization_safe 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_uniform_attention_samples 0.0", prometheus)
        self.assertIn("slm_qwen_optimizer_uniform_attention_query_heads_per_kv 6.0", prometheus)
        self.assertIn('slm_qwen_optimizer_uniform_attention_width_mode{mode="gqa"} 1.0', prometheus)
        self.assertIn('slm_qwen_optimizer_uniform_attention_availability_status{status="available"} 1.0', prometheus)
        self.assertIn("slm_qwen_optimizer_layer_local_attention_generated_choices 56.0", prometheus)
        self.assertIn("slm_qwen_optimizer_layer_local_attention_materialization_safe 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_layer_local_attention_samples 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_layer_local_attention_passes 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_layer_local_attention_rejects 0.0", prometheus)
        self.assertIn("slm_qwen_optimizer_layer_local_attention_finalists 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_layer_local_attention_materialized 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_layer_local_attention_query_heads_per_kv 6.0", prometheus)
        self.assertIn('slm_qwen_optimizer_layer_local_attention_width_mode{mode="gqa"} 1.0', prometheus)
        self.assertIn('slm_qwen_optimizer_layer_local_attention_availability_status{status="available"} 1.0', prometheus)
        self.assertIn("slm_qwen_optimizer_unique_candidate_rate 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_duplicate_pruned_rate 0.0", prometheus)
        self.assertIn("slm_qwen_optimizer_search_space_efficiency_warning 1.0", prometheus)
        self.assertIn('slm_qwen_optimizer_layer_local_attention_availability_status{status="available"} 1.0', prometheus)
        self.assertIn(
            'slm_qwen_optimizer_attention_width_mode_samples{mode="gqa_layer_local_structural_attention"} 1.0',
            prometheus,
        )
        self.assertIn(
            'slm_qwen_optimizer_attention_width_mode_materialized{mode="gqa_layer_local_structural_attention"} 1.0',
            prometheus,
        )
        self.assertIn(
            'slm_qwen_optimizer_uniform_attention_skipped_reasons{reason="incomplete_kv_share_group_for_1_heads_per_layer"} 1.0',
            prometheus,
        )

    def test_search_space_efficiency_summary_flags_high_duplicate_pruned_rate(self):
        complete = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="complete",
            params={},
            benchmark_score=1.0,
            latency_p95_seconds=1.0,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )
        duplicate = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="duplicate",
            params={},
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="PRUNED",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            metrics={"search_space.duplicate_pruned": 1.0},
        )
        report = qwen_report_with_trials(
            (complete, duplicate),
            trial_count=3,
            completed_count=1,
            unique_candidate_count=1,
            duplicate_candidate_count=1,
            duplicate_pruned_count=1,
            pruned_count=1,
            run_parameters={
                "search_space_efficiency_duplicate_pruned_rate_warning": 0.2,
                "search_space_efficiency_min_capacity_multiplier": 2.0,
            },
        )

        summary = _search_space_efficiency_summary(report)

        self.assertEqual(summary["sampled_candidate_count"], 3)
        self.assertEqual(summary["unique_candidate_rate"], 0.333333)
        self.assertEqual(summary["duplicate_candidate_rate"], 0.333333)
        self.assertEqual(summary["duplicate_pruned_rate"], 0.333333)
        self.assertEqual(summary["completed_unique_candidate_rate"], 1.0)
        self.assertTrue(summary["warning"])
        self.assertIn("duplicate_pruned_rate_high", summary["warning_reasons"])

    def test_search_space_efficiency_summary_counts_duplicate_slot_prunes_in_denominator(self):
        report = qwen_report_with_trials(
            (),
            trial_count=6,
            completed_count=1,
            unique_candidate_count=1,
            duplicate_candidate_count=0,
            duplicate_pruned_count=5,
            pruned_count=5,
            run_parameters={
                "search_space_efficiency_duplicate_pruned_rate_warning": 0.2,
                "search_space_efficiency_min_capacity_multiplier": 2.0,
            },
        )

        summary = _search_space_efficiency_summary(report)

        self.assertEqual(summary["sampled_candidate_count"], 6)
        self.assertAlmostEqual(summary["duplicate_pruned_rate"], 5 / 6, places=6)
        self.assertLessEqual(summary["duplicate_pruned_rate"], 1.0)

    def test_width_ratio_reaches_quality_search_candidate_spec(self):
        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=fake_quality_report(0.01),
        ) as quality_mock:
            report = run_qwen_multi_objective_trial(
                0,
                {
                    "depth_layer": 20,
                    "depth_layers": (20,),
                    "depth_removed_layer_count": 1,
                    "width_keep_ratio": 0.95,
                    "width_targets": ("self_attn", "mlp"),
                    "width_group_ids": ("layer0-self_attn-out4",),
                    "recipe_id": "depth=20|width=0.95|targets=self_attn,mlp|groups=layer0-self_attn-out4",
                },
                QwenMultiObjectiveConfig(run_id="width", device="cpu", materialization_policy=MATERIALIZATION_POLICY_LEAN),
            )

        search_config = quality_mock.call_args.args[0]
        candidate = search_config.candidates[0]
        self.assertEqual(report.state, "COMPLETE")
        self.assertEqual(candidate.width_keep_ratio, 0.95)
        self.assertEqual(candidate.width_targets, ("self_attn", "mlp"))
        self.assertEqual(candidate.width_group_ids, ("layer0-self_attn-out4",))
        self.assertEqual(candidate.width_mask_seed, report.architecture_descriptor["width_mask_seed"])

    def test_quality_gate_rejection_has_distinct_failure_classification(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "width_group_ids": ("layer0-self_attn-out4",),
            "recipe_id": "quality-reject-recipe",
        }

        report = run_qwen_multi_objective_trial(
            9,
            params,
            QwenMultiObjectiveConfig(
                run_id="quality-reject",
                device="cpu",
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
            ),
            resident_quality_evaluator=FakeResidentQualityEvaluator(fake_rejected_quality_report()),
        )

        self.assertEqual(report.state, "FAIL")
        self.assertEqual(report.failure_details["classification"], "quality_gate_rejection")
        self.assertEqual(report.failure_details["category"], "quality_gate")
        self.assertEqual(report.metrics["failure.quality_gate_rejection"], 1.0)
        self.assertEqual(report.metrics["failure.pruning_runtime_exception"], 0.0)
        self.assertEqual(report.metrics["search.latency_skipped"], 1.0)
        self.assertEqual(report.metrics["search.latency_skip_reason.quality_gate_rejected"], 1.0)

    def test_adaptive_reject_distribution_tracks_layer_and_width_group_rejects(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.90,
            "width_targets": ("mlp",),
            "width_target_family": "mlp",
            "width_layer_index": 20,
            "width_group_count": 1,
            "width_group_ids": ("layer20-mlp-channel0",),
            "width_group_slots_enabled": True,
            "width_group_slots": (
                {"slot": 1, "target_family": "mlp", "layer_index": 20, "group_id": "layer20-mlp-channel0"},
            ),
        }
        rejected = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="reject",
            params=params,
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="FAIL",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            failure_details={"classification": "quality_gate_rejection", "category": "quality_gate"},
        )
        accepted = replace(
            rejected,
            trial_number=2,
            candidate_id="accepted",
            benchmark_score=0.9,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            failure_details={},
        )
        report = qwen_report_with_trials(
            (rejected, accepted),
            adaptive_reject_min_samples=2,
            adaptive_reject_confidence_threshold=0.5,
        )

        summary = _adaptive_reject_learning_summary(report)
        rows = {
            (row["dimension"], row["region"]): row
            for row in _adaptive_reject_distribution_rows(report)
        }

        self.assertEqual(summary["total_quality_gate_rejections"], 1)
        self.assertGreater(summary["biased_region_count"], 0)
        self.assertEqual(rows[("depth_layer", "20")]["sample_count"], 2)
        self.assertEqual(rows[("depth_layer", "20")]["reject_count"], 1)
        self.assertEqual(rows[("depth_layer", "20")]["action"], "bias")
        self.assertEqual(rows[("depth_bucket", "early")]["reject_rate"], 0.5)
        self.assertEqual(rows[("width_group_id", "layer20-mlp-channel0")]["action"], "bias")
        self.assertIn(("width_group_slot", "1:mlp:20"), rows)

    def test_adaptive_reject_bias_only_downweights_future_scores_without_pruning(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.90,
            "width_targets": ("mlp",),
            "width_target_family": "mlp",
            "width_layer_index": 20,
            "width_group_ids": ("layer20-mlp-channel0",),
        }
        rejected = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="reject",
            params=params,
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="FAIL",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            failure_details={"classification": "quality_gate_rejection", "category": "quality_gate"},
        )
        accepted = replace(
            rejected,
            trial_number=2,
            candidate_id="accepted",
            benchmark_score=0.8,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            failure_details={},
            metrics={"objective.benchmark_score": 0.8},
        )
        state = _AdaptiveRejectLearningState(
            QwenMultiObjectiveConfig(
                adaptive_reject_min_samples=1,
                adaptive_reject_confidence_threshold=1.0,
                adaptive_reject_max_bias_multiplier=0.5,
            )
        )
        state.observe(rejected)

        decision = state.decision(params)
        biased = _result_with_adaptive_reject_decision(accepted, decision)

        self.assertEqual(decision.action, "bias")
        self.assertEqual(decision.score_multiplier, 0.5)
        self.assertEqual(biased.benchmark_score, 0.4)
        self.assertEqual(biased.metrics["adaptive.reject_learning.pruned"], 0.0)
        self.assertEqual(biased.metrics["adaptive.reject_learning.original_benchmark_score"], 0.8)

    def test_adaptive_reject_bias_is_logged_to_candidate_mlflow(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.90,
            "width_targets": ("mlp",),
            "width_target_family": "mlp",
            "width_layer_index": 20,
            "width_group_ids": ("layer20-mlp-channel0",),
        }
        decision = _AdaptiveRejectDecision(
            action="bias",
            score_multiplier=0.5,
            highest_risk_dimension="depth_layer",
            highest_risk_region="20",
            highest_risk_reject_rate=0.9,
            highest_risk_sample_count=50,
            highest_risk_reject_count=45,
        )

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._log_trial_to_mlflow",
            return_value="biased-run",
        ) as log_mock:
            result = run_qwen_multi_objective_trial(
                3,
                params,
                QwenMultiObjectiveConfig(
                    run_id="adaptive-mlflow",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                ),
                resident_quality_evaluator=FakeResidentQualityEvaluator(fake_quality_report(0.01)),
                adaptive_reject_decision=decision,
            )

        logged_metrics = log_mock.call_args.args[3]
        self.assertAlmostEqual(result.benchmark_score, 0.495)
        self.assertEqual(logged_metrics["objective.benchmark_score"], result.benchmark_score)
        self.assertEqual(logged_metrics["adaptive.reject_learning.applied"], 1.0)
        self.assertEqual(logged_metrics["adaptive.reject_learning.score_multiplier"], 0.5)
        self.assertEqual(logged_metrics["adaptive.reject_learning.pruned"], 0.0)
        self.assertAlmostEqual(logged_metrics["adaptive.reject_learning.original_benchmark_score"], 0.99)

    def test_adaptive_reject_pruned_results_do_not_dilute_reject_learning(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.90,
            "width_targets": ("mlp",),
            "width_target_family": "mlp",
            "width_layer_index": 20,
            "width_group_ids": ("layer20-mlp-channel0",),
        }
        rejected = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="reject",
            params=params,
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="FAIL",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            failure_details={"classification": "quality_gate_rejection", "category": "quality_gate"},
        )
        pruned = replace(
            rejected,
            trial_number=99,
            candidate_id="adaptive-pruned",
            state="PRUNED",
            failure_details={
                "classification": "adaptive_reject_pruned",
                "category": "adaptive_reject_learning",
            },
            metrics={"adaptive.reject_learning.pruned": 1.0},
        )
        state = _AdaptiveRejectLearningState(
            QwenMultiObjectiveConfig(
                adaptive_reject_pruning_enabled=True,
                adaptive_reject_min_samples=50,
                adaptive_reject_confidence_threshold=0.85,
            )
        )

        for _ in range(50):
            state.observe(rejected)
        for _ in range(9):
            state.observe(pruned)

        decision = state.decision(params)

        self.assertEqual(state.sample_counts[("depth_layer", "20")], 50)
        self.assertEqual(state.reject_counts[("depth_layer", "20")], 50)
        self.assertEqual(decision.action, "prune")
        self.assertEqual(decision.highest_risk_reject_rate, 1.0)

    def test_adaptive_reject_pruning_is_disabled_by_default(self):
        config = QwenMultiObjectiveConfig()

        self.assertTrue(config.adaptive_reject_learning_enabled)
        self.assertFalse(config.adaptive_reject_pruning_enabled)
        self.assertEqual(config.adaptive_reject_min_samples, 50)
        self.assertEqual(config.adaptive_reject_confidence_threshold, 0.85)
        self.assertEqual(config.adaptive_reject_max_bias_multiplier, 0.5)

    def test_adaptive_search_weight_defaults_are_enabled_and_soft(self):
        config = QwenMultiObjectiveConfig()

        self.assertTrue(config.adaptive_search_weights_enabled)
        self.assertEqual(config.adaptive_search_weight_min_samples, 50)
        self.assertEqual(config.adaptive_search_weight_reward_weight, 1.0)
        self.assertEqual(config.adaptive_search_weight_reject_weight, 0.75)
        self.assertEqual(config.adaptive_search_weight_exploration_weight, 0.5)
        self.assertEqual(config.adaptive_search_weight_coverage_weight, 0.75)
        self.assertEqual(config.adaptive_search_weight_min_weight, 0.20)
        self.assertEqual(config.adaptive_search_weight_max_weight, 2.50)
        self.assertFalse(config.adaptive_search_weight_hard_pruning_enabled)
        self.assertEqual(config.adaptive_search_weight_hard_prune_min_samples, 200)
        self.assertEqual(config.adaptive_search_weight_hard_prune_reject_rate, 0.95)
        self.assertEqual(
            config.adaptive_search_weight_dimensions,
            (
                "depth_removed_count",
                "depth_bucket",
                "depth_layer",
                "width_keep_ratio",
                "width_target_family",
                "width_group_layer",
            ),
        )

    def test_adaptive_search_weight_preserves_high_reward_regions_despite_rejects(self):
        high_reward_params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.90,
            "width_targets": ("self_attn",),
            "width_target_family": "self_attn",
            "width_layer_index": 20,
            "width_group_ids": ("layer20-self_attn-head0",),
        }
        low_reward_params = {
            **high_reward_params,
            "depth_layer": 24,
            "depth_layers": (24,),
            "width_targets": ("mlp",),
            "width_target_family": "mlp",
            "width_layer_index": 24,
            "width_group_ids": ("layer24-mlp-channel0",),
        }
        rejected = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="reject",
            params=high_reward_params,
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="FAIL",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            failure_details={"classification": "quality_gate_rejection", "category": "quality_gate"},
        )
        high_reward = replace(
            rejected,
            trial_number=2,
            candidate_id="high-reward",
            benchmark_score=0.95,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            finalist_candidate=True,
            failure_details={},
        )
        low_reward_reject = replace(rejected, trial_number=3, candidate_id="low-reward-reject", params=low_reward_params)
        low_reward_pass = replace(
            high_reward,
            trial_number=4,
            candidate_id="low-reward-pass",
            params=low_reward_params,
            benchmark_score=0.05,
            pareto_candidate=False,
            finalist_candidate=False,
        )
        report = qwen_report_with_trials(
            (rejected, high_reward, low_reward_reject, low_reward_pass),
            adaptive_search_weight_min_samples=1,
            adaptive_search_weight_hard_pruning_enabled=True,
            adaptive_search_weight_hard_prune_min_samples=1,
            adaptive_search_weight_hard_prune_reject_rate=0.5,
        )
        rows = {
            (row["dimension"], row["region"]): row
            for row in _adaptive_search_weight_rows(report)
        }

        self.assertGreater(
            rows[("width_target_family", "self_attn")]["current_weight"],
            rows[("width_target_family", "mlp")]["current_weight"],
        )
        self.assertNotEqual(rows[("width_target_family", "self_attn")]["action"], "prune")
        self.assertEqual(rows[("width_target_family", "self_attn")]["best_reward"], 0.95)

    def test_adaptive_search_weights_can_select_depth_count_and_layer(self):
        state = _AdaptiveSearchWeightState(
            QwenMultiObjectiveConfig(
                adaptive_search_weight_min_samples=1,
                adaptive_search_weight_reward_weight=2.0,
                adaptive_search_weight_reject_weight=0.75,
                adaptive_search_weight_coverage_weight=0.0,
                adaptive_search_weight_dimensions=("depth_removed_count", "depth_layer", "depth_bucket"),
            )
        )
        preferred = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="preferred",
            params={
                "depth_layer": 20,
                "depth_layers": (20,),
                "depth_removed_layer_count": 1,
                "width_keep_ratio": 1.0,
                "width_targets": ("self_attn", "mlp"),
            },
            benchmark_score=0.95,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
        )
        rejected = replace(
            preferred,
            trial_number=2,
            candidate_id="rejected",
            params={
                "depth_layer": 21,
                "depth_layers": (21, 22),
                "depth_removed_layer_count": 2,
                "width_keep_ratio": 1.0,
                "width_targets": ("self_attn", "mlp"),
            },
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="FAIL",
            pareto_candidate=False,
            failure_details={"classification": "quality_gate_rejection", "category": "quality_gate"},
        )
        state.observe(preferred)
        state.observe(rejected)

        trial = ScriptedTrial(
            float_choices={
                "depth_removed_layer_count__adaptive_weighted_unit": 0.5,
                "depth_layer__adaptive_weighted_unit": 0.5,
            }
        )
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=22,
                depth_layer_counts=(1, 2),
                width_keep_ratios=(0.90,),
                width_targets=("self_attn",),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer20-self_attn-head0", 20, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("layer21-self_attn-head0", 21, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("layer22-self_attn-head0", 22, "self_attn", 0),
                ),
            ),
            adaptive_search_state=state,
        )

        self.assertEqual(params["depth_removed_layer_count"], 1)
        self.assertEqual(params["depth_layer"], 20)
        self.assertIn("depth_removed_layer_count__adaptive_weighted_unit", trial.params)
        self.assertIn("depth_layer__adaptive_weighted_unit", trial.params)

    def test_adaptive_search_weight_dimensions_can_disable_depth_layer_weighting(self):
        state = _AdaptiveSearchWeightState(
            QwenMultiObjectiveConfig(
                adaptive_search_weight_min_samples=1,
                adaptive_search_weight_dimensions=("width_keep_ratio", "width_target_family", "width_group_layer"),
            )
        )
        state.observe(
            QwenMultiObjectiveTrialResult(
                trial_number=1,
                candidate_id="observed-depth",
                params={
                    "depth_layer": 20,
                    "depth_layers": (20,),
                    "depth_removed_layer_count": 1,
                    "width_keep_ratio": 0.9,
                    "width_targets": ("self_attn",),
                    "width_target_family": "self_attn",
                    "width_layer_index": 20,
                    "width_group_ids": ("layer20-self_attn-head0",),
                },
                benchmark_score=0.95,
                latency_p95_seconds=0.2,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
            )
        )

        trial = ScriptedTrial(
            int_choices={"depth_layer": 22},
            float_choices={"depth_layer__adaptive_weighted_unit": 0.0},
        )
        params = sample_qwen_multi_objective_params(
            trial,
            QwenMultiObjectiveSearchSpace(
                depth_layer_min=20,
                depth_layer_max=22,
                depth_layer_counts=(1,),
                width_keep_ratios=(0.90,),
                width_targets=("self_attn",),
                width_group_choices=(
                    QwenStructuredWidthGroupChoice("layer20-self_attn-head0", 20, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("layer21-self_attn-head0", 21, "self_attn", 0),
                    QwenStructuredWidthGroupChoice("layer22-self_attn-head0", 22, "self_attn", 0),
                ),
            ),
            adaptive_search_state=state,
        )

        self.assertEqual(params["depth_layer"], 22)
        self.assertIn("depth_layer", trial.params)
        self.assertNotIn("depth_layer__adaptive_weighted_unit", trial.params)

    def test_cli_accepts_adaptive_reject_controls_from_environment_and_args(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_ADAPTIVE_REJECT_LEARNING_ENABLED": "0",
                "SLM_QWEN_ADAPTIVE_REJECT_PRUNING_ENABLED": "1",
                "SLM_QWEN_ADAPTIVE_REJECT_MIN_SAMPLES": "7",
                "SLM_QWEN_ADAPTIVE_REJECT_CONFIDENCE_THRESHOLD": "0.7",
                "SLM_QWEN_ADAPTIVE_REJECT_MAX_BIAS_MULTIPLIER": "0.4",
            },
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "adaptive-env", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertFalse(config.adaptive_reject_learning_enabled)
        self.assertTrue(config.adaptive_reject_pruning_enabled)
        self.assertEqual(config.adaptive_reject_min_samples, 7)
        self.assertEqual(config.adaptive_reject_confidence_threshold, 0.7)
        self.assertEqual(config.adaptive_reject_max_bias_multiplier, 0.4)

        with mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(
                [
                    "--run-id",
                    "adaptive-cli",
                    "--deterministic-smoke",
                    "--enable-adaptive-reject-pruning",
                    "--adaptive-reject-min-samples",
                    "3",
                    "--adaptive-reject-confidence-threshold",
                    "0.6",
                    "--adaptive-reject-max-bias-multiplier",
                    "0.25",
                ]
            )

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertTrue(config.adaptive_reject_learning_enabled)
        self.assertTrue(config.adaptive_reject_pruning_enabled)
        self.assertEqual(config.adaptive_reject_min_samples, 3)
        self.assertEqual(config.adaptive_reject_confidence_threshold, 0.6)
        self.assertEqual(config.adaptive_reject_max_bias_multiplier, 0.25)

    def test_cli_accepts_adaptive_search_weight_controls_from_environment_and_args(self):
        with mock.patch.dict(
            "os.environ",
            {
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHTS_ENABLED": "0",
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_SAMPLES": "7",
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REWARD_WEIGHT": "1.25",
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REJECT_WEIGHT": "0.55",
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_EXPLORATION_WEIGHT": "0.45",
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_COVERAGE_WEIGHT": "0.35",
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_WEIGHT": "0.10",
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MAX_WEIGHT": "3.0",
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNING_ENABLED": "1",
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_MIN_SAMPLES": "11",
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_REJECT_RATE": "0.9",
                "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_DIMENSIONS": "depth_removed_count,width_keep_ratio",
            },
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "adaptive-search-env", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertFalse(config.adaptive_search_weights_enabled)
        self.assertEqual(config.adaptive_search_weight_min_samples, 7)
        self.assertEqual(config.adaptive_search_weight_reward_weight, 1.25)
        self.assertEqual(config.adaptive_search_weight_reject_weight, 0.55)
        self.assertEqual(config.adaptive_search_weight_exploration_weight, 0.45)
        self.assertEqual(config.adaptive_search_weight_coverage_weight, 0.35)
        self.assertEqual(config.adaptive_search_weight_min_weight, 0.10)
        self.assertEqual(config.adaptive_search_weight_max_weight, 3.0)
        self.assertTrue(config.adaptive_search_weight_hard_pruning_enabled)
        self.assertEqual(config.adaptive_search_weight_hard_prune_min_samples, 11)
        self.assertEqual(config.adaptive_search_weight_hard_prune_reject_rate, 0.9)
        self.assertEqual(config.adaptive_search_weight_dimensions, ("depth_removed_count", "width_keep_ratio"))

        with mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(
                [
                    "--run-id",
                    "adaptive-search-cli",
                    "--deterministic-smoke",
                    "--adaptive-search-weight-min-samples",
                    "3",
                    "--adaptive-search-weight-reward-weight",
                    "1.5",
                    "--adaptive-search-weight-reject-weight",
                    "0.6",
                    "--adaptive-search-weight-exploration-weight",
                    "0.4",
                    "--adaptive-search-weight-coverage-weight",
                    "0.3",
                    "--adaptive-search-weight-min-weight",
                    "0.15",
                    "--adaptive-search-weight-max-weight",
                    "2.75",
                    "--enable-adaptive-search-weight-hard-pruning",
                    "--adaptive-search-weight-hard-prune-min-samples",
                    "9",
                    "--adaptive-search-weight-hard-prune-reject-rate",
                    "0.88",
                    "--adaptive-search-weight-dimensions",
                    "depth_layer,width_group_layer",
                ]
            )

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertTrue(config.adaptive_search_weights_enabled)
        self.assertEqual(config.adaptive_search_weight_min_samples, 3)
        self.assertEqual(config.adaptive_search_weight_reward_weight, 1.5)
        self.assertEqual(config.adaptive_search_weight_reject_weight, 0.6)
        self.assertEqual(config.adaptive_search_weight_exploration_weight, 0.4)
        self.assertEqual(config.adaptive_search_weight_coverage_weight, 0.3)
        self.assertEqual(config.adaptive_search_weight_min_weight, 0.15)
        self.assertEqual(config.adaptive_search_weight_max_weight, 2.75)
        self.assertTrue(config.adaptive_search_weight_hard_pruning_enabled)
        self.assertEqual(config.adaptive_search_weight_hard_prune_min_samples, 9)
        self.assertEqual(config.adaptive_search_weight_hard_prune_reject_rate, 0.88)
        self.assertEqual(config.adaptive_search_weight_dimensions, ("depth_layer", "width_group_layer"))

    def test_adaptive_reject_artifacts_markdown_mlflow_and_prometheus_outputs(self):
        rejected = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="reject",
            params={
                "depth_layer": 20,
                "depth_layers": (20,),
                "depth_removed_layer_count": 1,
                "width_keep_ratio": 0.90,
                "width_targets": ("mlp",),
                "width_target_family": "mlp",
                "width_layer_index": 20,
                "width_group_ids": ("layer20-mlp-channel0",),
            },
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="FAIL",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            failure_details={"classification": "quality_gate_rejection", "category": "quality_gate"},
        )
        report = qwen_report_with_trials(
            (rejected,),
            adaptive_reject_min_samples=1,
            adaptive_reject_confidence_threshold=1.0,
        )

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            _write_reports(output_dir, report, ())
            summary = json.loads((output_dir / "qwen-adaptive-reject-learning-summary.json").read_text(encoding="utf-8"))
            with (output_dir / "qwen-adaptive-reject-distribution.csv").open(encoding="utf-8") as handle:
                csv_rows = list(csv.DictReader(handle))
            markdown = (output_dir / "qwen-finalist-summary.md").read_text(encoding="utf-8")
            metrics = _mlflow_summary_metrics(output_dir, report)
            prometheus = _prometheus_metrics(output_dir, report)

        self.assertEqual(summary["schema_version"], "qwen-adaptive-reject-learning-v1")
        self.assertEqual(summary["biased_region_count"], len(summary["distribution"]))
        self.assertTrue(any(row["dimension"] == "width_group_id" for row in csv_rows))
        self.assertIn("## Adaptive Reject Learning", markdown)
        self.assertEqual(metrics["adaptive.reject_learning.enabled"], 1.0)
        self.assertEqual(metrics["adaptive.reject_learning.total_quality_gate_rejections"], 1.0)
        self.assertIn("slm_qwen_optimizer_adaptive_reject_learning_enabled 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_adaptive_reject_biased_regions", prometheus)
        self.assertIn('slm_qwen_optimizer_adaptive_reject_region_reject_rate{dimension="width_group_id"', prometheus)

    def test_adaptive_search_weight_artifacts_markdown_mlflow_and_prometheus_outputs(self):
        rejected = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="reject",
            params={
                "depth_layer": 20,
                "depth_layers": (20,),
                "depth_removed_layer_count": 1,
                "width_keep_ratio": 0.90,
                "width_targets": ("mlp",),
                "width_target_family": "mlp",
                "width_layer_index": 20,
                "width_group_ids": ("layer20-mlp-channel0",),
            },
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="FAIL",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            failure_details={"classification": "quality_gate_rejection", "category": "quality_gate"},
        )
        accepted = replace(
            rejected,
            trial_number=2,
            candidate_id="accepted",
            benchmark_score=0.8,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=True,
            finalist_candidate=True,
            failure_details={},
        )
        report = qwen_report_with_trials(
            (rejected, accepted),
            adaptive_search_weight_min_samples=1,
            adaptive_search_scope_identity={
                "model_id": "Qwen/Qwen2-1.5B",
                "search_space_hash": "abc123",
                "search_space_hash_prefix": "abc123",
                "adaptive_dimensions": ["depth_layer", "width_target_family"],
            },
        )

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            _write_reports(output_dir, report, ())
            summary = json.loads((output_dir / "qwen-adaptive-search-weights-summary.json").read_text(encoding="utf-8"))
            with (output_dir / "qwen-adaptive-search-weights.csv").open(encoding="utf-8") as handle:
                csv_rows = list(csv.DictReader(handle))
            markdown = (output_dir / "qwen-finalist-summary.md").read_text(encoding="utf-8")
            metrics = _mlflow_summary_metrics(output_dir, report)
            params = _mlflow_summary_params(report)
            prometheus = _prometheus_metrics(output_dir, report)
            payload = json.loads((output_dir / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))

        self.assertEqual(summary["schema_version"], "qwen-adaptive-search-weights-v1")
        self.assertEqual(summary["scope_identity"]["model_id"], "Qwen/Qwen2-1.5B")
        self.assertEqual(summary["scope_identity"]["search_space_hash"], "abc123")
        self.assertEqual(payload["adaptive_search_scope_identity"]["search_space_hash"], "abc123")
        self.assertEqual(summary["observed_region_count"], len(summary["distribution"]))
        self.assertTrue(any(row["dimension"] == "width_target_family" for row in csv_rows))
        self.assertIn("## Adaptive Search Weights", markdown)
        self.assertEqual(metrics["adaptive.search_weights.enabled"], 1.0)
        self.assertGreater(metrics["adaptive.search_weights.observed_region_count"], 0.0)
        self.assertEqual(params["adaptive_search_scope_model_id"], "Qwen/Qwen2-1.5B")
        self.assertEqual(params["adaptive_search_scope_search_space_hash"], "abc123")
        self.assertIn("slm_qwen_optimizer_adaptive_search_weights_enabled 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_adaptive_search_weight_damped_regions", prometheus)
        self.assertIn('slm_qwen_optimizer_adaptive_search_region_current_weight{dimension="width_target_family"', prometheus)

    def test_masked_quality_runtime_error_is_classified_and_logged_as_pruning_exception(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.90,
            "width_targets": ("mlp",),
            "width_group_ids": ("layer20-mlp-channel0",),
            "width_target_family": "mlp",
            "width_layer_index": 20,
            "width_group_count": 1,
            "recipe_id": "broken-pruning-recipe",
        }
        stderr = io.StringIO()

        with mock.patch("sys.stderr", stderr):
            report = run_qwen_multi_objective_trial(
                10,
                params,
                QwenMultiObjectiveConfig(
                    run_id="pruning-runtime",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                ),
                resident_quality_evaluator=FakeResidentQualityEvaluator(
                    RuntimeError("mat1 and mat2 shapes cannot be multiplied")
                ),
            )

        self.assertEqual(report.state, "FAIL")
        self.assertEqual(report.failure_details["classification"], "pruning_runtime_exception")
        self.assertEqual(report.failure_details["category"], "pruning_runtime")
        self.assertEqual(report.failure_details["trial_number"], 10)
        self.assertEqual(report.failure_details["candidate_id"], report.candidate_id)
        self.assertEqual(report.failure_details["recipe_id"], "broken-pruning-recipe")
        self.assertEqual(report.failure_details["width_target_family"], "mlp")
        self.assertEqual(report.failure_details["width_group_ids"], ["layer20-mlp-channel0"])
        self.assertIn("Traceback", report.failure_details["traceback"])
        self.assertEqual(report.metrics["failure.pruning_runtime_exception"], 1.0)
        self.assertEqual(report.metrics["failure.category.pruning_runtime"], 1.0)
        stderr_lines = [json.loads(line) for line in stderr.getvalue().splitlines()]
        pruning_events = [line for line in stderr_lines if line["event"] == "qwen_pruning_runtime_exception"]
        self.assertEqual(len(pruning_events), 1)
        self.assertEqual(pruning_events[0]["category"], "pruning_runtime")
        self.assertEqual(pruning_events[0]["trial_number"], 10)

    def test_quality_search_cuda_oom_is_classified_as_model_optimization_runtime_failure(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.90,
            "width_targets": ("mlp",),
            "width_group_ids": ("layer20-mlp-channel0",),
            "width_target_family": "mlp",
            "width_layer_index": 20,
            "width_group_count": 1,
            "recipe_id": "cuda-oom-recipe",
        }
        stderr = io.StringIO()

        with mock.patch("sys.stderr", stderr):
            report = run_qwen_multi_objective_trial(
                11,
                params,
                QwenMultiObjectiveConfig(
                    run_id="model-optimization-runtime",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                ),
                resident_quality_evaluator=FakeResidentQualityEvaluator(RuntimeError("CUDA out of memory")),
            )

        self.assertEqual(report.state, "FAIL")
        self.assertEqual(report.failure_details["classification"], "model_optimization_runtime_failure")
        self.assertEqual(report.failure_details["category"], "model_optimization_runtime")
        self.assertEqual(report.metrics["failure.pruning_runtime_exception"], 0.0)
        self.assertEqual(report.metrics["failure.category.model_optimization_runtime"], 1.0)
        stderr_lines = [json.loads(line) for line in stderr.getvalue().splitlines()]
        self.assertTrue(any(line["event"] == "qwen_trial_failure" for line in stderr_lines))
        self.assertFalse(any(line["event"] == "qwen_pruning_runtime_exception" for line in stderr_lines))

    def test_unknown_quality_search_failure_is_classified_as_model_optimization_runtime_failure(self):
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.90,
            "width_targets": ("self_attn",),
            "width_group_ids": ("layer20-self-attn-channel0",),
            "recipe_id": "generic-runtime-recipe",
        }
        stderr = io.StringIO()

        with mock.patch("sys.stderr", stderr):
            report = run_qwen_multi_objective_trial(
                12,
                params,
                QwenMultiObjectiveConfig(
                    run_id="unknown-model-optimization-runtime",
                    device="cpu",
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                ),
                resident_quality_evaluator=FakeResidentQualityEvaluator(RuntimeError("temporary evaluator fault")),
            )

        self.assertEqual(report.state, "FAIL")
        self.assertEqual(report.failure_details["classification"], "model_optimization_runtime_failure")
        self.assertEqual(report.failure_details["category"], "model_optimization_runtime")
        self.assertEqual(report.metrics["failure.pruning_runtime_exception"], 0.0)
        stderr_lines = [json.loads(line) for line in stderr.getvalue().splitlines()]
        self.assertFalse(any(line["event"] == "qwen_pruning_runtime_exception" for line in stderr_lines))

    def test_architecture_hash_label_is_stable_and_distinguishes_width_selection(self):
        def run_trial(trial_number, width_group_ids):
            with mock.patch(
                "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
                return_value=fake_quality_report(0.01),
            ):
                return run_qwen_multi_objective_trial(
                    trial_number,
                    {
                        "depth_layer": 20,
                        "depth_layers": (20,),
                        "depth_removed_layer_count": 1,
                        "width_keep_ratio": 0.95,
                        "width_targets": ("mlp", "self_attn"),
                        "width_group_ids": width_group_ids,
                        "recipe_id": "test",
                    },
                    QwenMultiObjectiveConfig(
                        run_id="width",
                        device="cpu",
                        materialization_policy=MATERIALIZATION_POLICY_LEAN,
                        width_pruning_group_map_hash="group-map-hash",
                    ),
                )

        first = run_trial(2, ("layer0.self_attn.head0",))
        repeated = run_trial(1178, ("layer0.self_attn.head0",))
        changed = run_trial(1179, ("layer0.self_attn.head1",))

        self.assertEqual(first.architecture_hash, repeated.architecture_hash)
        self.assertEqual(first.architecture_hash_suffix, repeated.architecture_hash_suffix)
        self.assertNotEqual(first.architecture_hash_suffix, changed.architecture_hash_suffix)
        self.assertEqual(first.candidate_id, f"trial-0002-{first.architecture_hash[-7:]}")
        self.assertEqual(repeated.candidate_id, f"trial-1178-{first.architecture_hash[-7:]}")
        self.assertEqual(first.recipe["architecture_hash"], first.architecture_hash)
        self.assertEqual(first.architecture_descriptor["schema_version"], "qwen-architecture-changes-v1")
        self.assertEqual(first.architecture_descriptor["width_group_ids"], ["layer0.self_attn.head0"])

    def test_trial_mlflow_persists_architecture_hash_and_descriptor(self):
        fake_run = mock.MagicMock()
        fake_run.info.run_id = "mlflow-run"
        fake_run.__enter__.return_value = fake_run
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_params=mock.MagicMock(),
            log_metrics=mock.MagicMock(),
            set_tags=mock.MagicMock(),
            log_dict=mock.MagicMock(),
        )
        descriptor = {
            "schema_version": "qwen-architecture-changes-v1",
            "model_id": "Qwen/Qwen2-1.5B",
            "depth_layers": [20],
            "width_keep_ratio": 0.95,
        }

        with mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}):
            run_id = _log_trial_to_mlflow(
                QwenMultiObjectiveConfig(
                    run_id="trial-logging",
                    job_name="k8s-job-trial-logging",
                    mlflow_tracking_uri="http://mlflow",
                ),
                "trial-0002-abcdef0",
                {"width_keep_ratio": 0.95},
                {"objective.benchmark_score": 1.0},
                "s3://candidate",
                (),
                architecture={"hash": "123456789abcdef0", "hash_suffix": "abcdef0", "descriptor": descriptor},
                trial_number=2,
            )

        params = fake_mlflow.log_params.call_args.args[0]
        tags = fake_mlflow.set_tags.call_args.args[0]
        self.assertEqual(run_id, "mlflow-run")
        fake_mlflow.start_run.assert_called_once_with(run_id=None, run_name="trial-0002-abcdef0")
        self.assertEqual(params["architecture_hash"], "123456789abcdef0")
        self.assertEqual(params["architecture_hash_suffix"], "abcdef0")
        self.assertEqual(params["architecture.trial_number"], "2")
        self.assertEqual(params["optimizer.run_id"], "trial-logging")
        self.assertEqual(params["optimizer.job_name"], "k8s-job-trial-logging")
        self.assertEqual(tags["slm.architecture_hash"], "123456789abcdef0")
        self.assertEqual(tags["slm.run_id"], "trial-logging")
        self.assertEqual(tags["slm.job_name"], "k8s-job-trial-logging")
        self.assertEqual(tags["slm.trial.state"], "COMPLETE")
        self.assertEqual(tags["slm.trial.failed"], "false")
        fake_mlflow.log_dict.assert_called_once_with(descriptor, "architecture-descriptor.json")

    def test_trial_mlflow_params_use_canonical_values_and_skip_immutable_conflicts(self):
        tuple_slots = (
            {"slot": 1, "target_family": "self_attn", "layer_index": 6, "group_id": "layer6.self_attn.head9"},
            {"slot": 2, "target_family": "self_attn", "layer_index": 26, "group_id": "layer26.self_attn.head8"},
        )
        list_slots = [
            {"group_id": "layer6.self_attn.head9", "layer_index": 6, "slot": 1, "target_family": "self_attn"},
            {"group_id": "layer26.self_attn.head8", "layer_index": 26, "slot": 2, "target_family": "self_attn"},
        ]
        self.assertEqual(_mlflow_param_value(tuple_slots), _mlflow_param_value(list_slots))
        self.assertEqual(_mlflow_param_value((None, None)), _mlflow_param_value([None, None]))

        existing_run = types.SimpleNamespace(
            data=types.SimpleNamespace(
                params={
                    "trial.width_group_slots": _mlflow_param_value(tuple_slots),
                    "trial.width_group_scores": _mlflow_param_value((None, None)),
                    "trial.width_keep_ratio": "0.95",
                }
            )
        )
        fake_mlflow = types.SimpleNamespace(get_run=mock.MagicMock(return_value=existing_run))
        filtered = _mlflow_params_without_immutable_conflicts(
            fake_mlflow,
            "existing-run",
            {
                "trial.width_group_slots": list_slots,
                "trial.width_group_scores": [None, None],
                "trial.width_keep_ratio": "0.99",
                "trial.new_metric_context": ["benchmark"],
            },
        )

        self.assertEqual(filtered["trial.width_group_slots"], existing_run.data.params["trial.width_group_slots"])
        self.assertEqual(filtered["trial.width_group_scores"], existing_run.data.params["trial.width_group_scores"])
        self.assertNotIn("trial.width_keep_ratio", filtered)
        self.assertEqual(filtered["trial.new_metric_context"], '["benchmark"]')

    def test_trial_mlflow_logs_kd_loss_curve_history_and_artifact(self):
        class FakeMetric:
            def __init__(self, key, value, timestamp, step):
                self.key = key
                self.value = value
                self.timestamp = timestamp
                self.step = step

        fake_run = mock.MagicMock()
        fake_run.info.run_id = "mlflow-run"
        fake_run.__enter__.return_value = fake_run
        fake_client = mock.MagicMock()
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_params=mock.MagicMock(),
            log_metrics=mock.MagicMock(),
            set_tags=mock.MagicMock(),
            log_dict=mock.MagicMock(),
            tracking=types.SimpleNamespace(MlflowClient=mock.MagicMock(return_value=fake_client)),
        )

        with mock.patch.dict(
            sys.modules,
            {"mlflow": fake_mlflow, "mlflow.entities": types.SimpleNamespace(Metric=FakeMetric)},
        ):
            run_id = _log_trial_to_mlflow(
                QwenMultiObjectiveConfig(
                    run_id="trial-logging",
                    mlflow_tracking_uri="http://mlflow",
                    kd_mlflow_log_interval=2,
                ),
                "trial-0002-abcdef0",
                {"width_keep_ratio": 0.95},
                {"objective.benchmark_score": 1.0},
                "s3://candidate",
                (),
                kd_loss_curve=(0.9, 0.7, 0.5),
            )

        self.assertEqual(run_id, "mlflow-run")
        fake_client.log_batch.assert_called_once()
        _, kwargs = fake_client.log_batch.call_args
        self.assertFalse(kwargs["synchronous"])
        self.assertEqual([metric.key for metric in kwargs["metrics"]], ["kd.train_loss", "kd.train_loss"])
        self.assertEqual([metric.step for metric in kwargs["metrics"]], [2, 3])
        fake_mlflow.log_dict.assert_called_once()
        self.assertEqual(fake_mlflow.log_dict.call_args.args[1], "kd-loss-curve.json")
        tags = fake_mlflow.set_tags.call_args.args[0]
        self.assertEqual(tags["slm.kd.loss_curve.metric_history_logged"], "true")
        self.assertEqual(tags["slm.kd.loss_curve.artifact_logged"], "true")

    def test_baseline_mlflow_uses_job_local_run_name_and_traceability_tags(self):
        fake_run = mock.MagicMock()
        fake_run.__enter__.return_value = fake_run
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_params=mock.MagicMock(),
            log_metrics=mock.MagicMock(),
            set_tags=mock.MagicMock(),
        )

        with mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}):
            _log_baseline_to_mlflow(
                QwenMultiObjectiveConfig(
                    run_id="run-123",
                    job_name="job-123",
                    mlflow_tracking_uri="http://mlflow",
                ),
                {"baseline.latency_p95_seconds": 0.2},
            )

        fake_mlflow.start_run.assert_called_once_with(run_name="baseline-original")
        params = fake_mlflow.log_params.call_args.args[0]
        tags = fake_mlflow.set_tags.call_args.args[0]
        self.assertEqual(params["optimizer.run_id"], "run-123")
        self.assertEqual(params["optimizer.job_name"], "job-123")
        self.assertEqual(tags["slm.run_id"], "run-123")
        self.assertEqual(tags["slm.job_name"], "job-123")

    def test_quality_gate_failure_mlflow_tags_are_filterable(self):
        fake_run = mock.MagicMock()
        fake_run.info.run_id = "quality-run"
        fake_run.__enter__.return_value = fake_run
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_params=mock.MagicMock(),
            log_metrics=mock.MagicMock(),
            set_tags=mock.MagicMock(),
            log_dict=mock.MagicMock(),
        )
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "quality-reject",
        }

        with mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}):
            trial = run_qwen_multi_objective_trial(
                5,
                params,
                QwenMultiObjectiveConfig(
                    run_id="quality-reject",
                    materialization_policy=MATERIALIZATION_POLICY_LEAN,
                    mlflow_tracking_uri="http://mlflow",
                ),
                resident_quality_evaluator=FakeResidentQualityEvaluator(fake_rejected_quality_report()),
            )

        tags = fake_mlflow.set_tags.call_args.args[0]
        self.assertEqual(trial.state, "FAIL")
        self.assertEqual(trial.failure_details["classification"], "quality_gate_rejection")
        self.assertEqual(trial.failure_details["category"], "quality_gate")
        self.assertEqual(tags["slm.trial.state"], "FAIL")
        self.assertEqual(tags["slm.trial.failed"], "true")
        self.assertEqual(tags["slm.failure.classification"], "quality_gate_rejection")
        self.assertEqual(tags["slm.failure.category"], "quality_gate")
        fake_mlflow.log_dict.assert_any_call(trial.failure_details, "failure-details.json")

    def test_per_trial_kd_failure_mlflow_tags_are_filterable(self):
        fake_run = mock.MagicMock()
        fake_run.info.run_id = "kd-run"
        fake_run.__enter__.return_value = fake_run
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_params=mock.MagicMock(),
            log_metrics=mock.MagicMock(),
            set_tags=mock.MagicMock(),
            log_dict=mock.MagicMock(),
        )
        candidate_dir = Path(tempfile.gettempdir()) / "qwen-kd-failure-candidate"
        manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri="s3://candidate")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "kd-failure",
        }

        with mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=fake_quality_report(0.01),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._run_candidate_kd",
            side_effect=RuntimeError("kd optimizer failed"),
        ):
            trial = run_qwen_multi_objective_trial(
                6,
                params,
                QwenMultiObjectiveConfig(
                    run_id="kd-failure",
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_kd_enabled=True,
                    mlflow_tracking_uri="http://mlflow",
                ),
            )

        tags = fake_mlflow.set_tags.call_args.args[0]
        self.assertEqual(trial.state, "FAIL")
        self.assertEqual(trial.metrics["per_trial.kd.enabled"], 1.0)
        self.assertEqual(trial.metrics["per_trial.kd.ran"], 1.0)
        self.assertEqual(trial.metrics["per_trial.kd.failed"], 1.0)
        self.assertEqual(trial.metrics["per_trial.kd.skipped"], 0.0)
        self.assertEqual(trial.failure_details["stage"], "kd")
        self.assertEqual(trial.failure_details["classification"], "kd_failure")
        self.assertEqual(trial.failure_details["category"], "kd")
        self.assertEqual(tags["slm.trial.state"], "FAIL")
        self.assertEqual(tags["slm.trial.failed"], "true")
        self.assertEqual(tags["slm.failure.classification"], "kd_failure")
        self.assertEqual(tags["slm.failure.category"], "kd")
        fake_mlflow.log_dict.assert_any_call(trial.failure_details, "failure-details.json")

        report = qwen_report_with_trials(
            (trial,),
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            per_trial_kd_enabled=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            summary_metrics = _mlflow_summary_metrics(Path(directory), report)
        self.assertEqual(summary_metrics["summary.per_trial_kd_ran_count"], 1.0)
        self.assertEqual(summary_metrics["summary.per_trial_kd_failed_count"], 1.0)
        self.assertEqual(summary_metrics["summary.per_trial_kd_skipped_count"], 0.0)

    def test_per_trial_tinybenchmarks_failure_counts_attempted_failed_not_skipped(self):
        fake_run = mock.MagicMock()
        fake_run.info.run_id = "tinybench-run"
        fake_run.__enter__.return_value = fake_run
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_params=mock.MagicMock(),
            log_metrics=mock.MagicMock(),
            set_tags=mock.MagicMock(),
            log_dict=mock.MagicMock(),
        )
        candidate_dir = Path(tempfile.gettempdir()) / "qwen-tinybench-failure-candidate"
        manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri="s3://candidate")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        params = {
            "depth_layer": 20,
            "depth_layers": (20,),
            "depth_removed_layer_count": 1,
            "width_keep_ratio": 0.95,
            "width_targets": ("self_attn",),
            "recipe_id": "tinybench-failure",
        }

        def tinybenchmarks_runner(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.0,
                task_scores=(),
                raw_results_path=str(config.output_dir / "raw.json"),
                failure_modes=("tinybenchmarks runner failed",),
            )

        with mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=fake_quality_report(0.01),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ):
            trial = run_qwen_multi_objective_trial(
                7,
                params,
                QwenMultiObjectiveConfig(
                    run_id="tinybench-failure",
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_tinybenchmarks_enabled=True,
                    mlflow_tracking_uri="http://mlflow",
                ),
                tinybenchmarks_runner=tinybenchmarks_runner,
            )

        tags = fake_mlflow.set_tags.call_args.args[0]
        self.assertEqual(trial.state, "FAIL")
        self.assertEqual(trial.metrics["per_trial.tinybenchmarks.enabled"], 1.0)
        self.assertEqual(trial.metrics["per_trial.tinybenchmarks.ran"], 1.0)
        self.assertEqual(trial.metrics["per_trial.tinybenchmarks.failed"], 1.0)
        self.assertEqual(trial.metrics["per_trial.tinybenchmarks.skipped"], 0.0)
        self.assertEqual(trial.failure_details["stage"], "tinybenchmarks")
        self.assertEqual(trial.failure_details["classification"], "tinybenchmarks_failure")
        self.assertEqual(trial.failure_details["category"], "tinybenchmarks")
        self.assertEqual(tags["slm.trial.state"], "FAIL")
        self.assertEqual(tags["slm.trial.failed"], "true")
        self.assertEqual(tags["slm.failure.classification"], "tinybenchmarks_failure")
        self.assertEqual(tags["slm.failure.category"], "tinybenchmarks")
        fake_mlflow.log_dict.assert_any_call(trial.failure_details, "failure-details.json")

        report = qwen_report_with_trials(
            (trial,),
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            per_trial_tinybenchmarks_enabled=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            summary_metrics = _mlflow_summary_metrics(Path(directory), report)
        self.assertEqual(summary_metrics["summary.per_trial_tinybenchmarks_ran_count"], 1.0)
        self.assertEqual(summary_metrics["summary.per_trial_tinybenchmarks_failed_count"], 1.0)
        self.assertEqual(summary_metrics["summary.per_trial_tinybenchmarks_skipped_count"], 0.0)

    def test_quality_search_benchmark_text_does_not_override_failure_stage(self):
        classification, category = _classify_trial_failure("benchmark_iterations must be positive", stage="quality_search")

        self.assertEqual(classification, "model_optimization_runtime_failure")
        self.assertEqual(category, "model_optimization_runtime")

    def test_lean_multi_objective_requires_heldout_prompt_file_at_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "heldout_prompt_file is required"):
                run_qwen_multi_objective_optimization(
                    QwenMultiObjectiveConfig(
                        output_dir=Path(directory),
                        materialization_policy=MATERIALIZATION_POLICY_LEAN,
                        heldout_prompt_file=None,
                    ),
                    tinybenchmarks_runner=mock.MagicMock(),
                )

    def test_tinybenchmarks_prompt_source_clears_stale_heldout_prompt_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stale_prompt_file = root / "stale-heldout.txt"
            stale_prompt_file.write_text("stale file prompt\n", encoding="utf-8")
            split_source = root / "tinybench-prompts.json"
            split_source.write_text(
                json.dumps(
                    [
                        {"dataset": "mmlu", "prompt": f"mmlu split prompt {index}"}
                        for index in range(6)
                    ]
                ),
                encoding="utf-8",
            )
            resolved = _with_multi_objective_heldout_prompts(
                QwenMultiObjectiveConfig(
                    output_dir=root / "output",
                    prompt_source="tinybenchmarks",
                    heldout_prompt_file=stale_prompt_file,
                    tinybenchmarks_split_datasets=("mmlu",),
                    tinybenchmarks_split_source_file=split_source,
                    tinybenchmarks_split_ratios={"quality_proxy": 0.34, "kd": 0.33, "benchmark": 0.33},
                )
            )

        self.assertIsNone(resolved.heldout_prompt_file)
        self.assertNotIn("stale file prompt", resolved.heldout_prompts)
        self.assertTrue(all(prompt.startswith("mmlu split prompt") for prompt in resolved.heldout_prompts))

    def test_summary_mlflow_and_prometheus_metrics_include_lean_state(self):
        benchmark_contract = {
            "schema_version": "qwen-generation-benchmark-contract-v1",
            "prompt_hash": "abc123",
            "prompt_count": 2,
            "max_new_tokens": 64,
            "warmup_iterations": 1,
            "benchmark_iterations": 10,
            "requested_torch_dtype": "auto",
            "resolved_torch_dtype": "float16",
            "device": "cuda",
            "tokenizer_padding_side": "left",
            "generation_kwargs": {"pad_token_id": 151643},
            "latency_semantics": "per_microbatch_generation_complete",
        }
        trial = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="trial-0",
            params={"depth_layer": 20},
            benchmark_score=0.8,
            latency_p95_seconds=0.25,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
            search_gpu_device="0",
            search_worker_index=1,
            search_started_at=100.0,
            search_finished_at=160.0,
            search_latency_semantics="per_microbatch_generation_complete",
            benchmark_gpu_device="1",
            benchmark_started_at=10.0,
            benchmark_finished_at=20.0,
            pareto_finalist_retained=True,
            materialized=True,
            artifact_uri="s3://candidate",
            recipe={"candidate_id": "trial-0"},
            metrics={
                "search.latency_p50_seconds": 0.08,
                "search.latency_p95_seconds": 0.1,
                "search.tokens_per_second": 100.0,
                "search.benchmark_iterations": 2.0,
                "search.benchmark_warmup_iterations": 0.0,
                "search.generated_tokens": 640.0,
                "search.prompt_batch_size": 2.0,
                "search.prompt_batch_count": 1.0,
                "search.max_prompt_tokens": 24.0,
                "deployment.latency_p50_seconds": 0.2,
                "deployment.latency_p95_seconds": 0.25,
                "deployment.tokens_per_second": 80.0,
                "deployment.generated_tokens": 512.0,
                "deployment.gpu_memory_peak_mb": 4100.0,
                "deployment.gpu_memory_model_loaded_mb": 3900.0,
                "deployment.gpu_memory_model_load_delta_mb": 3800.0,
                "deployment.gpu_memory_generation_peak_delta_mb": 200.0,
                "deployment.gpu_memory_reserved_mb": 4200.0,
                "materialization.retained_artifact": 1.0,
                "materialization.worker_count": 2.0,
                "benchmark.worker_failed": 1.0,
                "quality.proxy_microbatch_count": 3.0,
                "quality.proxy_skipped_zero_token_microbatch_count": 1.0,
                "kd.started_at": 100.0,
                "kd.finished_at": 112.5,
                "kd.wall_clock_seconds": 12.5,
            },
            benchmark_contract=benchmark_contract,
            failure_details={
                "classification": "pruning_runtime_exception",
                "category": "pruning_runtime",
                "evidence_path": "/tmp/failure.json",
            },
        )
        report = QwenMultiObjectiveReport(
            run_id="summary",
            study_name="summary",
            directions=("maximize", "minimize"),
            trial_count=1,
            completed_count=1,
            failed_count=0,
            pareto_count=1,
            unique_candidate_count=1,
            duplicate_candidate_count=0,
            duplicate_pruned_count=0,
            pruned_count=0,
            exhausted_search_space=False,
            requested_duration_seconds=None,
            effective_duration_gate=None,
            stop_reason="trial_count_reached",
            wall_clock_seconds=1.0,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_top_k=3,
            search_gpu_devices=("0", "1"),
            search_parallelism=2,
            search_workers_per_gpu=2,
            baseline_gpu_devices=("0", "1"),
            baseline_max_parallelism=2,
            benchmark_gpu_devices=("1", "2"),
            benchmark_max_parallelism=2,
            finalist_materialization_parallelism=2,
            kd_gpu_devices=("0", "1"),
            baseline_benchmark_contract=benchmark_contract,
            pareto_finalist_top_k=1,
            kd_mode=KD_MODE_QWEN_TEACHER_STUDENT,
            kd_epochs=100,
            pareto_retained_count=1,
            pareto_skipped_count=0,
            extra_quality_finalist_count=0,
            latency_calibration_enabled=True,
            latency_calibration_count=3,
            min_free_disk_gb=50.0,
            run_parameters={
                "benchmark_iterations": 10,
                "benchmark_max_new_tokens": 64,
                "benchmark_torch_dtype": "auto",
                "search_benchmark_iterations": 2,
                "search_benchmark_warmup_iterations": 0,
                "search_benchmark_max_new_tokens": 16,
                "finalist_materialization_parallelism": 2,
                "kd_gpu_devices": ["0", "1"],
                "heldout_prompt_count": 2,
                "heldout_prompt_hash": "heldout-hash",
                "heldout_prompt_file": "/tmp/heldout.txt",
                "prompt_source": "tinybenchmarks",
                "kd_prompt_file": "",
                "kd_prompt_count": 3,
                "kd_prompt_hash": "kd-hash",
                "benchmark_prompt_file": "",
                "benchmark_prompt_count": 5,
                "benchmark_prompt_hash": "benchmark-hash",
                "tinybenchmarks_split_datasets": ["mmlu", "gsm8k"],
                "tinybenchmarks_split_dataset_weights": {"mmlu": 0.7, "gsm8k": 0.3},
                "tinybenchmarks_split_ratios": {"quality_proxy": 0.2, "kd": 0.3, "benchmark": 0.5},
                "tinybenchmarks_split_seed": 1729,
                "tinybenchmarks_split_version": "v1",
                "tinybenchmarks_split_source_file": "/tmp/tinybench-prompts.json",
                "tinybenchmarks_split_counts": {"quality_proxy": 2, "kd": 3, "benchmark": 5},
                "tinybenchmarks_split_counts_by_dataset": {
                    "mmlu": {"quality_proxy": 1, "kd": 2, "benchmark": 4},
                    "gsm8k": {"quality_proxy": 1, "kd": 1, "benchmark": 1},
                },
                "tinybenchmarks_eligible_counts_by_dataset": {"mmlu": 10, "gsm8k": 4},
            },
            trials=(trial,),
        )
        fake_run = mock.MagicMock()
        fake_run.__enter__.return_value = fake_run
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_params=mock.MagicMock(),
            log_metrics=mock.MagicMock(),
            log_artifact=mock.MagicMock(),
            set_tags=mock.MagicMock(),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}):
            report_path = Path(directory) / "qwen-multi-objective-report.json"
            report_path.write_text("{}", encoding="utf-8")
            _log_report_summary_to_mlflow(
                QwenMultiObjectiveConfig(
                    run_id="summary",
                    job_name="summary-job",
                    output_dir=Path(directory),
                    mlflow_tracking_uri="http://mlflow",
                ),
                report,
            )
            prometheus = _prometheus_metrics(Path(directory), report)

        payload = report.to_dict()
        params = fake_mlflow.log_params.call_args.args[0]
        metrics = fake_mlflow.log_metrics.call_args.args[0]
        tags = fake_mlflow.set_tags.call_args.args[0]
        fake_mlflow.start_run.assert_called_once_with(run_name="lean-summary")
        fake_mlflow.log_artifact.assert_any_call(str(report_path))
        self.assertEqual(params["optimizer.run_id"], "summary")
        self.assertEqual(params["trial.0.finalist_candidate"], "true")
        self.assertEqual(params["trial.0.search_gpu_device"], "0")
        self.assertEqual(params["trial.0.search_worker_index"], "1")
        self.assertEqual(params["trial.0.benchmark_gpu_device"], "1")
        self.assertEqual(params["trial.0.pareto_finalist_retained"], "true")
        self.assertEqual(params["trial.0.materialized"], "true")
        self.assertEqual(params["trial.0.artifact_uri"], "s3://candidate")
        self.assertEqual(params["trial.0.failure_classification"], "pruning_runtime_exception")
        self.assertNotIn("trial.0.failure_evidence_path", params)
        self.assertEqual(params["search_gpu_devices"], "0,1")
        self.assertEqual(params["search_parallelism"], "2")
        self.assertEqual(params["search_workers_per_gpu"], "2")
        self.assertEqual(params["search_worker_gpu_assignments"], '["0"]')
        self.assertEqual(params["search_worker_gpu_density"], '{"0":1}')
        self.assertEqual(params["baseline_gpu_devices"], "0,1")
        self.assertEqual(params["baseline_max_parallelism"], "2")
        self.assertEqual(params["benchmark_gpu_devices"], "1,2")
        self.assertEqual(params["benchmark_max_parallelism"], "2")
        self.assertEqual(params["finalist_materialization_parallelism"], "2")
        self.assertEqual(params["kd_gpu_devices"], "0,1")
        self.assertEqual(params["baseline_benchmark_contract_prompt_hash"], "abc123")
        self.assertEqual(params["heldout_prompt_count"], "2")
        self.assertEqual(params["heldout_prompt_hash"], "heldout-hash")
        self.assertEqual(params["heldout_prompt_file"], "/tmp/heldout.txt")
        self.assertEqual(params["prompt_source"], "tinybenchmarks")
        self.assertEqual(params["kd_prompt_count"], "3")
        self.assertEqual(params["kd_prompt_hash"], "kd-hash")
        self.assertEqual(params["benchmark_prompt_count"], "5")
        self.assertEqual(params["benchmark_prompt_hash"], "benchmark-hash")
        self.assertEqual(params["tinybenchmarks_split_datasets"], '["mmlu","gsm8k"]')
        self.assertEqual(params["tinybenchmarks_split_dataset_weights"], '{"gsm8k":0.3,"mmlu":0.7}')
        self.assertEqual(
            params["tinybenchmarks_split_ratios"],
            '{"benchmark":0.5,"kd":0.3,"quality_proxy":0.2}',
        )
        self.assertEqual(params["tinybenchmarks_split_seed"], "1729")
        self.assertEqual(params["tinybenchmarks_split_version"], "v1")
        self.assertEqual(params["tinybenchmarks_split_source_file"], "/tmp/tinybench-prompts.json")
        self.assertEqual(params["tinybenchmarks_split_counts"], '{"benchmark":5,"kd":3,"quality_proxy":2}')
        self.assertEqual(
            params["tinybenchmarks_split_counts_by_dataset"],
            '{"gsm8k":{"benchmark":1,"kd":1,"quality_proxy":1},"mmlu":{"benchmark":4,"kd":2,"quality_proxy":1}}',
        )
        self.assertEqual(params["tinybenchmarks_eligible_counts_by_dataset"], '{"gsm8k":4,"mmlu":10}')
        self.assertEqual(params["trial.0.benchmark_contract_prompt_hash"], "abc123")
        self.assertEqual(params["benchmark_equivalence.equivalent"], "true")
        self.assertEqual(params["pareto_finalist_top_k"], "1")
        self.assertEqual(params["exit.reason"], "completed_without_candidate_failures")
        self.assertEqual(params["exit.success_stop_reason"], "true")
        self.assertEqual(metrics["summary.finalist_count"], 1.0)
        self.assertEqual(metrics["summary.exit_code"], 0.0)
        self.assertEqual(metrics["summary.exit_classified_failure_count"], 0.0)
        self.assertEqual(metrics["summary.exit_unclassified_failure_count"], 0.0)
        self.assertEqual(metrics["summary.benchmark_equivalence_equivalent"], 1.0)
        self.assertEqual(metrics["summary.benchmark_equivalence_checked_candidate_count"], 1.0)
        self.assertEqual(metrics["summary.benchmark_equivalence_mismatch_count"], 0.0)
        self.assertEqual(metrics["summary.search_parallelism"], 1.0)
        self.assertEqual(metrics["summary.search_timed_trial_count"], 1.0)
        self.assertEqual(metrics["summary.search_trial_throughput_per_minute"], 1.0)
        self.assertEqual(metrics["summary.search_completed_trial_throughput_per_minute"], 1.0)
        self.assertEqual(metrics["summary.search_worker_wall_clock_total_seconds"], 60.0)
        self.assertEqual(metrics["summary.search_worker_wall_clock_mean_seconds"], 60.0)
        self.assertEqual(metrics["summary.search_worker_utilization_ratio"], 1.0)
        self.assertEqual(metrics["summary.search_latency_skipped_count"], 0.0)
        self.assertEqual(metrics["summary.search_active_worker_count"], 1.0)
        self.assertEqual(metrics["summary.search_active_gpu_count"], 1.0)
        self.assertEqual(metrics["summary.search_max_workers_per_gpu"], 1.0)
        self.assertEqual(metrics["summary.search_workers_per_gpu"], 2.0)
        self.assertEqual(metrics["summary.search_worker_assignment_count"], 1.0)
        self.assertEqual(metrics["summary.search_worker_gpu_density_max"], 1.0)
        self.assertEqual(metrics["summary.baseline_parallelism"], 2.0)
        self.assertEqual(metrics["summary.benchmark_parallelism"], 1.0)
        self.assertEqual(metrics["summary.finalist_materialization_parallelism_requested"], 2.0)
        self.assertEqual(metrics["summary.finalist_materialization_parallelism_effective"], 2.0)
        self.assertEqual(metrics["summary.materialization_worker_failed_count"], 0.0)
        self.assertEqual(metrics["summary.kd_gpu_device_count"], 2.0)
        self.assertEqual(metrics["summary.pareto_retained_count"], 1.0)
        self.assertEqual(metrics["summary.pareto_skipped_count"], 0.0)
        self.assertEqual(metrics["summary.benchmark_worker_failed_count"], 1.0)
        self.assertEqual(metrics["summary.kd.timed_finalist_count"], 1.0)
        self.assertEqual(metrics["summary.kd.wall_clock_total_seconds"], 12.5)
        self.assertEqual(payload["kd_timing_summary"]["wall_clock_total_seconds"], 12.5)
        self.assertEqual(payload["search_throughput_summary"]["trial_throughput_per_minute"], 1.0)
        self.assertEqual(payload["search_throughput_summary"]["active_worker_count"], 1)
        self.assertEqual(payload["search_worker_density_summary"][0]["gpu_device"], "0")
        self.assertEqual(payload["search_worker_density_summary"][0]["worker_count"], 1)
        self.assertEqual(payload["search_worker_utilization_summary"][0]["worker_index"], 1)
        self.assertEqual(payload["search_worker_utilization_summary"][0]["worker_wall_clock_seconds"], 60.0)
        self.assertEqual(payload["trials"][0]["kd_timing"]["kd.wall_clock_seconds"], 12.5)
        self.assertTrue(payload["benchmark_equivalence_summary"]["equivalent"])
        self.assertEqual(payload["baseline_benchmark_contract"]["prompt_hash"], "abc123")
        self.assertEqual(payload["run_parameters"]["heldout_prompt_count"], 2)
        self.assertEqual(payload["run_parameters"]["heldout_prompt_hash"], "heldout-hash")
        self.assertEqual(payload["trials"][0]["benchmark_contract"]["prompt_hash"], "abc123")
        self.assertEqual(
            payload["generation_latency_summary"][0]["latency_semantics"],
            "per_microbatch_generation_complete",
        )
        self.assertEqual(payload["search_workers_per_gpu"], 2)
        self.assertEqual(payload["search_worker_gpu_assignments"], ["0"])
        self.assertEqual(payload["search_worker_gpu_density"], {"0": 1})
        self.assertIn("slm_qwen_optimizer_search_workers_per_gpu 2.0", prometheus)
        self.assertIn('slm_qwen_optimizer_search_worker_gpu_assignment{worker_index="0",gpu_device="0"} 1.0', prometheus)
        self.assertEqual(payload["generation_latency_summary"][0]["max_tokens"], 16)
        self.assertEqual(payload["generation_latency_summary"][0]["benchmark_iterations"], 2)
        self.assertEqual(payload["generation_latency_summary"][0]["benchmark_warmup_iterations"], 0)
        self.assertEqual(payload["generation_latency_summary"][0]["generated_tokens"], 640)
        self.assertTrue(
            any(
                item["latency_source"] == "search"
                and item["latency_semantics"] == "per_microbatch_generation_complete"
                for item in payload["generation_latency_summary"]
            )
        )
        self.assertTrue(
            any(
                item["latency_source"] == "deployment"
                and item["quantile"] == "0.95"
                and item["generated_tokens"] == 512
                for item in payload["generation_latency_summary"]
            )
        )
        self.assertEqual(tags["slm.run_status"], "completed")
        self.assertEqual(tags["slm.run_id"], "summary")
        self.assertEqual(tags["slm.job_name"], "summary-job")
        self.assertEqual(tags["slm.failed_count"], "0")
        self.assertEqual(tags["slm.exit.code"], "0")
        self.assertEqual(tags["slm.exit.reason"], "completed_without_candidate_failures")
        self.assertEqual(metrics["summary.pruning_runtime_exception_count"], 1.0)
        self.assertEqual(metrics["summary.quality_gate_rejection_count"], 0.0)
        self.assertIn("slm_qwen_optimizer_generation_latency_seconds", prometheus)
        self.assertIn(
            'latency_source="search",latency_semantics="per_microbatch_generation_complete",'
            'quantile="0.95",max_tokens="16",benchmark_iterations="2",'
            'benchmark_warmup_iterations="0"',
            prometheus,
        )
        self.assertIn(
            'latency_source="deployment",latency_semantics="per_microbatch_generation_complete",'
            'quantile="0.95",max_tokens="64",benchmark_iterations="10",'
            'benchmark_warmup_iterations="1"',
            prometheus,
        )
        self.assertIn('generated_tokens="512"', prometheus)
        self.assertIn("slm_qwen_optimizer_generation_throughput_tokens_per_second", prometheus)
        self.assertIn("slm_qwen_optimizer_generation_latency_context", prometheus)
        self.assertIn("slm_qwen_optimizer_generation_latency_context{", prometheus)
        self.assertIn("slm_qwen_optimizer_generation_gpu_memory_megabytes", prometheus)
        self.assertIn('latency_source="deployment",memory_scope="model_loaded_allocator_current"', prometheus)
        self.assertIn("} 64.0", prometheus)
        self.assertIn("slm_qwen_optimizer_search_trial_throughput_per_minute 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_search_completed_trial_throughput_per_minute 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_search_worker_utilization_ratio 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_search_latency_skipped_total 0.0", prometheus)
        self.assertIn("slm_qwen_optimizer_quality_proxy_microbatches_total 3.0", prometheus)
        self.assertIn("slm_qwen_optimizer_quality_proxy_skipped_zero_token_microbatches_total 1.0", prometheus)
        self.assertIn(
            'slm_qwen_optimizer_trial_quality_proxy_microbatches{candidate_id="trial-0",trial_number="0",'
            'failure_classification="pruning_runtime_exception",failure_category="pruning_runtime"} 3.0',
            prometheus,
        )
        self.assertIn(
            'slm_qwen_optimizer_trial_quality_proxy_skipped_zero_token_microbatches{candidate_id="trial-0",'
            'trial_number="0",failure_classification="pruning_runtime_exception",'
            'failure_category="pruning_runtime"} 1.0',
            prometheus,
        )
        self.assertIn('slm_qwen_optimizer_search_gpu_worker_density{gpu_device="0"} 1.0', prometheus)
        self.assertIn('slm_qwen_optimizer_search_worker_trials{worker_index="1",gpu_device="0"} 1.0', prometheus)
        self.assertIn(
            'slm_qwen_optimizer_search_worker_wall_clock_seconds{worker_index="1",gpu_device="0"} 60.0',
            prometheus,
        )
        self.assertNotIn("slm_qwen_optimizer_trial_search_latency_p95_seconds", prometheus)
        self.assertNotIn("slm_qwen_optimizer_trial_deployment_latency_p95_seconds", prometheus)
        self.assertIn("slm_qwen_optimizer_benchmark_worker_failed 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_materialization_worker_failed 0.0", prometheus)
        self.assertIn("slm_qwen_optimizer_finalist_materialization_parallelism_requested 2.0", prometheus)
        self.assertIn("slm_qwen_optimizer_exit_code 0.0", prometheus)
        self.assertIn("slm_qwen_optimizer_benchmark_equivalence_equivalent 1.0", prometheus)
        self.assertIn("slm_qwen_optimizer_benchmark_equivalence_mismatches 0.0", prometheus)
        self.assertIn("slm_qwen_optimizer_exit_classified_failures 0.0", prometheus)
        self.assertIn("slm_qwen_optimizer_exit_unclassified_failures 0.0", prometheus)
        self.assertIn("slm_qwen_optimizer_kd_wall_clock_total_seconds 12.5", prometheus)
        self.assertIn("slm_qwen_optimizer_pruning_runtime_exceptions 1.0", prometheus)
        self.assertIn(
            'slm_qwen_optimizer_trial_failure_classifications{classification="pruning_runtime_exception",category="pruning_runtime"} 1.0',
            prometheus,
        )
        self.assertIn("slm_qwen_optimizer_disk_free_gb", prometheus)

    def test_deployment_latency_semantics_fall_back_to_search_when_deployment_latency_absent(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=7,
            candidate_id="search-only",
            params={"depth_layer": 12},
            benchmark_score=0.75,
            latency_p95_seconds=0.19,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            search_latency_semantics="per_microbatch_generation_complete",
            metrics={
                "search.latency_p95_seconds": 0.19,
                "search.prompt_batch_size": 4.0,
            },
        )

        self.assertEqual(_trial_deployment_latency_semantics(trial), "per_microbatch_generation_complete")

    def test_search_throughput_uses_duration_fallback_without_timestamps(self):
        trials = (
            QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="trial-0",
                params={},
                benchmark_score=0.8,
                latency_p95_seconds=0.2,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                search_gpu_device="0",
                search_worker_index=0,
                metrics={"search.wall_clock_seconds": 2.0},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=1,
                candidate_id="trial-1",
                params={},
                benchmark_score=0.7,
                latency_p95_seconds=0.3,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                search_gpu_device="0",
                search_worker_index=0,
                metrics={"search.wall_clock_seconds": 3.0},
            ),
        )
        summary = _search_throughput_summary(qwen_report_with_trials(trials, search_gpu_devices=("0",)))

        self.assertEqual(summary["timed_trial_count"], 2)
        self.assertEqual(summary["search_wall_clock_seconds"], 5.0)
        self.assertEqual(summary["worker_wall_clock_total_seconds"], 5.0)
        self.assertEqual(summary["trial_throughput_per_minute"], 24.0)
        self.assertEqual(summary["completed_trial_throughput_per_minute"], 24.0)
        self.assertEqual(summary["worker_utilization_ratio"], 1.0)

    def test_search_throughput_treats_duration_only_trials_as_serial_capacity(self):
        trials = (
            QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="trial-0",
                params={},
                benchmark_score=0.8,
                latency_p95_seconds=0.2,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"search.wall_clock_seconds": 2.0},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=1,
                candidate_id="trial-1",
                params={},
                benchmark_score=0.7,
                latency_p95_seconds=0.3,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"search.wall_clock_seconds": 3.0},
            ),
        )
        summary = _search_throughput_summary(
            qwen_report_with_trials(trials, search_gpu_devices=("0", "1"), search_parallelism=2)
        )

        self.assertEqual(summary["search_parallelism"], 2)
        self.assertEqual(summary["active_worker_count"], 0)
        self.assertEqual(summary["search_wall_clock_seconds"], 5.0)
        self.assertEqual(summary["worker_wall_clock_total_seconds"], 5.0)
        self.assertEqual(summary["worker_utilization_ratio"], 1.0)

    def test_search_throughput_treats_duration_only_worker_index_trials_as_serial_capacity(self):
        trials = tuple(
            QwenMultiObjectiveTrialResult(
                trial_number=index,
                candidate_id=f"trial-{index}",
                params={},
                benchmark_score=0.8,
                latency_p95_seconds=0.2,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                search_gpu_device=str(index),
                search_worker_index=index,
                metrics={"search.wall_clock_seconds": 5.0},
            )
            for index in range(2)
        )
        summary = _search_throughput_summary(
            qwen_report_with_trials(trials, search_gpu_devices=("0", "1"), search_parallelism=2)
        )

        self.assertEqual(summary["search_parallelism"], 2)
        self.assertEqual(summary["active_worker_count"], 2)
        self.assertEqual(summary["active_gpu_count"], 2)
        self.assertEqual(summary["search_wall_clock_seconds"], 10.0)
        self.assertEqual(summary["worker_wall_clock_total_seconds"], 10.0)
        self.assertEqual(summary["worker_utilization_ratio"], 1.0)

    def test_search_throughput_uses_workers_per_gpu_in_utilization_denominator(self):
        trials = tuple(
            QwenMultiObjectiveTrialResult(
                trial_number=index,
                candidate_id=f"trial-{index}",
                params={},
                benchmark_score=0.8,
                latency_p95_seconds=0.2,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                search_gpu_device=str(index // 2),
                search_worker_index=index,
                search_started_at=0.0,
                search_finished_at=10.0,
                metrics={"search.wall_clock_seconds": 10.0},
            )
            for index in range(4)
        )
        summary = _search_throughput_summary(
            qwen_report_with_trials(
                trials,
                search_gpu_devices=("0", "1"),
                search_parallelism=4,
                search_workers_per_gpu=2,
            )
        )

        self.assertEqual(summary["timed_trial_count"], 4)
        self.assertEqual(summary["search_parallelism"], 4)
        self.assertEqual(summary["active_worker_count"], 4)
        self.assertEqual(summary["active_gpu_count"], 2)
        self.assertEqual(summary["max_workers_per_gpu"], 2)
        self.assertEqual(summary["search_wall_clock_seconds"], 10.0)
        self.assertEqual(summary["worker_wall_clock_total_seconds"], 40.0)
        self.assertEqual(summary["worker_utilization_ratio"], 1.0)

    def test_final_report_summary_sections_include_performance_operational_and_markdown(self):
        baseline_metrics = {
            "baseline.tinybenchmarks.composite_score": 1.0,
            "baseline.latency_p95_seconds": 0.5,
            "baseline.tokens_per_second": 100.0,
            "baseline.heldout_loss": 1.2,
            "baseline.perplexity": 3.4,
            "baseline.tinybenchmarks.wall_clock_seconds": 4.0,
        }
        benchmark_contract = {
            "prompt_hash": "summary-contract",
            "prompt_count": 2,
            "max_new_tokens": 64,
            "warmup_iterations": 1,
            "benchmark_iterations": 10,
            "requested_torch_dtype": "auto",
            "resolved_torch_dtype": "float16",
            "device": "cuda",
            "tokenizer_padding_side": "left",
            "generation_kwargs": {"pad_token_id": 151643},
            "latency_semantics": "per_microbatch_generation_complete",
        }
        pareto_trial = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="pareto-attn",
            params={
                "depth_layers": (20,),
                "width_keep_ratio": 0.95,
                "width_targets": ("self_attn",),
                "width_target_family": "self_attn",
                "width_group_count": 1,
                "width_group_ids": ("layer20-self_attn-head0",),
            },
            benchmark_score=0.9,
            latency_p95_seconds=0.25,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
            pareto_finalist_retained=True,
            finalist_selection_mode=FINALIST_SELECTION_THROUGHPUT_FIRST,
            finalist_selection_reason="pareto",
            materialized=True,
            search_gpu_device="0",
            search_worker_index=0,
            search_started_at=10.0,
            search_finished_at=11.0,
            metrics={
                "tinybenchmarks.composite_score": 0.9,
                "search.latency_p95_seconds": 0.31,
                "deployment.latency_p50_seconds": 0.22,
                "deployment.latency_p95_seconds": 0.25,
                "deployment.tokens_per_second": 80.0,
                "deployment.gpu_memory_peak_mb": 4100.0,
                "deployment.gpu_memory_model_loaded_mb": 3900.0,
                "deployment.gpu_memory_model_load_delta_mb": 3800.0,
                "deployment.gpu_memory_generation_peak_delta_mb": 200.0,
                "deployment.gpu_memory_reserved_mb": 4200.0,
                "deployment.load_time_seconds": 2.5,
                "benchmark.tokens_per_second": 80.0,
                "kd.loss_initial": 0.7,
                "kd.loss_final": 0.4,
                "kd.wall_clock_seconds": 12.0,
                "search.wall_clock_seconds": 1.0,
                "materialization.width_structural_tensor_surgery": 1.0,
                "materialization.latency_claim_ready": 1.0,
                "materialization.width_surgery_group_count": 1.0,
                "latency.calibration.search_to_deployment_error_seconds": -0.06,
                "latency.calibration.search_to_deployment_error_percent": -19.354839,
                "benchmark.started_at": 100.0,
                "benchmark.finished_at": 103.0,
            },
            benchmark_contract=benchmark_contract,
            architecture_hash="duplicate-profile",
        )
        topk_trial = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="topk-mlp",
            params={
                "depth_layers": (21,),
                "width_keep_ratio": 0.9,
                "width_targets": ("mlp",),
                "width_target_family": "mlp",
                "width_group_count": 1,
                "width_group_ids": ("layer21-mlp-channel0",),
            },
            benchmark_score=0.85,
            latency_p95_seconds=0.2,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
            extra_quality_finalist=True,
            finalist_selection_mode=FINALIST_SELECTION_THROUGHPUT_FIRST,
            finalist_selection_reason="top_k_throughput_first",
            materialized=True,
            search_gpu_device="1",
            search_worker_index=1,
            search_started_at=11.0,
            search_finished_at=13.0,
            metrics={
                "tinybenchmarks.composite_score": 0.85,
                "search.latency_p95_seconds": 0.24,
                "deployment.latency_p50_seconds": 0.18,
                "deployment.latency_p95_seconds": 0.2,
                "deployment.tokens_per_second": 90.0,
                "deployment.gpu_memory_peak_mb": 3900.0,
                "deployment.gpu_memory_model_loaded_mb": 3700.0,
                "deployment.gpu_memory_model_load_delta_mb": 3600.0,
                "deployment.gpu_memory_generation_peak_delta_mb": 180.0,
                "deployment.gpu_memory_reserved_mb": 4000.0,
                "deployment.load_time_seconds": 2.0,
                "benchmark.tokens_per_second": 90.0,
                "kd.loss_initial": 0.8,
                "kd.loss_final": 0.5,
                "kd.wall_clock_seconds": 10.0,
                "search.wall_clock_seconds": 2.0,
                "materialization.width_structural_tensor_surgery": 1.0,
                "materialization.latency_claim_ready": 1.0,
                "materialization.width_surgery_group_count": 1.0,
                "latency.calibration.search_to_deployment_error_seconds": -0.04,
                "latency.calibration.search_to_deployment_error_percent": -16.666667,
                "benchmark.started_at": 110.0,
                "benchmark.finished_at": 112.0,
            },
            benchmark_contract=benchmark_contract,
            architecture_hash="duplicate-profile",
        )
        failed_finalist = QwenMultiObjectiveTrialResult(
            trial_number=2,
            candidate_id="failed-finalist",
            params={
                "depth_layers": (22,),
                "width_keep_ratio": 0.9,
                "width_targets": ("mlp",),
                "width_target_family": "mlp",
                "width_group_count": 1,
                "width_group_ids": ("layer22-mlp-channel0",),
            },
            benchmark_score=0.99,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="FAIL",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
            pareto_finalist_retained=True,
            materialized=False,
            search_gpu_device="1",
            search_worker_index=1,
            search_started_at=13.0,
            search_finished_at=16.0,
            failure_modes=("finalist_materialization_failed",),
            failure_details={"classification": "materialization_failure", "category": "materialization"},
            metrics={"search.wall_clock_seconds": 3.0, "search.latency_skipped": 1.0},
            architecture_hash="failed-profile",
        )
        report = QwenMultiObjectiveReport(
            run_id="summary-report",
            study_name="summary-study",
            directions=("maximize", "minimize"),
            trial_count=3,
            completed_count=2,
            failed_count=1,
            pareto_count=2,
            unique_candidate_count=3,
            duplicate_candidate_count=1,
            duplicate_pruned_count=0,
            pruned_count=0,
            exhausted_search_space=False,
            requested_duration_seconds=None,
            effective_duration_gate=None,
            stop_reason="trial_count_reached",
            wall_clock_seconds=30.0,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_top_k=1,
            finalist_selection_mode=FINALIST_SELECTION_THROUGHPUT_FIRST,
            search_gpu_devices=(),
            search_parallelism=1,
            baseline_gpu_devices=("1", "2"),
            baseline_max_parallelism=2,
            benchmark_gpu_devices=("1", "2"),
            benchmark_max_parallelism=2,
            pareto_finalist_top_k=1,
            kd_mode=KD_MODE_QWEN_TEACHER_STUDENT,
            kd_epochs=300,
            pareto_retained_count=1,
            pareto_skipped_count=0,
            extra_quality_finalist_count=1,
            latency_calibration_enabled=True,
            latency_calibration_count=2,
            baseline_metrics=baseline_metrics,
            baseline_benchmark_contract=benchmark_contract,
            model_id="Qwen/Qwen2-1.5B",
            mlflow_experiment_name="qwen-summary",
            image_reference="slm-optimizer:test",
            width_search_parameters={"width_keep_ratios": [0.9, 0.95], "width_targets": ["self_attn", "mlp"]},
            run_parameters={
                "benchmark_iterations": 10,
                "benchmark_max_new_tokens": 64,
                "benchmark_torch_dtype": "auto",
                "search_benchmark_iterations": 2,
                "search_benchmark_warmup_iterations": 0,
                "search_benchmark_max_new_tokens": 16,
            },
            trials=(pareto_trial, topk_trial, failed_finalist),
        )

        with tempfile.TemporaryDirectory() as directory:
            _write_reports(Path(directory), report, ())
            payload = json.loads((Path(directory) / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))
            tradeoff = json.loads((Path(directory) / "qwen-ranked-tradeoff-table.json").read_text(encoding="utf-8"))
            with (Path(directory) / "qwen-multi-objective-trials.csv").open(encoding="utf-8") as handle:
                csv_rows = list(csv.DictReader(handle))
            markdown = (Path(directory) / "qwen-finalist-summary.md").read_text(encoding="utf-8")

        row = payload["finalist_performance_summary"][0]
        validation_row = payload["structural_materialization_validation_summary"][0]
        generation_rows = payload["generation_latency_summary"]
        finalist_ids = {row["candidate_id"] for row in payload["finalist_performance_summary"]}
        self.assertEqual(payload["baseline_performance_summary"]["tinybenchmarks_composite_score"], 1.0)
        self.assertEqual(payload["finalist_selection_mode"], FINALIST_SELECTION_THROUGHPUT_FIRST)
        self.assertEqual(payload["operational_summary"]["finalist_selection_mode"], FINALIST_SELECTION_THROUGHPUT_FIRST)
        self.assertNotIn("failed-finalist", finalist_ids)
        self.assertEqual(payload["finalist_failure_summary"][0]["candidate_id"], "failed-finalist")
        self.assertEqual(row["selection_mode"], FINALIST_SELECTION_THROUGHPUT_FIRST)
        self.assertEqual(row["selection_reason"], "pareto")
        self.assertEqual(row["accuracy_proportion_of_baseline"], 0.9)
        self.assertEqual(row["latency_proportion_of_baseline"], 0.5)
        self.assertEqual(row["latency_semantics"], "per_microbatch_generation_complete")
        self.assertEqual(row["generation_max_tokens"], 64)
        self.assertEqual(row["generation_benchmark_iterations"], 10)
        self.assertEqual(row["generation_benchmark_warmup_iterations"], 1)
        self.assertEqual(row["throughput_proportion_of_baseline"], 0.8)
        self.assertEqual(row["kd_knowledge_recovery_proportion"], 0.9)
        self.assertEqual(row["width_materialization"], "structural_tensor_surgery")
        self.assertTrue(row["latency_claim_ready"])
        self.assertEqual(row["deployment_latency_p50_seconds"], 0.22)
        self.assertEqual(row["deployment_gpu_memory_peak_mb"], 4100.0)
        self.assertEqual(row["deployment_gpu_memory_model_loaded_mb"], 3900.0)
        self.assertEqual(row["deployment_gpu_memory_generation_peak_delta_mb"], 200.0)
        self.assertEqual(row["deployment_gpu_memory_reserved_mb"], 4200.0)
        self.assertEqual(row["deployment_load_time_seconds"], 2.5)
        self.assertEqual(row["latency_calibration_error_percent"], -19.354839)
        self.assertEqual(validation_row["width_materialization"], "structural_tensor_surgery")
        self.assertTrue(validation_row["latency_claim_ready"])
        self.assertEqual(validation_row["latency_semantics"], "per_microbatch_generation_complete")
        self.assertEqual(validation_row["generation_max_tokens"], 64)
        self.assertEqual(validation_row["generation_benchmark_iterations"], 10)
        self.assertEqual(validation_row["generation_benchmark_warmup_iterations"], 1)
        self.assertEqual(validation_row["search_latency_p95_seconds"], 0.31)
        self.assertEqual(validation_row["deployment_latency_p95_seconds"], 0.25)
        self.assertEqual(validation_row["width_surgery_group_count"], 1.0)
        self.assertEqual(csv_rows[0]["latency_semantics"], "per_microbatch_generation_complete")
        self.assertEqual(csv_rows[0]["finalist_selection_mode"], FINALIST_SELECTION_THROUGHPUT_FIRST)
        self.assertEqual(csv_rows[0]["finalist_selection_reason"], "pareto")
        self.assertEqual(csv_rows[0]["generation_max_tokens"], "64")
        self.assertEqual(csv_rows[0]["generation_benchmark_iterations"], "10")
        self.assertEqual(csv_rows[0]["generation_benchmark_warmup_iterations"], "1")
        self.assertEqual(csv_rows[0]["search_generation_max_tokens"], "16")
        self.assertEqual(csv_rows[0]["search_generation_benchmark_iterations"], "2")
        self.assertEqual(csv_rows[0]["search_generation_benchmark_warmup_iterations"], "0")
        self.assertEqual(csv_rows[0]["deployment_generation_max_tokens"], "64")
        self.assertEqual(csv_rows[0]["deployment_generation_benchmark_iterations"], "10")
        self.assertEqual(csv_rows[0]["deployment_generation_benchmark_warmup_iterations"], "1")
        self.assertEqual(csv_rows[0]["deployment_gpu_memory_model_loaded_mb"], "3900.0")
        self.assertEqual(tradeoff[0]["width_materialization"], "structural_tensor_surgery")
        self.assertEqual(tradeoff[0]["selection_mode"], FINALIST_SELECTION_THROUGHPUT_FIRST)
        self.assertEqual(tradeoff[0]["selection_reason"], "pareto")
        self.assertTrue(tradeoff[0]["latency_claim_ready"])
        self.assertEqual(tradeoff[0]["latency_semantics"], "per_microbatch_generation_complete")
        self.assertEqual(tradeoff[0]["generation_max_tokens"], 64)
        self.assertEqual(tradeoff[0]["generation_benchmark_iterations"], 10)
        self.assertEqual(tradeoff[0]["generation_benchmark_warmup_iterations"], 1)
        self.assertEqual(tradeoff[0]["search_generation_max_tokens"], 16)
        self.assertEqual(tradeoff[0]["search_generation_benchmark_iterations"], 2)
        self.assertEqual(tradeoff[0]["search_generation_benchmark_warmup_iterations"], 0)
        self.assertEqual(tradeoff[0]["deployment_generation_max_tokens"], 64)
        self.assertEqual(tradeoff[0]["deployment_generation_benchmark_iterations"], 10)
        self.assertEqual(tradeoff[0]["deployment_generation_benchmark_warmup_iterations"], 1)
        self.assertEqual(tradeoff[0]["latency_calibration_error_percent"], -19.354839)
        self.assertTrue(
            any(
                item["latency_source"] == "deployment"
                and item["quantile"] == "0.95"
                and item["max_tokens"] == 64
                and item["benchmark_iterations"] == 10
                and item["benchmark_warmup_iterations"] == 1
                for item in generation_rows
            )
        )
        self.assertIn("attn", row["pruning_intervention"])
        self.assertIn("group_ids [layer20-self_attn-head0]", row["pruning_intervention"])
        self.assertNotIn("groups 1", row["pruning_intervention"])
        self.assertEqual(payload["exit_decision"]["exit_code"], 0)
        self.assertEqual(payload["exit_decision"]["reason"], "completed_with_classified_candidate_failures")
        self.assertEqual(payload["exit_decision"]["classified_failure_count"], 1)
        self.assertEqual(payload["exit_decision"]["unclassified_failure_count"], 0)
        self.assertEqual(
            payload["operational_summary"]["exit_decision"]["reason"],
            "completed_with_classified_candidate_failures",
        )
        self.assertEqual(payload["operational_summary"]["run_parameters"]["benchmark_iterations"], 10)
        self.assertEqual(payload["operational_summary"]["run_parameters"]["search_benchmark_iterations"], 2)
        self.assertEqual(payload["operational_summary"]["run_parameters"]["search_benchmark_warmup_iterations"], 0)
        self.assertEqual(payload["operational_summary"]["run_parameters"]["search_benchmark_max_new_tokens"], 16)
        self.assertEqual(payload["stage_timing_summary"]["kd_seconds"]["total_seconds"], 22.0)
        self.assertEqual(payload["search_throughput_summary"]["timed_trial_count"], 3)
        self.assertEqual(payload["search_throughput_summary"]["latency_skipped_count"], 1)
        self.assertEqual(payload["search_throughput_summary"]["active_worker_count"], 2)
        self.assertEqual(payload["search_throughput_summary"]["active_gpu_count"], 2)
        self.assertEqual(payload["search_throughput_summary"]["max_workers_per_gpu"], 1)
        self.assertEqual(payload["search_worker_density_summary"][1]["gpu_device"], "1")
        self.assertEqual(payload["search_worker_density_summary"][1]["trial_count"], 2)
        self.assertTrue(
            any("failed finalization" in note for note in payload["quality_assessment_summary"]["notes"])
        )
        self.assertIn("attn", markdown)
        self.assertIn("topk-mlp", markdown)
        self.assertIn("top_k_throughput_first", markdown)
        self.assertIn("Structural Materialization Validation", markdown)
        self.assertIn("Search Throughput Diagnostics", markdown)
        self.assertIn("skipped search latency benchmarks", markdown)
        self.assertIn("generation_complete", markdown)
        self.assertIn("deployment benchmark warmup iterations", markdown)
        self.assertIn("search proxy benchmark warmup iterations", markdown)
        self.assertIn("benchmark torch dtype policy", markdown)
        self.assertIn("Model loaded MB", markdown)
        self.assertIn("Max tokens", markdown)
        self.assertIn("structural_tensor_surgery", markdown)
        self.assertIn("Failed Finalists", markdown)
        self.assertIn("Exit Decision", markdown)
        self.assertIn("completed_with_classified_candidate_failures", markdown)
        self.assertIn("failed-finalist", markdown)

    def test_skipped_finalist_tinybenchmarks_do_not_use_proxy_accuracy(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="skipped-quality",
            params={"depth_layers": (20,), "width_keep_ratio": 0.95, "width_targets": ("self_attn",)},
            benchmark_score=0.99,
            latency_p95_seconds=0.25,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
            pareto_finalist_retained=True,
            materialized=True,
            metrics={
                "tinybenchmarks.skipped": 1.0,
                "tinybenchmarks.skipped_structural_manifest_loader": 1.0,
                "deployment.latency_p95_seconds": 0.25,
                "benchmark.tokens_per_second": 80.0,
            },
        )
        report = QwenMultiObjectiveReport(
            run_id="skipped-summary",
            study_name="skipped-summary",
            directions=("maximize", "minimize"),
            trial_count=1,
            completed_count=1,
            failed_count=0,
            pareto_count=1,
            unique_candidate_count=1,
            duplicate_candidate_count=0,
            duplicate_pruned_count=0,
            pruned_count=0,
            exhausted_search_space=False,
            requested_duration_seconds=None,
            effective_duration_gate=None,
            stop_reason="trial_count_reached",
            wall_clock_seconds=1.0,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_top_k=1,
            search_gpu_devices=(),
            search_parallelism=1,
            baseline_gpu_devices=(),
            baseline_max_parallelism=1,
            benchmark_gpu_devices=(),
            benchmark_max_parallelism=1,
            pareto_finalist_top_k=1,
            kd_mode=KD_MODE_QWEN_TEACHER_STUDENT,
            kd_epochs=300,
            pareto_retained_count=1,
            pareto_skipped_count=0,
            extra_quality_finalist_count=0,
            latency_calibration_enabled=False,
            latency_calibration_count=0,
            baseline_metrics={
                "baseline.tinybenchmarks.composite_score": 1.0,
                "baseline.latency_p95_seconds": 0.5,
                "baseline.tokens_per_second": 100.0,
            },
            trials=(trial,),
        )

        summary = report.to_dict()
        row = summary["finalist_performance_summary"][0]
        assessment = summary["quality_assessment_summary"]

        self.assertIsNone(row["accuracy"])
        self.assertIsNone(row["accuracy_proportion_of_baseline"])
        self.assertFalse(row["quality_validated"])
        self.assertIsNone(assessment["best_quality_retention_candidate_id"])
        self.assertTrue(any("lack validated finalist tinyBenchmarks" in note for note in assessment["notes"]))

    def test_pruning_intervention_summary_uses_group_number_and_channel_count(self):
        params = {
            "depth_layers": (3,),
            "width_keep_ratio": 0.99,
            "width_target_family": "mlp",
            "width_group_count": 2,
            "width_group_ids": ["layer3.mlp.channel12", "layer3.mlp.channel34"],
        }
        intervention = _pruning_intervention_summary_with_channel_counts(
            params,
            {"layer3.mlp.channel12": 2, "layer3.mlp.channel34": 1},
        )
        self.assertEqual(intervention, "depth layers 3; width mlp keep 0.99 groups 12 (2 ch), 34 (1 ch)")


class QwenBenchmarkIsolationTests(unittest.TestCase):
    def test_benchmark_isolation_mode_parsing_and_default(self):
        self.assertEqual(QwenMultiObjectiveConfig().benchmark_isolation_mode, BENCHMARK_ISOLATION_NONE)
        self.assertEqual(_parse_benchmark_isolation_mode("cache-clear"), BENCHMARK_ISOLATION_CACHE_CLEAR)
        self.assertEqual(_parse_benchmark_isolation_mode("FULL_UNLOAD"), BENCHMARK_ISOLATION_FULL_UNLOAD)
        with self.assertRaisesRegex(ValueError, "benchmark_isolation_mode"):
            _parse_benchmark_isolation_mode("process_restart")
        self.assertFalse(_should_apply_benchmark_isolation(QwenMultiObjectiveConfig(), trial_number=0))

    def test_benchmark_isolation_sampling_interval_and_rate_are_deterministic(self):
        interval_config = QwenMultiObjectiveConfig(
            run_id="isolation-interval",
            benchmark_isolation_mode=BENCHMARK_ISOLATION_CACHE_CLEAR,
            benchmark_isolation_interval_trials=2,
            benchmark_isolation_sample_rate=1.0,
        )
        self.assertTrue(_should_apply_benchmark_isolation(interval_config, trial_number=0))
        self.assertFalse(_should_apply_benchmark_isolation(interval_config, trial_number=1))
        self.assertTrue(_should_apply_benchmark_isolation(interval_config, trial_number=2))

        disabled_config = replace(interval_config, benchmark_isolation_sample_rate=0.0)
        self.assertFalse(_should_apply_benchmark_isolation(disabled_config, trial_number=0))

        sampled_config = replace(
            interval_config,
            run_id="isolation-sampled",
            benchmark_isolation_interval_trials=1,
            benchmark_isolation_sample_rate=0.5,
        )
        first = [_should_apply_benchmark_isolation(sampled_config, trial_number=index) for index in range(20)]
        second = [_should_apply_benchmark_isolation(sampled_config, trial_number=index) for index in range(20)]
        self.assertEqual(first, second)
        self.assertIn(True, first)
        self.assertIn(False, first)

    def test_per_trial_benchmark_isolation_metrics_are_recorded(self):
        quality_result = types.SimpleNamespace(
            failure_modes=(),
            accepted_count=1,
            base_heldout_loss=1.0,
            base_perplexity=2.7,
            wall_clock_seconds=1.0,
            candidates=(
                types.SimpleNamespace(
                    accepted=True,
                    loss_regression=0.0,
                    heldout_loss=1.0,
                    perplexity=2.7,
                    search_latency_p50_seconds=0.3,
                    search_latency_p95_seconds=0.4,
                    search_tokens_per_second=100.0,
                    search_benchmark_iterations=3,
                    search_benchmark_warmup_iterations=1,
                    search_generated_tokens=64,
                ),
            ),
        )
        candidate_manifest = types.SimpleNamespace(
            candidate_dir=Path("/tmp/candidate"),
            artifact_uri="s3://candidate",
            pruning={},
            quality={"loss_regression": 0.0},
            validation={"latency_claim_ready": True},
        )
        materialization_result = types.SimpleNamespace(
            materialized_count=1,
            skipped_candidates=(),
            candidates=(candidate_manifest,),
        )
        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p50_seconds=0.2,
                    latency_p95_seconds=0.25,
                    tokens_per_second=80.0,
                    generated_tokens=128,
                    gpu_memory_allocated_mb=1000.0,
                    gpu_memory_peak_mb=1200.0,
                    gpu_memory_model_loaded_mb=1100.0,
                    gpu_memory_model_load_delta_mb=1000.0,
                    gpu_memory_generation_peak_delta_mb=100.0,
                    gpu_memory_reserved_mb=1300.0,
                    load_time_seconds=1.0,
                    quality={"loss_regression": 0.0},
                    benchmark_contract={
                        "prompt_hash": "abc123",
                        "max_new_tokens": 16,
                        "benchmark_iterations": 3,
                        "warmup_iterations": 1,
                    },
                ),
            ),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=quality_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ), mock.patch.object(
            torch.cuda,
            "is_available",
            return_value=True,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._clear_cuda_cache_for_benchmark",
            return_value=(True, False),
        ) as clear_cuda_cache:
            result = run_qwen_multi_objective_trial(
                0,
                {
                    "depth_layers": (),
                    "width_keep_ratio": 1.0,
                    "width_targets": ("self_attn", "mlp"),
                    "width_group_ids": (),
                },
                QwenMultiObjectiveConfig(
                    run_id="isolation-trial",
                    output_dir=Path(directory),
                    device="cuda",
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_deployment_benchmark_mode=PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE,
                    benchmark_isolation_mode=BENCHMARK_ISOLATION_CACHE_CLEAR,
                    benchmark_isolation_interval_trials=1,
                    benchmark_isolation_sample_rate=1.0,
                    mlflow_tracking_uri=None,
                    min_free_disk_gb=0.0,
                ),
            )

        clear_cuda_cache.assert_called_once()
        self.assertEqual(result.benchmark_isolation_mode, BENCHMARK_ISOLATION_CACHE_CLEAR)
        self.assertTrue(result.benchmark_isolation_applied)
        self.assertEqual(result.metrics["benchmark.isolation.applied"], 1.0)
        self.assertEqual(result.metrics["benchmark.isolation.cache_clear"], 1.0)
        self.assertEqual(result.metrics["benchmark.isolation.full_unload"], 0.0)

    def test_cpu_benchmark_isolation_skips_cuda_cleanup_and_warmup(self):
        config = QwenMultiObjectiveConfig(
            run_id="isolation-cpu",
            device="cpu",
            benchmark_isolation_mode=BENCHMARK_ISOLATION_FULL_UNLOAD,
            benchmark_isolation_interval_trials=1,
            benchmark_isolation_sample_rate=1.0,
        )

        with mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._clear_cuda_cache_for_benchmark"
        ) as clear_cuda_cache:
            metrics = _benchmark_isolation_metrics(config, trial_number=0)

        clear_cuda_cache.assert_not_called()
        self.assertEqual(metrics["benchmark.isolation.applied"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.cache_clear"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.full_unload"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.warmup_ran"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.skipped_cpu_device"], 1.0)
        self.assertEqual(metrics["benchmark.isolation.skipped_cuda_unavailable"], 0.0)

    def test_auto_device_cpu_only_isolation_does_not_report_applied_metrics(self):
        config = QwenMultiObjectiveConfig(
            run_id="isolation-auto-cpu-only",
            device="auto",
            benchmark_isolation_mode=BENCHMARK_ISOLATION_CACHE_CLEAR,
            benchmark_isolation_interval_trials=1,
            benchmark_isolation_sample_rate=1.0,
        )

        with mock.patch.object(torch.cuda, "is_available", return_value=False), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._clear_cuda_cache_for_benchmark"
        ) as clear_cuda_cache:
            metrics = _benchmark_isolation_metrics(config, trial_number=0)

        clear_cuda_cache.assert_not_called()
        self.assertEqual(metrics["benchmark.isolation.applied"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.cache_clear"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.full_unload"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.cuda_available"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.warmup_ran"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.skipped_cpu_device"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.skipped_cuda_unavailable"], 1.0)
        self.assertEqual(metrics["benchmark.isolation.cleanup_failed"], 0.0)

        trial = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="trial-auto-cpu",
            params={"depth_layer": 20},
            benchmark_score=0.8,
            latency_p95_seconds=0.25,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            benchmark_isolation_mode=BENCHMARK_ISOLATION_CACHE_CLEAR,
            benchmark_isolation_applied=False,
            materialized=True,
            metrics=metrics,
        )
        report = QwenMultiObjectiveReport(
            run_id="isolation-auto-cpu-report",
            study_name="isolation-auto-cpu-report",
            directions=("maximize", "minimize"),
            trial_count=1,
            completed_count=1,
            failed_count=0,
            pareto_count=1,
            unique_candidate_count=1,
            duplicate_candidate_count=0,
            duplicate_pruned_count=0,
            pruned_count=0,
            exhausted_search_space=False,
            requested_duration_seconds=None,
            effective_duration_gate=None,
            stop_reason="trial_count_reached",
            wall_clock_seconds=1.0,
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            finalist_top_k=1,
            search_gpu_devices=(),
            search_parallelism=1,
            baseline_gpu_devices=(),
            baseline_max_parallelism=1,
            benchmark_gpu_devices=(),
            benchmark_max_parallelism=1,
            pareto_finalist_top_k=None,
            kd_mode=KD_MODE_DISABLED,
            kd_epochs=0,
            pareto_retained_count=1,
            pareto_skipped_count=0,
            extra_quality_finalist_count=0,
            latency_calibration_enabled=False,
            latency_calibration_count=0,
            benchmark_isolation_mode=BENCHMARK_ISOLATION_CACHE_CLEAR,
            trials=(trial,),
        )
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            summary_metrics = _mlflow_summary_metrics(output_dir, report)
            prometheus = _prometheus_metrics(output_dir, report)
        params = _mlflow_summary_params(report)
        self.assertEqual(summary_metrics["summary.benchmark_isolation_applied_count"], 0.0)
        self.assertEqual(summary_metrics["summary.benchmark_isolation_cache_clear_count"], 0.0)
        self.assertEqual(params["trial.0.benchmark_isolation_applied"], "false")
        self.assertIn("slm_qwen_optimizer_benchmark_isolation_applied 0.0", prometheus)
        self.assertIn("slm_qwen_optimizer_benchmark_isolation_cache_clear 0.0", prometheus)

    def test_cuda_cleanup_exception_clears_applied_isolation_metrics(self):
        config = QwenMultiObjectiveConfig(
            run_id="isolation-cuda-cleanup-failure",
            device="cuda",
            benchmark_isolation_mode=BENCHMARK_ISOLATION_FULL_UNLOAD,
            benchmark_isolation_interval_trials=1,
            benchmark_isolation_sample_rate=1.0,
        )

        with mock.patch.object(torch.cuda, "is_available", return_value=True), mock.patch.object(
            torch.cuda,
            "device",
            side_effect=RuntimeError("cuda context failed"),
        ):
            metrics = _benchmark_isolation_metrics(config, trial_number=0)

        self.assertEqual(metrics["benchmark.isolation.applied"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.cache_clear"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.full_unload"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.cuda_available"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.warmup_ran"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.skipped_cpu_device"], 0.0)
        self.assertEqual(metrics["benchmark.isolation.skipped_cuda_unavailable"], 1.0)
        self.assertEqual(metrics["benchmark.isolation.cleanup_failed"], 1.0)

    def test_benchmark_isolation_report_and_mlflow_output(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="trial-0",
            params={"depth_layer": 20},
            benchmark_score=0.8,
            latency_p95_seconds=0.25,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            benchmark_isolation_mode="FULL_UNLOAD",
            benchmark_isolation_applied=True,
            materialized=True,
            artifact_uri="s3://candidate",
            metrics={
                "benchmark.isolation.applied": 1.0,
                "benchmark.isolation.cache_clear": 1.0,
                "benchmark.isolation.full_unload": 1.0,
                "benchmark.isolation.interval_trials": 3.0,
                "benchmark.isolation.sample_rate": 0.5,
                "deployment.latency_p95_seconds": 0.25,
            },
            benchmark_contract={"prompt_hash": "abc123"},
        )
        report = QwenMultiObjectiveReport(
            run_id="isolation-report",
            study_name="isolation-report",
            directions=("maximize", "minimize"),
            trial_count=1,
            completed_count=1,
            failed_count=0,
            pareto_count=1,
            unique_candidate_count=1,
            duplicate_candidate_count=0,
            duplicate_pruned_count=0,
            pruned_count=0,
            exhausted_search_space=False,
            requested_duration_seconds=None,
            effective_duration_gate=None,
            stop_reason="trial_count_reached",
            wall_clock_seconds=1.0,
            materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
            finalist_top_k=1,
            search_gpu_devices=(),
            search_parallelism=1,
            baseline_gpu_devices=(),
            baseline_max_parallelism=1,
            benchmark_gpu_devices=(),
            benchmark_max_parallelism=1,
            pareto_finalist_top_k=None,
            kd_mode=KD_MODE_DISABLED,
            kd_epochs=0,
            pareto_retained_count=1,
            pareto_skipped_count=0,
            extra_quality_finalist_count=0,
            latency_calibration_enabled=False,
            latency_calibration_count=0,
            benchmark_isolation_mode="FULL_UNLOAD",
            benchmark_isolation_interval_trials=3,
            benchmark_isolation_sample_rate=0.5,
            run_parameters={
                "benchmark_iterations": 3,
                "benchmark_max_new_tokens": 16,
                "benchmark_isolation_mode": "FULL_UNLOAD",
                "benchmark_isolation_interval_trials": 3,
                "benchmark_isolation_sample_rate": 0.5,
            },
            trials=(trial,),
        )

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            _write_reports(output_dir, report, ())
            payload = json.loads((output_dir / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))
            with (output_dir / "qwen-multi-objective-trials.csv").open(encoding="utf-8") as handle:
                csv_row = next(csv.DictReader(handle))
            tradeoff = json.loads((output_dir / "qwen-ranked-tradeoff-table.json").read_text(encoding="utf-8"))
            prometheus = (output_dir / "qwen-optimizer-metrics.prom").read_text(encoding="utf-8")
            summary_metrics = _mlflow_summary_metrics(output_dir, report)

        params = _mlflow_summary_params(report)
        self.assertEqual(payload["benchmark_isolation_mode"], BENCHMARK_ISOLATION_FULL_UNLOAD)
        self.assertEqual(payload["run_parameters"]["benchmark_isolation_mode"], BENCHMARK_ISOLATION_FULL_UNLOAD)
        self.assertTrue(payload["trials"][0]["benchmark_isolation_applied"])
        self.assertEqual(csv_row["benchmark_isolation_mode"], BENCHMARK_ISOLATION_FULL_UNLOAD)
        self.assertEqual(csv_row["benchmark_isolation_applied"], "True")
        self.assertEqual(tradeoff[0]["benchmark_isolation_mode"], BENCHMARK_ISOLATION_FULL_UNLOAD)
        self.assertEqual(tradeoff[0]["benchmark_isolation_interval_trials"], 3.0)
        self.assertEqual(params["benchmark_isolation_mode"], BENCHMARK_ISOLATION_FULL_UNLOAD)
        self.assertEqual(params["trial.0.benchmark_isolation_mode"], BENCHMARK_ISOLATION_FULL_UNLOAD)
        self.assertEqual(params["trial.0.benchmark_isolation_applied"], "true")
        self.assertEqual(summary_metrics["summary.benchmark_isolation_applied_count"], 1.0)
        self.assertEqual(summary_metrics["summary.benchmark_isolation_full_unload_count"], 1.0)
        self.assertIn('slm_qwen_optimizer_benchmark_isolation_mode{mode="full_unload"} 1.0', prometheus)
        self.assertIn("slm_qwen_optimizer_benchmark_isolation_applied 1.0", prometheus)

    def test_trial_mlflow_records_benchmark_isolation_mode_and_application(self):
        fake_run = mock.MagicMock()
        fake_run.info.run_id = "trial-run"
        fake_run.__enter__.return_value = fake_run
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_params=mock.MagicMock(),
            log_metrics=mock.MagicMock(),
            set_tags=mock.MagicMock(),
        )

        with mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}):
            run_id = _log_trial_to_mlflow(
                QwenMultiObjectiveConfig(
                    run_id="isolation-mlflow",
                    benchmark_isolation_mode="cache-clear",
                    benchmark_isolation_interval_trials=2,
                    benchmark_isolation_sample_rate=0.5,
                    mlflow_tracking_uri="http://mlflow",
                ),
                "trial-0",
                {"depth_layer": 20},
                {"benchmark.isolation.applied": 1.0},
                "s3://candidate",
                (),
                trial_number=0,
            )

        params = fake_mlflow.log_params.call_args.args[0]
        tags = fake_mlflow.set_tags.call_args.args[0]
        self.assertEqual(run_id, "trial-run")
        self.assertEqual(params["benchmark.isolation_mode"], BENCHMARK_ISOLATION_CACHE_CLEAR)
        self.assertEqual(params["benchmark.isolation_interval_trials"], "2")
        self.assertEqual(params["benchmark.isolation_sample_rate"], "0.5")
        self.assertEqual(tags["slm.benchmark.isolation_mode"], BENCHMARK_ISOLATION_CACHE_CLEAR)
        self.assertEqual(tags["slm.benchmark.isolation_applied"], "true")

    def test_architecture_doc_records_benchmark_isolation_controls(self):
        doc_path = (
            Path(__file__).resolve().parents[1]
            / "docs"
            / "architecture"
            / "qwen-optimization-search-architecture.md"
        )
        doc = doc_path.read_text(encoding="utf-8")

        self.assertIn("| 0.6 | 2026-06-18 | Issue #417 / PR #425 |", doc)
        self.assertIn("Benchmark isolation controls", doc)
        self.assertIn("SLM_QWEN_BENCHMARK_ISOLATION_MODE", doc)
        self.assertIn("CPU-only", doc)
        self.assertIn("benchmark.isolation.applied", doc)


class QwenBaselineMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._heldout_prompt_tmp = tempfile.TemporaryDirectory()
        cls.heldout_prompt_file = Path(cls._heldout_prompt_tmp.name) / "heldout.txt"
        cls.heldout_prompt_file.write_text("baseline metrics heldout prompt\n", encoding="utf-8")
        cls._previous_heldout_prompt_env = os.environ.get("SLM_QWEN_HELDOUT_PROMPT_FILE")
        cls._previous_prompt_source_env = os.environ.get("SLM_QWEN_PROMPT_SOURCE")
        os.environ["SLM_QWEN_HELDOUT_PROMPT_FILE"] = str(cls.heldout_prompt_file)
        os.environ["SLM_QWEN_PROMPT_SOURCE"] = "prompt_file"

    @classmethod
    def tearDownClass(cls):
        if cls._previous_heldout_prompt_env is None:
            os.environ.pop("SLM_QWEN_HELDOUT_PROMPT_FILE", None)
        else:
            os.environ["SLM_QWEN_HELDOUT_PROMPT_FILE"] = cls._previous_heldout_prompt_env
        if cls._previous_prompt_source_env is None:
            os.environ.pop("SLM_QWEN_PROMPT_SOURCE", None)
        else:
            os.environ["SLM_QWEN_PROMPT_SOURCE"] = cls._previous_prompt_source_env
        cls._heldout_prompt_tmp.cleanup()
        super().tearDownClass()

    def test_rejected_original_model_baseline_marks_quality_failed_without_search_metrics(self):
        quality_result = types.SimpleNamespace(
            failure_modes=(),
            accepted_count=0,
            base_heldout_loss=1.0,
            base_perplexity=2.7,
            wall_clock_seconds=1.0,
            candidates=(
                types.SimpleNamespace(
                    accepted=False,
                    loss_regression=1.0,
                    heldout_loss=2.0,
                    perplexity=7.4,
                    search_latency_p50_seconds=0.5,
                    search_latency_p95_seconds=0.5,
                    search_tokens_per_second=100.0,
                ),
            ),
        )

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.9,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.9, metrics={"acc,none": 0.9}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_result = types.SimpleNamespace(
            failed_count=0,
            candidates=(
                types.SimpleNamespace(
                    latency_p50_seconds=0.5,
                    latency_p95_seconds=0.5,
                    tokens_per_second=80.0,
                    gpu_memory_allocated_mb=1000.0,
                    gpu_memory_peak_mb=1200.0,
                    load_time_seconds=1.0,
                    quality={"loss_regression": 0.0},
                ),
            ),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=quality_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            with self.assertRaisesRegex(RuntimeError, "baseline_quality_failed"):
                run_qwen_multi_objective_optimization(
                    QwenMultiObjectiveConfig(
                        run_id="baseline-rejected",
                        output_dir=Path(directory),
                        device="cpu",
                        trial_count=1,
                        use_optuna=False,
                        materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                        min_free_disk_gb=0.0,
                    ),
                    tinybenchmarks_runner=fake_tinybenchmarks,
                )
            baseline_payload = json.loads(
                (Path(directory) / "baseline" / "qwen-baseline-report.json").read_text(encoding="utf-8")
            )

        self.assertEqual(baseline_payload["metrics"]["baseline.quality.failed"], 1.0)
        self.assertNotIn("baseline.search.latency_p95_seconds", baseline_payload["metrics"])

    def test_original_model_baseline_metrics_and_candidate_deltas_are_reported(self):
        tinybenchmarks_configs = []

        def quality_report(base_loss, candidate_loss, search_latency):
            return types.SimpleNamespace(
                failure_modes=(),
                accepted_count=1,
                base_heldout_loss=base_loss,
                base_perplexity=2.7,
                wall_clock_seconds=1.0,
                candidates=(
                    types.SimpleNamespace(
                        accepted=True,
                        loss_regression=max(0.0, candidate_loss - base_loss),
                        heldout_loss=candidate_loss,
                        perplexity=2.8,
                        search_latency_p50_seconds=search_latency,
                        search_latency_p95_seconds=search_latency,
                        search_tokens_per_second=100.0,
                        search_benchmark_iterations=3,
                        search_benchmark_warmup_iterations=1,
                    ),
                ),
            )

        def benchmark_result(latency):
            return types.SimpleNamespace(
                failed_count=0,
                candidates=(
                    types.SimpleNamespace(
                        latency_p50_seconds=latency,
                        latency_p95_seconds=latency,
                        tokens_per_second=80.0,
                        gpu_memory_allocated_mb=1000.0,
                        gpu_memory_peak_mb=1200.0,
                        gpu_memory_model_loaded_mb=1100.0,
                        gpu_memory_model_load_delta_mb=1000.0,
                        gpu_memory_generation_peak_delta_mb=100.0,
                        gpu_memory_reserved_mb=1300.0,
                        load_time_seconds=1.0,
                        quality={"loss_regression": 0.02},
                    ),
                ),
            )

        def fake_tinybenchmarks(config):
            tinybenchmarks_configs.append(config)
            score = 0.9 if config.run_id.endswith("-baseline") else 0.82
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=score,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=score, metrics={"acc,none": score}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/candidate"), artifact_uri="s3://candidate")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            side_effect=(quality_report(1.0, 1.0, 0.5), quality_report(1.0, 1.02, 0.4)),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            side_effect=(benchmark_result(0.5), benchmark_result(0.4)),
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="baseline",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                    use_optuna=False,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    per_trial_deployment_benchmark_mode=PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE,
                    per_trial_tinybenchmarks_enabled=True,
                    min_free_disk_gb=0.0,
                    tinybenchmarks_generation_max_tokens=64,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            baseline_payload = json.loads(
                (Path(directory) / "baseline" / "qwen-baseline-report.json").read_text(encoding="utf-8")
            )
            tradeoff = json.loads((Path(directory) / "qwen-ranked-tradeoff-table.json").read_text(encoding="utf-8"))

        self.assertEqual(report.baseline_metrics["baseline.latency_p95_seconds"], 0.5)
        self.assertEqual(report.baseline_metrics["baseline.tinybenchmarks.composite_score"], 0.9)
        self.assertEqual(tinybenchmarks_configs[0].run_id, "baseline-baseline")
        self.assertEqual(tinybenchmarks_configs[0].generation_max_tokens, 64)
        self.assertEqual(tinybenchmarks_configs[1].generation_max_tokens, 64)
        self.assertEqual(tinybenchmarks_configs[0].torch_dtype, "auto")
        self.assertEqual(tinybenchmarks_configs[1].torch_dtype, "auto")
        self.assertEqual(report.trials[0].metrics["deployment.latency_p95_delta_seconds"], -0.1)
        self.assertEqual(report.trials[0].metrics["deployment.latency_p95_delta_percent"], -0.2)
        self.assertEqual(report.trials[0].metrics["tinybenchmarks.composite_score_delta"], -0.08)
        self.assertEqual(baseline_payload["metrics"]["baseline.latency_p95_seconds"], 0.5)
        self.assertEqual(tradeoff[0]["deployment_latency_p95_delta_seconds"], -0.1)

    def test_convergence_artifacts_include_timeline_windows_and_tradeoffs(self):
        complete = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="complete-attn",
            params={
                "depth_layers": (20,),
                "width_keep_ratio": 0.95,
                "width_targets": ("self_attn",),
                "width_target_family": "self_attn",
            },
            benchmark_score=0.9,
            latency_p95_seconds=0.3,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
            pareto_finalist_retained=True,
            materialized=True,
            metrics={
                "tinybenchmarks.composite_score": 0.9,
                "deployment.latency_p95_seconds": 0.3,
                "benchmark.tokens_per_second": 50.0,
            },
            architecture_hash="hash-a",
        )
        failed = QwenMultiObjectiveTrialResult(
            trial_number=1,
            candidate_id="failed-mlp",
            params={
                "depth_layers": (21,),
                "width_keep_ratio": 0.9,
                "width_targets": ("mlp",),
                "width_target_family": "mlp",
            },
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="FAIL",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            failure_details={"classification": "quality_gate_rejection"},
        )
        pruned = QwenMultiObjectiveTrialResult(
            trial_number=2,
            candidate_id="duplicate-pruned",
            params={
                "depth_layers": (20,),
                "width_keep_ratio": 0.95,
                "width_targets": ("self_attn",),
                "recipe_id": "duplicate",
            },
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="PRUNED",
            pareto_candidate=False,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            metrics={"search_space.duplicate_pruned": 1.0, "search_space.duplicate_sampled": 1.0},
            architecture_hash="hash-a",
        )
        report = QwenMultiObjectiveReport(
            run_id="convergence",
            study_name="convergence",
            directions=("maximize", "minimize"),
            trial_count=3,
            completed_count=1,
            failed_count=1,
            pruned_count=1,
            pareto_count=1,
            unique_candidate_count=2,
            duplicate_candidate_count=1,
            duplicate_pruned_count=1,
            exhausted_search_space=False,
            requested_duration_seconds=None,
            effective_duration_gate=None,
            stop_reason="trial_count_reached",
            wall_clock_seconds=10.0,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_top_k=1,
            search_gpu_devices=(),
            search_parallelism=1,
            baseline_gpu_devices=(),
            baseline_max_parallelism=1,
            benchmark_gpu_devices=("1",),
            benchmark_max_parallelism=1,
            pareto_finalist_top_k=1,
            kd_mode=KD_MODE_QWEN_TEACHER_STUDENT,
            kd_epochs=10,
            pareto_retained_count=1,
            pareto_skipped_count=0,
            extra_quality_finalist_count=0,
            latency_calibration_enabled=True,
            latency_calibration_count=1,
            baseline_metrics={"baseline.tinybenchmarks.composite_score": 1.0},
            trials=(complete, failed, pruned),
        )

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            _write_reports(output_dir, report, ())
            convergence = json.loads((output_dir / "qwen-search-convergence-report.json").read_text(encoding="utf-8"))
            timeline = (output_dir / "qwen-search-convergence-timeline.csv").read_text(encoding="utf-8")
            windows = (output_dir / "qwen-search-duplicate-rate-windows.csv").read_text(encoding="utf-8")
            tradeoffs = (output_dir / "qwen-finalist-tradeoff-summary.csv").read_text(encoding="utf-8")
            final_report = json.loads((output_dir / "qwen-multi-objective-report.json").read_text(encoding="utf-8"))
            outcome_plot_exists = (output_dir / "qwen-search-outcome-timeline.png").exists()

        self.assertEqual(convergence["summary"]["duplicate_pruned_count"], 1)
        self.assertEqual(convergence["summary"]["first_best_quality_trial"], 0)
        self.assertIn("PRUNED", timeline)
        self.assertIn("duplicate_pruned_rate", windows)
        self.assertIn("attn-width", tradeoffs)
        self.assertIn("qwen-quality-latency-scatter.png", final_report["convergence_artifacts"].values())
        self.assertTrue(outcome_plot_exists)


if __name__ == "__main__":
    unittest.main()
