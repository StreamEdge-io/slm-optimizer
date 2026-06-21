"""Per-trial multi-objective Qwen optimization with tinyBenchmarks."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import queue
import re
import shutil
import subprocess
import sys
import time
import traceback
import warnings
from collections import Counter
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from .nas import DeterministicTrial, NASTrial, TrialState, compute_pareto_front
from .kd import (
    KD_MLFLOW_LOG_INTERVAL_MAX,
    DistillationExample,
    FrozenTeacher,
    KDConfig,
    LinearStudent,
    log_kd_loss_curve_to_mlflow,
    run_distillation,
)
from .pruning import PruningMetadata
from .qwen_candidate_benchmark import (
    BENCHMARK_DATA_SHARDING_MODES,
    BENCHMARK_DATA_SHARDING_REPLICATE,
    BENCHMARK_DATA_SHARDING_SPLIT,
    BENCHMARK_TORCH_DTYPES,
    QwenCandidateBenchmarkConfig,
    _percentile,
    benchmark_result_from_dict,
    benchmark_qwen_candidates,
    merge_sharded_benchmark_results,
)
from .qwen_candidate_materialization import (
    QwenCandidateMaterializationConfig,
    load_materialized_qwen_candidate_model,
    materialize_qwen_candidates,
)
from .qwen_quality_search import (
    DEFAULT_QWEN_MODEL_ID,
    MLFLOW_LOGGING_CALLER_OWNED,
    QwenPruningMaskSpec,
    QwenQualitySearchConfig,
    QwenResidentQualityEvaluator,
    _heldout_next_token_loss,
    _heldout_prompt_hash,
    _prepare_prompt_batch,
    _require_hf_runtime,
    _resolve_device as _resolve_quality_device,
    run_qwen_quality_search,
)
from .qwen_prompt_splits import (
    DEFAULT_TINYBENCHMARK_SPLIT_SEED,
    DEFAULT_TINYBENCHMARK_SPLIT_VERSION,
    PROMPT_SOURCE_PROMPT_FILE,
    PROMPT_SOURCE_TINYBENCHMARKS,
    PROMPT_SOURCES,
    QwenPromptSplitConfig,
    resolve_qwen_prompt_splits,
)
from .qwen_tinybenchmarks import (
    DEFAULT_TINYBENCHMARK_TASKS,
    TinyBenchmarksConfig,
    TinyBenchmarksReport,
    _safe_metric_key,
    run_tinybenchmarks,
)
from .qwen_width_pruning import (
    DISCOVERY_CACHE_DEFAULT_ORDER,
    DISCOVERY_CACHE_MODES,
    DISCOVERY_SOURCES,
    QwenWidthPruningGroup,
    QwenWidthPruningGroupMap,
    discover_qwen_width_pruning_groups_with_cache,
    load_qwen_width_group_map,
    qwen_width_group_map_to_json,
)


FAILED_TRIAL_LATENCY_P95_SECONDS = 999999.0
MATERIALIZATION_POLICY_LEAN = "lean"
MATERIALIZATION_POLICY_PER_TRIAL = "per-trial"
MATERIALIZATION_POLICIES = (MATERIALIZATION_POLICY_LEAN, MATERIALIZATION_POLICY_PER_TRIAL)
BENCHMARK_ISOLATION_NONE = "none"
BENCHMARK_ISOLATION_CACHE_CLEAR = "cache_clear"
BENCHMARK_ISOLATION_FULL_UNLOAD = "full_unload"
BENCHMARK_ISOLATION_MODES = (
    BENCHMARK_ISOLATION_NONE,
    BENCHMARK_ISOLATION_CACHE_CLEAR,
    BENCHMARK_ISOLATION_FULL_UNLOAD,
)
PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED = "deferred"
PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE = "inline"
PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DISABLED = "disabled"
PER_TRIAL_DEPLOYMENT_BENCHMARK_MODES = (
    PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED,
    PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE,
    PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DISABLED,
)
PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY = "masked_proxy"
PER_TRIAL_QUALITY_GATE_STAGE_POST_MATERIALIZATION = "post_materialization"
PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED = "post_kd_materialized"
PER_TRIAL_QUALITY_GATE_STAGE_DISABLED = "disabled"
PER_TRIAL_QUALITY_GATE_STAGES = (
    PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY,
    PER_TRIAL_QUALITY_GATE_STAGE_POST_MATERIALIZATION,
    PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED,
    PER_TRIAL_QUALITY_GATE_STAGE_DISABLED,
)
DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE_SEARCH_PROXY = "search_proxy"
DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE_PLACEHOLDER = "placeholder"
DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCES = (
    DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE_SEARCH_PROXY,
    DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE_PLACEHOLDER,
)
PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_SEARCH_PROXY = "search_proxy"
PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_MATERIALIZED_PROBE = "materialized_probe"
PER_TRIAL_OPTIMIZER_LATENCY_SOURCES = (
    PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_SEARCH_PROXY,
    PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_MATERIALIZED_PROBE,
)
FINALIST_SELECTION_QUALITY_FIRST = "quality_first"
FINALIST_SELECTION_LATENCY_FIRST = "latency_first"
FINALIST_SELECTION_THROUGHPUT_FIRST = "throughput_first"
FINALIST_SELECTION_BALANCED = "balanced"
FINALIST_SELECTION_MODES = (
    FINALIST_SELECTION_QUALITY_FIRST,
    FINALIST_SELECTION_LATENCY_FIRST,
    FINALIST_SELECTION_THROUGHPUT_FIRST,
    FINALIST_SELECTION_BALANCED,
)
LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE = 0.5
LATENCY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE = 0.6
LATENCY_CALIBRATION_MIN_R_SQUARED = 0.25
QUALITY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE = 0.6
QUALITY_CALIBRATION_MIN_RANK_CORRELATION = 0.7
WIDTH_MATERIALIZATION_POLICY_HF_STRUCTURAL = "hf_structural"
WIDTH_MATERIALIZATION_POLICY_SEARCH_SAFE = "search_safe"
WIDTH_MATERIALIZATION_POLICIES = (
    WIDTH_MATERIALIZATION_POLICY_HF_STRUCTURAL,
    WIDTH_MATERIALIZATION_POLICY_SEARCH_SAFE,
)
WIDTH_GROUP_SEARCH_MODE_STRUCTURED = "structured"
WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES = "prefiltered_categorical_bundles"
WIDTH_GROUP_SEARCH_MODES = (
    WIDTH_GROUP_SEARCH_MODE_STRUCTURED,
    WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
)
CHECKPOINT_SELECTION_BEST_SO_FAR = "best_so_far"
CHECKPOINT_SELECTION_INTERVAL_ALIGNED = "interval_aligned"
CHECKPOINT_SELECTION_MODES = (CHECKPOINT_SELECTION_BEST_SO_FAR, CHECKPOINT_SELECTION_INTERVAL_ALIGNED)
KD_MODE_QWEN_TEACHER_STUDENT = "qwen-teacher-student"
KD_MODE_PRIMITIVE = "primitive"
KD_MODE_DISABLED = "disabled"
KD_MODES = (KD_MODE_QWEN_TEACHER_STUDENT, KD_MODE_PRIMITIVE, KD_MODE_DISABLED)
KD_DEVICE_STRATEGY_AUTO = "auto"
KD_DEVICE_STRATEGY_SINGLE = "single"
KD_DEVICE_STRATEGY_SPLIT = "split"
KD_DEVICE_STRATEGIES = (KD_DEVICE_STRATEGY_AUTO, KD_DEVICE_STRATEGY_SINGLE, KD_DEVICE_STRATEGY_SPLIT)
KD_OPTIMIZER_SGD = "sgd"
KD_OPTIMIZER_ADAMW = "adamw"
KD_OPTIMIZERS = (KD_OPTIMIZER_SGD, KD_OPTIMIZER_ADAMW)
ARCHITECTURE_DESCRIPTOR_VERSION = "qwen-architecture-changes-v1"
WIDTH_MASK_SEED_DESCRIPTOR_VERSION = "qwen-width-mask-seed-v1"
BENCHMARK_WORKER_REQUEST_SCHEMA_VERSION = "qwen-benchmark-worker-request-v1"
BENCHMARK_WORKER_RESULT_SCHEMA_VERSION = "qwen-benchmark-worker-result-v1"
PER_TRIAL_BENCHMARK_WORKER_REQUEST_SCHEMA_VERSION = "qwen-per-trial-benchmark-worker-request-v1"
PER_TRIAL_BENCHMARK_WORKER_RESULT_SCHEMA_VERSION = "qwen-per-trial-benchmark-worker-result-v1"
MATERIALIZATION_WORKER_REQUEST_SCHEMA_VERSION = "qwen-materialization-worker-request-v1"
MATERIALIZATION_WORKER_RESULT_SCHEMA_VERSION = "qwen-materialization-worker-result-v1"
BASELINE_WORKER_REQUEST_SCHEMA_VERSION = "qwen-baseline-worker-request-v1"
BASELINE_WORKER_RESULT_SCHEMA_VERSION = "qwen-baseline-worker-result-v1"
BENCHMARK_SHARD_WORKER_REQUEST_SCHEMA_VERSION = "qwen-benchmark-shard-worker-request-v1"
BENCHMARK_SHARD_WORKER_RESULT_SCHEMA_VERSION = "qwen-benchmark-shard-worker-result-v1"
SUCCESSFUL_OPTIMIZER_STOP_REASONS = frozenset(
    {
        "trial_count_reached",
        "deadline_reached",
        "min_duration_satisfied",
        "search_space_exhausted",
        "max_deadline_trials_reached",
        "replay_materialization_complete",
    }
)
BENCHMARK_WORKER_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
ADAPTIVE_SEARCH_WEIGHT_DEFAULT_DIMENSIONS = (
    "depth_removed_count",
    "depth_bucket",
    "depth_layer",
    "width_keep_ratio",
    "width_target_family",
    "width_group_layer",
)
SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING = 0.20
SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER = 2.0
OBJECTIVE_PRIORITY_MODE_PARETO = "pareto"
OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY = "quality_saturated_latency"
OBJECTIVE_PRIORITY_MODES = (
    OBJECTIVE_PRIORITY_MODE_PARETO,
    OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY,
)
OPTUNA_OBJECTIVE_CONFIG_HASH_ATTR = "slm.objective_config_sha256"
OPTUNA_OBJECTIVE_CONFIG_JSON_ATTR = "slm.objective_config_json"
REPLAY_REPORT_ARTIFACT_NAME = "qwen-multi-objective-report.json"
REPLAY_SOURCE_PRIORITY_MLFLOW_THEN_JOB_DIR = "mlflow_then_job_dir"
REPLAY_SOURCE_PRIORITY_JOB_DIR_THEN_MLFLOW = "job_dir_then_mlflow"
REPLAY_SOURCE_PRIORITY_MLFLOW_ONLY = "mlflow_only"
REPLAY_SOURCE_PRIORITY_JOB_DIR_ONLY = "job_dir_only"
REPLAY_SOURCE_PRIORITIES = (
    REPLAY_SOURCE_PRIORITY_MLFLOW_THEN_JOB_DIR,
    REPLAY_SOURCE_PRIORITY_JOB_DIR_THEN_MLFLOW,
    REPLAY_SOURCE_PRIORITY_MLFLOW_ONLY,
    REPLAY_SOURCE_PRIORITY_JOB_DIR_ONLY,
)
REPLAY_SELECTION_MODE_EXPLICIT = "explicit"
REPLAY_SELECTION_MODE_HEURISTIC = "heuristic"
REPLAY_SELECTION_MODES = (REPLAY_SELECTION_MODE_EXPLICIT, REPLAY_SELECTION_MODE_HEURISTIC)
BASELINE_REUSE_POLICY_FAIL = "fail"
BASELINE_REUSE_POLICY_WARN = "warn"
BASELINE_REUSE_MISMATCH_POLICIES = (BASELINE_REUSE_POLICY_FAIL, BASELINE_REUSE_POLICY_WARN)


@dataclass(frozen=True)
class QwenStructuredWidthGroupChoice:
    """Structured optimizer-facing view of one discovered width-pruning group."""

    group_id: str
    layer_index: int
    target: str
    ordinal: int
    affected_channel_count: int = 1
    score: float | None = None
    score_rank: int | None = None
    expanded_group_ids: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class QwenCategoricalWidthRecipeBundle:
    """A fully materializable width-choice bundle exposed as an Optuna categorical value."""

    recipe_id: str
    trait_key: str
    target_family: str
    layer_bucket: str
    layer_indices: tuple[int, ...]
    attention_mode: str
    score_bucket: str
    affected_channel_bucket: str
    width_group_choice_ids: tuple[str, ...]
    width_group_ids: tuple[str, ...]
    affected_channel_count: int
    width_group_scores: tuple[float | None, ...] = ()
    width_group_score_ranks: tuple[int | None, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "recipe_id": self.recipe_id,
            "trait_key": self.trait_key,
            "target_family": self.target_family,
            "layer_bucket": self.layer_bucket,
            "layer_indices": list(self.layer_indices),
            "attention_mode": self.attention_mode,
            "score_bucket": self.score_bucket,
            "affected_channel_bucket": self.affected_channel_bucket,
            "width_group_choice_ids": list(self.width_group_choice_ids),
            "width_group_ids": list(self.width_group_ids),
            "width_group_choice_count": len(self.width_group_choice_ids),
            "width_group_count": len(self.width_group_ids),
            "affected_channel_count": self.affected_channel_count,
            "width_group_scores": list(self.width_group_scores),
            "width_group_score_ranks": list(self.width_group_score_ranks),
        }


@dataclass(frozen=True)
class QwenMultiObjectiveSearchSpace:
    """Qwen pruning variables sampled by one Optuna trial."""

    depth_layer_min: int = 20
    depth_layer_max: int = 26
    depth_layer_counts: tuple[int, ...] = (1, 2)
    width_keep_ratios: tuple[float, ...] = (1.0,)
    width_keep_ratios_by_target: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    width_targets: tuple[str, ...] = ("self_attn", "mlp")
    width_group_ids: tuple[str, ...] = ()
    width_group_choices: tuple[QwenStructuredWidthGroupChoice, ...] = ()
    width_group_layer_min: int | None = None
    width_group_layer_max: int | None = None
    width_group_targets: tuple[str, ...] = ()
    width_group_max_groups_per_trial: int = 1
    width_group_max_groups_per_trial_by_target: Mapping[str, int] = field(default_factory=dict)
    width_group_slots_enabled: bool = False
    width_group_search_mode: str = WIDTH_GROUP_SEARCH_MODE_STRUCTURED
    width_recipe_bundle_catalog_seed: int = 1347
    width_recipe_bundle_catalog_target: int = 5000
    width_recipe_bundle_catalog_hard_cap: int = 50000
    width_recipe_bundle_per_stratum_limit: int = 32
    width_recipe_bundle_ranked_selection_enabled: bool = True
    width_recipe_bundles: tuple[QwenCategoricalWidthRecipeBundle, ...] = ()


@dataclass(frozen=True)
class QwenMultiObjectiveConfig:
    run_id: str = "qwen-multi-objective"
    job_name: str | None = None
    output_dir: Path = Path("/tmp/slm-optimizer-qwen-multi-objective")
    model_id: str = DEFAULT_QWEN_MODEL_ID
    local_files_only: bool = True
    device: str = "cuda"
    trial_count: int = 2
    study_name: str = "qwen-multi-objective"
    optuna_storage_url: str | None = None
    use_optuna: bool = True
    objective_priority_mode: str = OBJECTIVE_PRIORITY_MODE_PARETO
    objective_quality_target_retention: float | None = None
    objective_quality_weight: float = 1.0
    objective_latency_weight: float = 1.0
    search_space: QwenMultiObjectiveSearchSpace = QwenMultiObjectiveSearchSpace()
    max_loss_regression: float = 0.05
    heldout_prompt_file: Path | None = field(
        default_factory=lambda: Path(os.environ["SLM_QWEN_HELDOUT_PROMPT_FILE"])
        if os.environ.get("SLM_QWEN_HELDOUT_PROMPT_FILE")
        else None
    )
    heldout_prompts: tuple[str, ...] = ()
    heldout_prompt_metadata: Mapping[str, object] = field(default_factory=dict)
    prompt_source: str = field(default_factory=lambda: os.environ.get("SLM_QWEN_PROMPT_SOURCE", ""))
    kd_prompt_file: Path | None = field(
        default_factory=lambda: Path(os.environ["SLM_QWEN_KD_PROMPT_FILE"])
        if os.environ.get("SLM_QWEN_KD_PROMPT_FILE")
        else None
    )
    kd_prompts: tuple[str, ...] = ()
    benchmark_prompt_file: Path | None = field(
        default_factory=lambda: Path(os.environ["SLM_QWEN_BENCHMARK_PROMPT_FILE"])
        if os.environ.get("SLM_QWEN_BENCHMARK_PROMPT_FILE")
        else None
    )
    benchmark_prompts: tuple[str, ...] = ()
    tinybenchmarks_split_datasets: tuple[str, ...] = field(
        default_factory=lambda: _parse_optional_csv_values(os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_DATASETS", ""))
    )
    tinybenchmarks_split_dataset_weights: Mapping[str, float] = field(
        default_factory=lambda: _parse_key_float_map(
            os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_DATASET_WEIGHTS", ""),
            field_name="tinybenchmarks_split_dataset_weights",
        )
    )
    tinybenchmarks_split_ratios: Mapping[str, float] = field(
        default_factory=lambda: _parse_key_float_map(
            os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_RATIOS", ""),
            field_name="tinybenchmarks_split_ratios",
        )
    )
    tinybenchmarks_split_seed: int = field(
        default_factory=lambda: int(os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_SEED", str(DEFAULT_TINYBENCHMARK_SPLIT_SEED)))
    )
    tinybenchmarks_split_version: str = field(
        default_factory=lambda: os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_VERSION", DEFAULT_TINYBENCHMARK_SPLIT_VERSION)
    )
    tinybenchmarks_split_source_file: Path | None = field(
        default_factory=lambda: Path(os.environ["SLM_QWEN_TINYBENCHMARK_SPLIT_SOURCE_FILE"])
        if os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_SOURCE_FILE")
        else None
    )
    tinybenchmarks_tasks: tuple[str, ...] = DEFAULT_TINYBENCHMARK_TASKS
    tinybenchmarks_limit: int | None = None
    tinybenchmarks_batch_size: str = "auto"
    tinybenchmarks_generation_max_tokens: int | None = None
    benchmark_iterations: int = 3
    benchmark_max_new_tokens: int = 16
    benchmark_prompt_batch_size: int = 1
    quality_proxy_batch_size: int = 8
    benchmark_torch_dtype: str = "auto"
    benchmark_data_sharding_mode: str = field(
        default_factory=lambda: os.environ.get("SLM_QWEN_BENCHMARK_DATA_SHARDING_MODE", BENCHMARK_DATA_SHARDING_SPLIT)
    )
    benchmark_isolation_mode: str = BENCHMARK_ISOLATION_NONE
    benchmark_isolation_interval_trials: int = 1
    benchmark_isolation_sample_rate: float = 1.0
    save_baseline_artifact: bool = False
    skip_baseline_benchmark: bool = False
    baseline_reuse_source_job: str | None = None
    baseline_reuse_source_dir: Path | None = None
    baseline_reuse_mismatch_policy: str = BASELINE_REUSE_POLICY_FAIL
    search_benchmark_iterations: int | None = None
    search_benchmark_warmup_iterations: int | None = None
    search_benchmark_max_new_tokens: int | None = None
    baseline_gpu_devices: tuple[str, ...] = ()
    baseline_max_parallelism: int = 1
    search_gpu_devices: tuple[str, ...] = ()
    search_parallelism: int = 1
    search_workers_per_gpu: int = 1
    benchmark_gpu_devices: tuple[str, ...] = ()
    benchmark_max_parallelism: int = 1
    finalist_materialization_parallelism: int = 1
    kd_gpu_devices: tuple[str, ...] = ()
    finalist_top_k: int = 3
    finalist_selection_mode: str = FINALIST_SELECTION_QUALITY_FIRST
    pareto_finalist_top_k: int | None = None
    latency_calibration_enabled: bool = True
    latency_calibration_count: int = 3
    latency_calibration_pct_gap_threshold: float = 2.0
    latency_calibration_min_relative_gap_aligned_rate: float = LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE
    latency_calibration_min_directional_agreement_rate: float = LATENCY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE
    latency_calibration_min_r_squared: float = LATENCY_CALIBRATION_MIN_R_SQUARED
    deployment_confirmed_finalist_ranking_enabled: bool = False
    checkpoint_materialization_enabled: bool = False
    checkpoint_interval_trials: int = 0
    checkpoint_interval_seconds: float = 0.0
    checkpoint_top_k: int = 1
    checkpoint_retention_limit: int = 1
    checkpoint_selection_mode: str = CHECKPOINT_SELECTION_BEST_SO_FAR
    checkpoint_tinybenchmarks_enabled: bool = True
    min_free_disk_gb: float = 50.0
    run_until: str | None = None
    min_duration_seconds: float | None = None
    max_deadline_trials: int = 100000
    artifact_root: str = "s3://mlflow/artifacts/slm-optimizer"
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "qwen-multi-objective"
    materialization_policy: str = MATERIALIZATION_POLICY_LEAN
    per_trial_kd_enabled: bool = False
    per_trial_tinybenchmarks_enabled: bool = False
    per_trial_deployment_benchmark_mode: str = PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED
    per_trial_quality_gate_stage: str = ""
    deferred_benchmark_objective_latency_source: str = DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE_SEARCH_PROXY
    per_trial_optimizer_latency_source: str = PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_SEARCH_PROXY
    materialized_probe_benchmark_iterations: int | None = None
    materialized_probe_benchmark_warmup_iterations: int | None = None
    materialized_probe_max_new_tokens: int | None = None
    kd_mode: str = KD_MODE_QWEN_TEACHER_STUDENT
    kd_epochs: int = 100
    kd_device_strategy: str = KD_DEVICE_STRATEGY_AUTO
    kd_teacher_device: str | None = None
    kd_student_device: str | None = None
    kd_optimizer: str = KD_OPTIMIZER_SGD
    kd_torch_dtype: str = "auto"
    kd_allow_high_memory: bool = False
    kd_mlflow_log_interval: int = 1
    baseline_enabled: bool = True
    width_group_discovery_enabled: bool = True
    width_group_discovery_max_workers: int | None = None
    width_group_include_weight_magnitude: bool = False
    width_group_discovery_cache_mode: str = "auto"
    width_group_discovery_order: tuple[str, ...] = DISCOVERY_CACHE_DEFAULT_ORDER
    width_group_discovery_cache_dir: str | None = None
    width_group_discovery_metadata: Mapping[str, object] = field(default_factory=dict)
    width_group_score_strategy: str = "none"
    width_group_score_top_k_per_bucket: int | None = None
    width_materialization_policy: str = WIDTH_MATERIALIZATION_POLICY_HF_STRUCTURAL
    width_materialization_filter_summary: Mapping[str, object] = field(default_factory=dict)
    uniform_attention_width_pruning_enabled: bool = False
    uniform_attention_heads_removed_per_layer: tuple[int, ...] = (1,)
    layer_local_attention_width_pruning_enabled: bool = False
    width_pruning_group_map_path: str | None = None
    width_pruning_group_map_hash: str | None = None
    allow_width_dense_fallback: bool = False
    fail_hard_on_candidate_failures: bool = False
    search_space_efficiency_strict: bool = False
    search_space_efficiency_duplicate_pruned_rate_warning: float = SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING
    search_space_efficiency_min_capacity_multiplier: float = SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER
    adaptive_reject_learning_enabled: bool = True
    adaptive_reject_pruning_enabled: bool = False
    adaptive_reject_min_samples: int = 50
    adaptive_reject_confidence_threshold: float = 0.85
    adaptive_reject_max_bias_multiplier: float = 0.5
    adaptive_search_weights_enabled: bool = True
    adaptive_search_weight_min_samples: int = 50
    adaptive_search_weight_reward_weight: float = 1.0
    adaptive_search_weight_reject_weight: float = 0.75
    adaptive_search_weight_exploration_weight: float = 0.5
    adaptive_search_weight_coverage_weight: float = 0.75
    adaptive_search_weight_min_weight: float = 0.20
    adaptive_search_weight_max_weight: float = 2.50
    adaptive_search_weight_hard_pruning_enabled: bool = False
    adaptive_search_weight_hard_prune_min_samples: int = 200
    adaptive_search_weight_hard_prune_reject_rate: float = 0.95
    adaptive_search_weight_dimensions: tuple[str, ...] = ADAPTIVE_SEARCH_WEIGHT_DEFAULT_DIMENSIONS


@dataclass(frozen=True)
class QwenReplayConfig:
    enabled: bool = False
    source_priority: str = REPLAY_SOURCE_PRIORITY_MLFLOW_THEN_JOB_DIR
    source_job_dir: Path | None = None
    source_mlflow_run_id: str | None = None
    selection_mode: str = REPLAY_SELECTION_MODE_HEURISTIC
    trial_numbers: tuple[int, ...] = ()
    strict_source_config: bool = False


@dataclass(frozen=True)
class _DeadlineGate:
    monotonic: float
    source: str


@dataclass(frozen=True)
class QwenOptimizerExitDecision:
    exit_code: int
    reason: str
    stop_reason: str
    success_stop_reason: bool
    completed_count: int
    failed_count: int
    classified_failure_count: int
    unclassified_failure_count: int
    fail_hard_on_candidate_failures: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "exit_code": self.exit_code,
            "reason": self.reason,
            "stop_reason": self.stop_reason,
            "success_stop_reason": self.success_stop_reason,
            "completed_count": self.completed_count,
            "failed_count": self.failed_count,
            "classified_failure_count": self.classified_failure_count,
            "unclassified_failure_count": self.unclassified_failure_count,
            "fail_hard_on_candidate_failures": self.fail_hard_on_candidate_failures,
        }


@dataclass(frozen=True)
class QwenParetoReportPoint:
    trial_number: int
    benchmark_score: float
    latency_p95: float
    objective_quality_score: float
    objective_latency_score: float
    params: Mapping[str, object]


@dataclass(frozen=True)
class _ResidentQualityEvaluatorInitFailure:
    """Defers resident runtime setup failures into normal trial failure accounting."""

    error: Exception
    width_group_map: object | None = None

    def evaluate(self, config: QwenQualitySearchConfig) -> object:
        raise RuntimeError(f"resident_quality_runtime_init_failed: {self.error}") from self.error


class DuplicateStructuredWidthSlotSelection(ValueError):
    """Raised when independent structured width slots sample the same group."""

    def __init__(self, group_id: str):
        super().__init__(f"duplicate structured width group selected across slots: {group_id}")
        self.group_id = str(group_id)
        self.partial_params: dict[str, object] = {}


@dataclass(frozen=True)
class QwenMultiObjectiveTrialResult:
    trial_number: int
    candidate_id: str
    params: Mapping[str, object]
    benchmark_score: float
    latency_p95_seconds: float
    state: str
    pareto_candidate: bool
    materialization_policy: str
    objective_quality_score: float | None = None
    objective_latency_score: float | None = None
    objective_quality_retention: float | None = None
    objective_quality_saturated: bool = False
    objective_priority_mode: str = OBJECTIVE_PRIORITY_MODE_PARETO
    finalist_candidate: bool = False
    search_gpu_device: str | None = None
    search_worker_index: int | None = None
    search_started_at: float | None = None
    search_finished_at: float | None = None
    search_latency_semantics: str = ""
    benchmark_gpu_device: str | None = None
    benchmark_started_at: float | None = None
    benchmark_finished_at: float | None = None
    benchmark_isolation_mode: str = BENCHMARK_ISOLATION_NONE
    benchmark_isolation_applied: bool = False
    pareto_finalist_retained: bool = False
    pareto_finalist_skipped: bool = False
    extra_quality_finalist: bool = False
    finalist_selection_mode: str = ""
    finalist_selection_reason: str = ""
    materialized: bool = False
    artifact_uri: str | None = None
    mlflow_run_id: str | None = None
    recipe: Mapping[str, object] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)
    benchmark_contract: Mapping[str, object] = field(default_factory=dict)
    failure_modes: tuple[str, ...] = ()
    failure_details: Mapping[str, object] = field(default_factory=dict)
    architecture_hash: str = ""
    architecture_hash_suffix: str = ""
    architecture_descriptor: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        benchmark_isolation_mode = _parse_benchmark_isolation_mode(self.benchmark_isolation_mode)
        return {
            "trial_number": self.trial_number,
            "candidate_id": self.candidate_id,
            "params": dict(self.params),
            "benchmark_score": self.benchmark_score,
            "latency_p95_seconds": self.latency_p95_seconds,
            "objective_quality_score": self.objective_quality_score,
            "objective_latency_score": self.objective_latency_score,
            "objective_quality_retention": self.objective_quality_retention,
            "objective_quality_saturated": self.objective_quality_saturated,
            "objective_priority_mode": self.objective_priority_mode,
            "state": self.state,
            "pareto_candidate": self.pareto_candidate,
            "materialization_policy": self.materialization_policy,
            "finalist_candidate": self.finalist_candidate,
            "search_gpu_device": self.search_gpu_device,
            "search_worker_index": self.search_worker_index,
            "search_started_at": self.search_started_at,
            "search_finished_at": self.search_finished_at,
            "search_latency_semantics": self.search_latency_semantics,
            "benchmark_gpu_device": self.benchmark_gpu_device,
            "benchmark_started_at": self.benchmark_started_at,
            "benchmark_finished_at": self.benchmark_finished_at,
            "benchmark_isolation_mode": benchmark_isolation_mode,
            "benchmark_isolation_applied": self.benchmark_isolation_applied,
            "pareto_finalist_retained": self.pareto_finalist_retained,
            "pareto_finalist_skipped": self.pareto_finalist_skipped,
            "extra_quality_finalist": self.extra_quality_finalist,
            "finalist_selection_mode": self.finalist_selection_mode,
            "finalist_selection_reason": self.finalist_selection_reason,
            "materialized": self.materialized,
            "artifact_uri": self.artifact_uri,
            "mlflow_run_id": self.mlflow_run_id,
            "recipe": dict(self.recipe),
            "metrics": dict(self.metrics),
            "benchmark_contract": dict(self.benchmark_contract),
            "failure_modes": list(self.failure_modes),
            "failure_details": dict(self.failure_details),
            "architecture_hash": self.architecture_hash,
            "architecture_hash_suffix": self.architecture_hash_suffix,
            "architecture_descriptor": dict(self.architecture_descriptor),
            "kd_timing": _trial_kd_timing(self.metrics),
        }


@dataclass(frozen=True)
class QwenCheckpointMaterializationRecord:
    checkpoint_id: str
    trigger: str
    trigger_type: str
    interval_boundary: int | None
    target_trial_number: int | None
    completed_trial_count: int
    wall_clock_seconds: float
    retained: bool
    selected_trials: tuple[Mapping[str, object], ...]
    skipped_trials: tuple[Mapping[str, object], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "trigger": self.trigger,
            "trigger_type": self.trigger_type,
            "interval_boundary": self.interval_boundary,
            "target_trial_number": self.target_trial_number,
            "completed_trial_count": self.completed_trial_count,
            "wall_clock_seconds": self.wall_clock_seconds,
            "retained": self.retained,
            "selected_trials": [dict(trial) for trial in self.selected_trials],
            "skipped_trials": [dict(trial) for trial in self.skipped_trials],
        }


@dataclass(frozen=True)
class QwenMultiObjectiveReport:
    run_id: str
    study_name: str
    directions: tuple[str, str]
    trial_count: int
    completed_count: int
    failed_count: int
    pareto_count: int
    unique_candidate_count: int
    duplicate_candidate_count: int
    duplicate_pruned_count: int
    pruned_count: int
    exhausted_search_space: bool
    requested_duration_seconds: float | None
    effective_duration_gate: str | None
    stop_reason: str
    wall_clock_seconds: float
    materialization_policy: str
    finalist_top_k: int
    search_gpu_devices: tuple[str, ...]
    search_parallelism: int
    baseline_gpu_devices: tuple[str, ...]
    baseline_max_parallelism: int
    benchmark_gpu_devices: tuple[str, ...]
    benchmark_max_parallelism: int
    pareto_finalist_top_k: int | None
    kd_mode: str
    kd_epochs: int
    pareto_retained_count: int
    pareto_skipped_count: int
    extra_quality_finalist_count: int
    latency_calibration_enabled: bool
    latency_calibration_count: int
    benchmark_isolation_mode: str = BENCHMARK_ISOLATION_NONE
    benchmark_isolation_interval_trials: int = 1
    benchmark_isolation_sample_rate: float = 1.0
    per_trial_kd_enabled: bool = False
    per_trial_tinybenchmarks_enabled: bool = False
    per_trial_deployment_benchmark_mode: str = PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED
    per_trial_quality_gate_stage: str = PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY
    deferred_benchmark_objective_latency_source: str = DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE_SEARCH_PROXY
    per_trial_optimizer_latency_source: str = PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_SEARCH_PROXY
    objective_priority_mode: str = OBJECTIVE_PRIORITY_MODE_PARETO
    objective_quality_target_retention: float | None = None
    objective_quality_weight: float = 1.0
    objective_latency_weight: float = 1.0
    finalist_selection_mode: str = FINALIST_SELECTION_QUALITY_FIRST
    latency_calibration_pct_gap_threshold: float = 2.0
    finalist_materialization_parallelism: int = 1
    kd_gpu_devices: tuple[str, ...] = ()
    search_workers_per_gpu: int = 1
    checkpoint_materialization_enabled: bool = False
    checkpoint_interval_trials: int = 0
    checkpoint_interval_seconds: float = 0.0
    checkpoint_top_k: int = 1
    checkpoint_retention_limit: int = 1
    checkpoint_selection_mode: str = CHECKPOINT_SELECTION_BEST_SO_FAR
    checkpoint_tinybenchmarks_enabled: bool = True
    min_free_disk_gb: float = 50.0
    fail_hard_on_candidate_failures: bool = False
    width_pruning_group_map_path: str | None = None
    width_pruning_group_map_hash: str | None = None
    checkpoint_materializations: tuple[QwenCheckpointMaterializationRecord, ...] = ()
    baseline_enabled: bool = True
    baseline_metrics: Mapping[str, float] = field(default_factory=dict)
    baseline_benchmark_contract: Mapping[str, object] = field(default_factory=dict)
    baseline_reuse: Mapping[str, object] = field(default_factory=dict)
    model_id: str = ""
    mlflow_experiment_name: str = ""
    image_reference: str = ""
    resource_requests: Mapping[str, str] = field(default_factory=dict)
    width_search_parameters: Mapping[str, object] = field(default_factory=dict)
    width_recipe_bundle_catalog: tuple[Mapping[str, object], ...] = ()
    run_parameters: Mapping[str, object] = field(default_factory=dict)
    runtime_environment: Mapping[str, str] = field(default_factory=dict)
    replay_metadata: Mapping[str, object] = field(default_factory=dict)
    adaptive_search_scope_identity: Mapping[str, object] = field(default_factory=dict)
    exit_decision: Mapping[str, object] = field(default_factory=dict)
    trials: tuple[QwenMultiObjectiveTrialResult, ...] = ()
    adaptive_reject_learning_enabled: bool = True
    adaptive_reject_pruning_enabled: bool = False
    adaptive_reject_min_samples: int = 50
    adaptive_reject_confidence_threshold: float = 0.85
    adaptive_reject_max_bias_multiplier: float = 0.5
    adaptive_search_weights_enabled: bool = True
    adaptive_search_weight_min_samples: int = 50
    adaptive_search_weight_reward_weight: float = 1.0
    adaptive_search_weight_reject_weight: float = 0.75
    adaptive_search_weight_exploration_weight: float = 0.5
    adaptive_search_weight_coverage_weight: float = 0.75
    adaptive_search_weight_min_weight: float = 0.20
    adaptive_search_weight_max_weight: float = 2.50
    adaptive_search_weight_hard_pruning_enabled: bool = False
    adaptive_search_weight_hard_prune_min_samples: int = 200
    adaptive_search_weight_hard_prune_reject_rate: float = 0.95
    adaptive_search_weight_dimensions: tuple[str, ...] = ADAPTIVE_SEARCH_WEIGHT_DEFAULT_DIMENSIONS

    def to_dict(self) -> dict[str, object]:
        benchmark_isolation_mode = _parse_benchmark_isolation_mode(self.benchmark_isolation_mode)
        run_parameters = dict(self.run_parameters)
        if "benchmark_isolation_mode" in run_parameters:
            run_parameters["benchmark_isolation_mode"] = _parse_benchmark_isolation_mode(
                str(run_parameters["benchmark_isolation_mode"])
            )
        return {
            "schema_version": "qwen-multi-objective-report-v1",
            "run_id": self.run_id,
            "study_name": self.study_name,
            "directions": list(self.directions),
            "trial_count": self.trial_count,
            "completed_count": self.completed_count,
            "failed_count": self.failed_count,
            "pareto_count": self.pareto_count,
            "unique_candidate_count": self.unique_candidate_count,
            "duplicate_candidate_count": self.duplicate_candidate_count,
            "duplicate_pruned_count": self.duplicate_pruned_count,
            "pruned_count": self.pruned_count,
            "exhausted_search_space": self.exhausted_search_space,
            "requested_duration_seconds": self.requested_duration_seconds,
            "effective_duration_gate": self.effective_duration_gate,
            "actual_duration_seconds": self.wall_clock_seconds,
            "stop_reason": self.stop_reason,
            "wall_clock_seconds": self.wall_clock_seconds,
            "materialization_policy": self.materialization_policy,
            "per_trial_kd_enabled": self.per_trial_kd_enabled,
            "per_trial_tinybenchmarks_enabled": self.per_trial_tinybenchmarks_enabled,
            "per_trial_deployment_benchmark_mode": self.per_trial_deployment_benchmark_mode,
            "per_trial_quality_gate_stage": self.per_trial_quality_gate_stage,
            "deferred_benchmark_objective_latency_source": self.deferred_benchmark_objective_latency_source,
            "per_trial_optimizer_latency_source": self.per_trial_optimizer_latency_source,
            "finalist_top_k": self.finalist_top_k,
            "objective_priority_mode": self.objective_priority_mode,
            "objective_quality_target_retention": self.objective_quality_target_retention,
            "objective_quality_weight": self.objective_quality_weight,
            "objective_latency_weight": self.objective_latency_weight,
            "finalist_selection_mode": self.finalist_selection_mode,
            "search_gpu_devices": list(self.search_gpu_devices),
            "search_parallelism": self.search_parallelism,
            "search_workers_per_gpu": self.search_workers_per_gpu,
            "search_worker_gpu_assignments": list(
                _search_worker_gpu_assignments(
                    QwenMultiObjectiveConfig(
                        search_gpu_devices=self.search_gpu_devices,
                        search_parallelism=self.search_parallelism,
                        search_workers_per_gpu=self.search_workers_per_gpu,
                    ),
                    self.trial_count,
                )
            ),
            "search_worker_gpu_density": _search_worker_gpu_density(
                _search_worker_gpu_assignments(
                    QwenMultiObjectiveConfig(
                        search_gpu_devices=self.search_gpu_devices,
                        search_parallelism=self.search_parallelism,
                        search_workers_per_gpu=self.search_workers_per_gpu,
                    ),
                    self.trial_count,
                )
            ),
            "baseline_gpu_devices": list(self.baseline_gpu_devices),
            "baseline_max_parallelism": self.baseline_max_parallelism,
            "benchmark_gpu_devices": list(self.benchmark_gpu_devices),
            "benchmark_max_parallelism": self.benchmark_max_parallelism,
            "benchmark_isolation_mode": benchmark_isolation_mode,
            "benchmark_isolation_interval_trials": self.benchmark_isolation_interval_trials,
            "benchmark_isolation_sample_rate": self.benchmark_isolation_sample_rate,
            "finalist_materialization_parallelism": self.finalist_materialization_parallelism,
            "kd_gpu_devices": list(self.kd_gpu_devices),
            "pareto_finalist_top_k": self.pareto_finalist_top_k,
            "kd_mode": self.kd_mode,
            "kd_epochs": self.kd_epochs,
            "pareto_retained_count": self.pareto_retained_count,
            "pareto_skipped_count": self.pareto_skipped_count,
            "extra_quality_finalist_count": self.extra_quality_finalist_count,
            "latency_calibration_enabled": self.latency_calibration_enabled,
            "latency_calibration_count": self.latency_calibration_count,
            "latency_calibration_pct_gap_threshold": self.latency_calibration_pct_gap_threshold,
            "checkpoint_materialization_enabled": self.checkpoint_materialization_enabled,
            "checkpoint_interval_trials": self.checkpoint_interval_trials,
            "checkpoint_interval_seconds": self.checkpoint_interval_seconds,
            "checkpoint_top_k": self.checkpoint_top_k,
            "checkpoint_retention_limit": self.checkpoint_retention_limit,
            "checkpoint_selection_mode": self.checkpoint_selection_mode,
            "checkpoint_tinybenchmarks_enabled": self.checkpoint_tinybenchmarks_enabled,
            "min_free_disk_gb": self.min_free_disk_gb,
            "fail_hard_on_candidate_failures": self.fail_hard_on_candidate_failures,
            "width_pruning_group_map_path": self.width_pruning_group_map_path,
            "width_pruning_group_map_hash": self.width_pruning_group_map_hash,
            "width_search_parameters": dict(self.width_search_parameters),
            "width_recipe_bundle_catalog_artifact": "qwen-width-recipe-bundle-catalog.json"
            if dict(self.width_search_parameters.get("width_recipe_bundle_catalog_summary", {}) or {}).get("enabled")
            else "",
            "run_parameters": run_parameters,
            "resource_requests": dict(self.resource_requests),
            "runtime_environment": dict(self.runtime_environment),
            "replay_metadata": dict(self.replay_metadata),
            "checkpoint_materializations": [checkpoint.to_dict() for checkpoint in self.checkpoint_materializations],
            "baseline_enabled": self.baseline_enabled,
            "baseline_metrics": dict(self.baseline_metrics),
            "baseline_benchmark_contract": dict(self.baseline_benchmark_contract),
            "baseline_reuse": dict(self.baseline_reuse),
            "baseline_performance_summary": _baseline_performance_summary(self.baseline_metrics),
            "benchmark_equivalence_summary": _benchmark_equivalence_summary(self),
            "finalist_performance_summary": _finalist_performance_summary(self),
            "structural_materialization_validation_summary": _structural_materialization_validation_summary(self),
            "finalist_failure_summary": _finalist_failure_summary(self),
            "quality_assessment_summary": _quality_assessment_summary(self),
            "operational_summary": _operational_summary(self),
            "adaptive_search_scope_identity": dict(self.adaptive_search_scope_identity),
            "generation_latency_summary": _generation_latency_summary(self),
            "search_throughput_summary": _search_throughput_summary(self),
            "search_space_efficiency_summary": _search_space_efficiency_summary(self),
            "search_worker_utilization_summary": _search_worker_utilization_rows(self),
            "search_worker_density_summary": _search_worker_density_rows(self),
            "stage_timing_summary": _stage_timing_summary(self),
            "kd_timing_summary": _kd_timing_summary(self.trials),
            "convergence_artifacts": _convergence_artifact_references(),
            "exit_decision": dict(self.exit_decision),
            "latency_calibration_analysis_summary": _latency_calibration_analysis(self)["summary"],
            "latency_calibration_artifacts": _latency_calibration_artifact_references(),
            "quality_calibration_analysis_summary": _quality_calibration_analysis(self)["summary"],
            "quality_calibration_artifacts": _quality_calibration_artifact_references(),
            "adaptive_reject_learning_summary": _adaptive_reject_learning_summary(self),
            "adaptive_reject_learning_artifacts": _adaptive_reject_artifact_references(),
            "adaptive_search_weights_summary": _adaptive_search_weights_summary(self),
            "adaptive_search_weights_artifacts": _adaptive_search_weight_artifact_references(),
            "attention_width_mode_outcome_summary": _attention_width_mode_outcome_summary(self),
            "attention_width_viability_summary": _attention_width_viability_summary(self),
            "trials": [trial.to_dict() for trial in self.trials],
        }


@dataclass(frozen=True)
class _CheckpointTrigger:
    label: str
    trigger_type: str
    interval_boundary: int | None = None
    target_trial_number: int | None = None


@dataclass
class _CheckpointState:
    records: list[QwenCheckpointMaterializationRecord] = field(default_factory=list)
    last_trial_count: int = 0
    last_trial_interval_boundary: int | None = None
    last_monotonic: float = 0.0


def run_qwen_multi_objective_optimization(
    config: QwenMultiObjectiveConfig | None = None,
    *,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport] = run_tinybenchmarks,
) -> QwenMultiObjectiveReport:
    """Run per-trial Qwen optimization and write aggregate Pareto artifacts."""

    run_config = _with_multi_objective_heldout_prompts(
        _config_with_normalized_benchmark_isolation_mode(config or QwenMultiObjectiveConfig())
    )
    _validate_config(run_config)
    start = time.monotonic()
    run_config.output_dir.mkdir(parents=True, exist_ok=True)
    _ensure_min_free_disk(run_config.output_dir, run_config.min_free_disk_gb)
    _emit_optimizer_stage("baseline_evaluation", "start", run_config)
    if run_config.skip_baseline_benchmark:
        baseline_reuse_result = _reuse_baseline_evaluation(run_config)
        baseline_metrics = baseline_reuse_result["metrics"]
        baseline_benchmark_contract = baseline_reuse_result["baseline_benchmark_contract"]
        baseline_reuse = baseline_reuse_result["reuse"]
    else:
        baseline_metrics = _run_baseline_evaluation(run_config, tinybenchmarks_runner)
        baseline_benchmark_contract = _read_baseline_benchmark_contract(run_config.output_dir / "baseline")
        baseline_reuse = _measured_baseline_reuse_summary(run_config)
    _emit_optimizer_stage("baseline_evaluation", "complete", run_config)
    _emit_optimizer_stage("width_group_discovery", "start", run_config)
    resident_quality_evaluator: QwenResidentQualityEvaluator | _ResidentQualityEvaluatorInitFailure | None = None
    if _use_parallel_search(
        run_config,
        tinybenchmarks_runner,
    ):
        run_config = _with_width_pruning_group_preflight(run_config)
    elif run_config.materialization_policy == MATERIALIZATION_POLICY_LEAN:
        try:
            resident_quality_evaluator = _resident_quality_evaluator_for_lean(run_config)
        except Exception as exc:
            resident_quality_evaluator = _ResidentQualityEvaluatorInitFailure(exc)
        else:
            run_config = _with_resident_width_pruning_group_map(run_config, resident_quality_evaluator)
    else:
        run_config = _with_width_pruning_group_preflight(run_config)
    _validate_categorical_width_recipe_contexts(run_config.search_space)
    _enforce_search_space_efficiency_strict(run_config)
    _emit_optimizer_stage(
        "width_group_discovery",
        "complete",
        run_config,
        width_pruning_group_map_hash=run_config.width_pruning_group_map_hash or "",
    )
    trial_results: list[QwenMultiObjectiveTrialResult] = []
    seen_recipe_keys: set[str] = set()
    duplicate_candidate_count = 0
    exhausted_search_space = False
    deadline_gate = _deadline_gate(run_config, start)
    checkpoint_state = _CheckpointState(last_monotonic=start)
    adaptive_reject_state = _AdaptiveRejectLearningState(run_config)
    adaptive_search_state = _AdaptiveSearchWeightState(run_config)

    if run_config.use_optuna:
        _emit_optimizer_stage("optuna_search", "start", run_config)
        duplicate_candidate_count, exhausted_search_space = _run_optuna_trials(
            run_config,
            trial_results,
            tinybenchmarks_runner,
            seen_recipe_keys,
            start,
            deadline_gate,
            resident_quality_evaluator,
            checkpoint_state,
            baseline_metrics,
            adaptive_reject_state,
            adaptive_search_state,
        )
        _emit_optimizer_stage("optuna_search", "complete", run_config, trial_count=len(trial_results))
    else:
        _emit_optimizer_stage("deterministic_search", "start", run_config)
        trial_number = 0
        while _should_start_next_trial(run_config, start, deadline_gate, trial_number, exhausted_search_space):
            trial = DeterministicTrial(trial_number)
            params = sample_qwen_multi_objective_params(
                trial,
                run_config.search_space,
                adaptive_search_state=adaptive_search_state,
            )
            deduped = _record_qwen_recipe(params, seen_recipe_keys, run_config.search_space)
            duplicate_candidate_count += int(deduped.duplicate)
            exhausted_search_space = exhausted_search_space or deduped.exhausted_search_space
            seen_recipe_keys.add(_recipe_key_from_params(params))
            decision = adaptive_reject_state.decision(params)
            if decision.action == "prune":
                result = _adaptive_reject_pruned_trial_result(trial_number, params, run_config, decision)
            else:
                result = _run_trial_with_resident_quality_evaluator(
                    trial_number,
                    params,
                    run_config,
                    tinybenchmarks_runner=tinybenchmarks_runner,
                    resident_quality_evaluator=resident_quality_evaluator,
                    baseline_metrics=baseline_metrics,
                    adaptive_reject_decision=decision if decision.action == "bias" else None,
                )
            result = _annotate_search_space_metrics(result, deduped)
            result = _with_objective_scores_and_tracking(run_config, result, baseline_metrics)
            trial_results.append(result)
            adaptive_reject_state.observe(result)
            adaptive_search_state.observe(result)
            _maybe_materialize_checkpoint(
                run_config,
                trial_results,
                checkpoint_state,
                tinybenchmarks_runner,
                start,
                baseline_metrics,
            )
            trial_number += 1
        _emit_optimizer_stage("deterministic_search", "complete", run_config, trial_count=len(trial_results))

    pareto_front, pareto_numbers, retained_pareto_numbers, finalist_numbers, ranked = _rank_trials_for_report(
        run_config,
        trial_results,
    )
    if (
        run_config.materialization_policy == MATERIALIZATION_POLICY_PER_TRIAL
        and run_config.per_trial_deployment_benchmark_mode == PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED
    ):
        deferred_count = sum(1 for result in ranked if _per_trial_deployment_benchmark_deferred(result))
        _emit_optimizer_stage("deferred_deployment_benchmark", "start", run_config, deferred_count=deferred_count)
        ranked = _benchmark_deferred_per_trial_candidates(run_config, ranked, baseline_metrics)
        pareto_front, pareto_numbers, retained_pareto_numbers, finalist_numbers, ranked = _rank_trials_for_report(
            run_config,
            ranked,
        )
        _emit_optimizer_stage("deferred_deployment_benchmark", "complete", run_config, deferred_count=deferred_count)
    if run_config.materialization_policy == MATERIALIZATION_POLICY_LEAN:
        _emit_optimizer_stage("finalist_materialization", "start", run_config, finalist_count=len(finalist_numbers))
        ranked = _materialize_lean_finalists(run_config, ranked, tinybenchmarks_runner, baseline_metrics)
        _emit_optimizer_stage("finalist_materialization", "complete", run_config, finalist_count=len(finalist_numbers))
    else:
        ranked = _apply_per_trial_artifact_retention(run_config, ranked)

    wall_clock_seconds = round(time.monotonic() - start, 6)
    report = QwenMultiObjectiveReport(
        run_id=run_config.run_id,
        study_name=run_config.study_name,
        directions=("maximize", "minimize"),
        trial_count=len(ranked),
        completed_count=sum(1 for result in ranked if result.state == "COMPLETE"),
        failed_count=sum(1 for result in ranked if result.state not in {"COMPLETE", "PRUNED"}),
        pareto_count=len(pareto_front),
        unique_candidate_count=len(seen_recipe_keys),
        duplicate_candidate_count=duplicate_candidate_count,
        duplicate_pruned_count=sum(
            1 for result in ranked if result.metrics.get("search_space.duplicate_pruned") == 1.0
        ),
        pruned_count=sum(1 for result in ranked if result.state == "PRUNED"),
        exhausted_search_space=exhausted_search_space,
        requested_duration_seconds=_requested_duration_seconds(start, deadline_gate),
        effective_duration_gate=deadline_gate.source if deadline_gate else None,
        stop_reason=_stop_reason(run_config, start, deadline_gate, len(ranked), exhausted_search_space),
        wall_clock_seconds=wall_clock_seconds,
        materialization_policy=run_config.materialization_policy,
        per_trial_kd_enabled=run_config.per_trial_kd_enabled,
        per_trial_tinybenchmarks_enabled=run_config.per_trial_tinybenchmarks_enabled,
        per_trial_deployment_benchmark_mode=run_config.per_trial_deployment_benchmark_mode,
        per_trial_quality_gate_stage=_effective_per_trial_quality_gate_stage(run_config),
        deferred_benchmark_objective_latency_source=run_config.deferred_benchmark_objective_latency_source,
        per_trial_optimizer_latency_source=run_config.per_trial_optimizer_latency_source,
        finalist_top_k=run_config.finalist_top_k,
        objective_priority_mode=run_config.objective_priority_mode,
        objective_quality_target_retention=run_config.objective_quality_target_retention,
        objective_quality_weight=run_config.objective_quality_weight,
        objective_latency_weight=run_config.objective_latency_weight,
        finalist_selection_mode=run_config.finalist_selection_mode,
        search_gpu_devices=run_config.search_gpu_devices,
        search_parallelism=run_config.search_parallelism,
        search_workers_per_gpu=run_config.search_workers_per_gpu,
        baseline_gpu_devices=run_config.baseline_gpu_devices,
        baseline_max_parallelism=run_config.baseline_max_parallelism,
        benchmark_gpu_devices=run_config.benchmark_gpu_devices,
        benchmark_max_parallelism=run_config.benchmark_max_parallelism,
        benchmark_isolation_mode=run_config.benchmark_isolation_mode,
        benchmark_isolation_interval_trials=run_config.benchmark_isolation_interval_trials,
        benchmark_isolation_sample_rate=run_config.benchmark_isolation_sample_rate,
        finalist_materialization_parallelism=run_config.finalist_materialization_parallelism,
        kd_gpu_devices=run_config.kd_gpu_devices,
        pareto_finalist_top_k=run_config.pareto_finalist_top_k,
        kd_mode=run_config.kd_mode,
        kd_epochs=run_config.kd_epochs,
        pareto_retained_count=len(retained_pareto_numbers),
        pareto_skipped_count=max(0, len(pareto_numbers) - len(retained_pareto_numbers)),
        extra_quality_finalist_count=sum(1 for result in ranked if result.extra_quality_finalist),
        latency_calibration_enabled=run_config.latency_calibration_enabled,
        latency_calibration_count=run_config.latency_calibration_count,
        latency_calibration_pct_gap_threshold=run_config.latency_calibration_pct_gap_threshold,
        checkpoint_materialization_enabled=run_config.checkpoint_materialization_enabled,
        checkpoint_interval_trials=run_config.checkpoint_interval_trials,
        checkpoint_interval_seconds=run_config.checkpoint_interval_seconds,
        checkpoint_top_k=run_config.checkpoint_top_k,
        checkpoint_retention_limit=run_config.checkpoint_retention_limit,
        checkpoint_selection_mode=run_config.checkpoint_selection_mode,
        checkpoint_tinybenchmarks_enabled=run_config.checkpoint_tinybenchmarks_enabled,
        min_free_disk_gb=run_config.min_free_disk_gb,
        fail_hard_on_candidate_failures=run_config.fail_hard_on_candidate_failures,
        width_pruning_group_map_path=run_config.width_pruning_group_map_path,
        width_pruning_group_map_hash=run_config.width_pruning_group_map_hash,
        checkpoint_materializations=tuple(checkpoint_state.records),
        baseline_enabled=run_config.baseline_enabled,
        baseline_metrics=baseline_metrics,
        baseline_benchmark_contract=baseline_benchmark_contract,
        baseline_reuse=baseline_reuse,
        model_id=run_config.model_id,
        mlflow_experiment_name=run_config.mlflow_experiment_name,
        image_reference=_runtime_image_reference(),
        resource_requests=_runtime_resource_requests(),
        width_search_parameters=_width_search_parameters(run_config),
        width_recipe_bundle_catalog=_width_recipe_bundle_catalog_payload(run_config.search_space),
        run_parameters=_run_parameters(run_config),
        runtime_environment=_runtime_environment_summary(run_config),
        adaptive_search_scope_identity=_adaptive_search_scope_identity(run_config),
        adaptive_reject_learning_enabled=run_config.adaptive_reject_learning_enabled,
        adaptive_reject_pruning_enabled=run_config.adaptive_reject_pruning_enabled,
        adaptive_reject_min_samples=run_config.adaptive_reject_min_samples,
        adaptive_reject_confidence_threshold=run_config.adaptive_reject_confidence_threshold,
        adaptive_reject_max_bias_multiplier=run_config.adaptive_reject_max_bias_multiplier,
        adaptive_search_weights_enabled=run_config.adaptive_search_weights_enabled,
        adaptive_search_weight_min_samples=run_config.adaptive_search_weight_min_samples,
        adaptive_search_weight_reward_weight=run_config.adaptive_search_weight_reward_weight,
        adaptive_search_weight_reject_weight=run_config.adaptive_search_weight_reject_weight,
        adaptive_search_weight_exploration_weight=run_config.adaptive_search_weight_exploration_weight,
        adaptive_search_weight_coverage_weight=run_config.adaptive_search_weight_coverage_weight,
        adaptive_search_weight_min_weight=run_config.adaptive_search_weight_min_weight,
        adaptive_search_weight_max_weight=run_config.adaptive_search_weight_max_weight,
        adaptive_search_weight_hard_pruning_enabled=run_config.adaptive_search_weight_hard_pruning_enabled,
        adaptive_search_weight_hard_prune_min_samples=run_config.adaptive_search_weight_hard_prune_min_samples,
        adaptive_search_weight_hard_prune_reject_rate=run_config.adaptive_search_weight_hard_prune_reject_rate,
        adaptive_search_weight_dimensions=run_config.adaptive_search_weight_dimensions,
        trials=ranked,
    )
    report = replace(report, exit_decision=_optimizer_exit_decision(report).to_dict())
    _emit_benchmark_equivalence_events(run_config, _benchmark_equivalence_summary(report))
    _write_reports(run_config.output_dir, report, pareto_front)
    _log_report_summary_to_mlflow(run_config, report)
    _emit_optimizer_stage("reporting", "complete", run_config, completed_count=report.completed_count, failed_count=report.failed_count)
    return report


def run_qwen_multi_objective_replay(
    config: QwenMultiObjectiveConfig,
    replay_config: QwenReplayConfig,
    *,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport] = run_tinybenchmarks,
) -> QwenMultiObjectiveReport:
    config = _with_multi_objective_heldout_prompts(_config_with_normalized_benchmark_isolation_mode(config))
    _validate_config(config)
    _validate_replay_config(replay_config)
    start = time.monotonic()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    _ensure_min_free_disk(config.output_dir, config.min_free_disk_gb)
    source = _resolve_replay_source_report(config, replay_config)
    source_payload = json.loads(source.report_path.read_text(encoding="utf-8"))
    source_trials = tuple(_trial_result_from_report_payload(item) for item in source_payload.get("trials", ()))
    completed_source_trials = tuple(trial for trial in source_trials if trial.state == "COMPLETE")
    baseline_metrics = {
        str(key): float(value)
        for key, value in dict(source_payload.get("baseline_metrics", {}) or {}).items()
        if _optional_float(value) is not None
    }
    source_run_parameters = dict(source_payload.get("run_parameters", {}) or {})
    source_warnings = _replay_source_config_warnings(source_payload)
    if source_warnings and replay_config.strict_source_config:
        raise RuntimeError("invalid replay source config: " + "; ".join(source_warnings))
    source_model_id = _replay_source_model_id(source_payload)
    replay_config_effective = replace(config, model_id=source_model_id) if source_model_id else config
    replay_config_effective = _with_replay_source_width_group_map(replay_config_effective, source_payload, source)
    objective_priority_mode = str(
        source_payload.get("objective_priority_mode")
        or source_run_parameters.get("objective_priority_mode")
        or replay_config_effective.objective_priority_mode
    )
    objective_quality_target_retention = _optional_float(
        source_payload.get("objective_quality_target_retention")
        if source_payload.get("objective_quality_target_retention") is not None
        else source_run_parameters.get("objective_quality_target_retention")
    )
    if objective_quality_target_retention is None:
        objective_quality_target_retention = replay_config_effective.objective_quality_target_retention
    objective_quality_weight = _optional_float(
        source_payload.get("objective_quality_weight")
        if source_payload.get("objective_quality_weight") is not None
        else source_run_parameters.get("objective_quality_weight")
    )
    objective_latency_weight = _optional_float(
        source_payload.get("objective_latency_weight")
        if source_payload.get("objective_latency_weight") is not None
        else source_run_parameters.get("objective_latency_weight")
    )
    replay_config_effective = replace(
        replay_config_effective,
        objective_priority_mode=objective_priority_mode,
        objective_quality_target_retention=objective_quality_target_retention,
        objective_quality_weight=(
            float(objective_quality_weight)
            if objective_quality_weight is not None
            else float(replay_config_effective.objective_quality_weight)
        ),
        objective_latency_weight=(
            float(objective_latency_weight)
            if objective_latency_weight is not None
            else float(replay_config_effective.objective_latency_weight)
        ),
    )
    selected_numbers = _select_replay_trial_numbers(
        source_trials,
        replay_config,
        finalist_top_k=config.finalist_top_k,
        pareto_finalist_top_k=config.pareto_finalist_top_k,
        finalist_selection_mode=config.finalist_selection_mode,
    )
    pareto_front = _compute_pareto_front(completed_source_trials)
    pareto_numbers = {point.trial_number for point in pareto_front}
    retained_pareto_numbers = _select_pareto_finalist_trial_numbers(
        completed_source_trials,
        pareto_numbers,
        config.pareto_finalist_top_k,
    )
    replay_ranked = _rank_trials(
        completed_source_trials,
        pareto_numbers,
        selected_numbers,
        retained_pareto_numbers=retained_pareto_numbers,
        finalist_selection_mode=config.finalist_selection_mode,
    )
    replay_ranked = tuple(
        replace(
            trial,
            finalist_candidate=trial.trial_number in selected_numbers,
            finalist_selection_mode=config.finalist_selection_mode if trial.trial_number in selected_numbers else "",
        )
        for trial in replay_ranked
    )
    if replay_config_effective.materialization_policy != MATERIALIZATION_POLICY_LEAN:
        raise RuntimeError("qwen replay currently supports lean materialization only")
    _emit_optimizer_stage(
        "replay_materialization",
        "start",
        replay_config_effective,
        finalist_count=len(selected_numbers),
    )
    replay_source_output_dir = _replay_source_output_dir(replay_config, source)
    if replay_source_output_dir is None and source.source_type == "mlflow":
        replay_source_output_dir = _download_replay_trial_quality_artifacts_from_mlflow(
            replay_config_effective,
            replay_ranked,
        )
    replay_ranked = _materialize_lean_finalists(
        replay_config_effective,
        replay_ranked,
        tinybenchmarks_runner,
        baseline_metrics,
        source_output_dir=replay_source_output_dir,
    )
    _emit_optimizer_stage(
        "replay_materialization",
        "complete",
        replay_config_effective,
        finalist_count=len(selected_numbers),
    )
    wall_clock_seconds = round(time.monotonic() - start, 6)
    replay_metadata = {
        "schema_version": "qwen-materialization-replay-v1",
        "run_type": "replay",
        "source_priority": replay_config.source_priority,
        "source_type": source.source_type,
        "source_report_path": str(source.report_path),
        "source_job_dir": str(replay_config.source_job_dir or ""),
        "source_mlflow_run_id": replay_config.source_mlflow_run_id or "",
        "source_run_id": str(source_payload.get("run_id", "")),
        "source_job_name": str(source_payload.get("runtime_environment", {}).get("job", "")),
        "source_model_id": source_model_id,
        "requested_model_id": config.model_id,
        "effective_model_id": replay_config_effective.model_id,
        "selection_mode": replay_config.selection_mode,
        "selected_trial_numbers": sorted(selected_numbers),
        "strict_source_config": replay_config.strict_source_config,
        "source_config_warnings": source_warnings,
        "source_run_parameters": source_run_parameters,
        "effective_run_parameters": _run_parameters(replay_config_effective),
        "user_overrides": _replay_user_overrides(source_run_parameters, _run_parameters(replay_config_effective)),
        "baseline_decision": "source_reused",
    }
    report = QwenMultiObjectiveReport(
        run_id=config.run_id,
        study_name=config.study_name,
        directions=("maximize", "minimize"),
        trial_count=len(replay_ranked),
        completed_count=sum(1 for result in replay_ranked if result.state == "COMPLETE"),
        failed_count=sum(1 for result in replay_ranked if result.state not in {"COMPLETE", "PRUNED"}),
        pareto_count=len(pareto_front),
        unique_candidate_count=len({_architecture_selection_key(trial) for trial in completed_source_trials}),
        duplicate_candidate_count=0,
        duplicate_pruned_count=0,
        pruned_count=sum(1 for result in replay_ranked if result.state == "PRUNED"),
        exhausted_search_space=False,
        requested_duration_seconds=None,
        effective_duration_gate=None,
        stop_reason="replay_materialization_complete",
        wall_clock_seconds=wall_clock_seconds,
        materialization_policy=replay_config_effective.materialization_policy,
        per_trial_kd_enabled=replay_config_effective.per_trial_kd_enabled,
        per_trial_tinybenchmarks_enabled=replay_config_effective.per_trial_tinybenchmarks_enabled,
        per_trial_deployment_benchmark_mode=replay_config_effective.per_trial_deployment_benchmark_mode,
        per_trial_quality_gate_stage=_effective_per_trial_quality_gate_stage(replay_config_effective),
        deferred_benchmark_objective_latency_source=replay_config_effective.deferred_benchmark_objective_latency_source,
        per_trial_optimizer_latency_source=replay_config_effective.per_trial_optimizer_latency_source,
        objective_priority_mode=replay_config_effective.objective_priority_mode,
        objective_quality_target_retention=replay_config_effective.objective_quality_target_retention,
        objective_quality_weight=replay_config_effective.objective_quality_weight,
        objective_latency_weight=replay_config_effective.objective_latency_weight,
        finalist_top_k=replay_config_effective.finalist_top_k,
        finalist_selection_mode=replay_config_effective.finalist_selection_mode,
        search_gpu_devices=replay_config_effective.search_gpu_devices,
        search_parallelism=replay_config_effective.search_parallelism,
        search_workers_per_gpu=replay_config_effective.search_workers_per_gpu,
        baseline_gpu_devices=replay_config_effective.baseline_gpu_devices,
        baseline_max_parallelism=replay_config_effective.baseline_max_parallelism,
        benchmark_gpu_devices=replay_config_effective.benchmark_gpu_devices,
        benchmark_max_parallelism=replay_config_effective.benchmark_max_parallelism,
        benchmark_isolation_mode=replay_config_effective.benchmark_isolation_mode,
        benchmark_isolation_interval_trials=replay_config_effective.benchmark_isolation_interval_trials,
        benchmark_isolation_sample_rate=replay_config_effective.benchmark_isolation_sample_rate,
        pareto_finalist_top_k=replay_config_effective.pareto_finalist_top_k,
        kd_mode=replay_config_effective.kd_mode,
        kd_epochs=replay_config_effective.kd_epochs,
        pareto_retained_count=len(retained_pareto_numbers & selected_numbers),
        pareto_skipped_count=max(0, len(pareto_numbers) - len(retained_pareto_numbers & selected_numbers)),
        extra_quality_finalist_count=sum(1 for result in replay_ranked if result.extra_quality_finalist),
        latency_calibration_enabled=replay_config_effective.latency_calibration_enabled,
        latency_calibration_count=replay_config_effective.latency_calibration_count,
        latency_calibration_pct_gap_threshold=replay_config_effective.latency_calibration_pct_gap_threshold,
        checkpoint_materialization_enabled=False,
        min_free_disk_gb=replay_config_effective.min_free_disk_gb,
        fail_hard_on_candidate_failures=replay_config_effective.fail_hard_on_candidate_failures,
        width_pruning_group_map_path=replay_config_effective.width_pruning_group_map_path,
        width_pruning_group_map_hash=replay_config_effective.width_pruning_group_map_hash,
        baseline_enabled=False,
        baseline_metrics=baseline_metrics,
        baseline_benchmark_contract=dict(source_payload.get("baseline_benchmark_contract", {}) or {}),
        model_id=replay_config_effective.model_id,
        mlflow_experiment_name=replay_config_effective.mlflow_experiment_name,
        image_reference=_runtime_image_reference(),
        resource_requests=_runtime_resource_requests(),
        width_search_parameters=dict(source_payload.get("width_search_parameters", {}) or _width_search_parameters(replay_config_effective)),
        run_parameters=_run_parameters(replay_config_effective),
        runtime_environment=_runtime_environment_summary(replay_config_effective),
        replay_metadata=replay_metadata,
        adaptive_search_scope_identity=_adaptive_search_scope_identity(replay_config_effective),
        trials=replay_ranked,
    )
    report = replace(report, exit_decision=_optimizer_exit_decision(report).to_dict())
    _write_reports(config.output_dir, report, pareto_front)
    _log_report_summary_to_mlflow(config, report)
    _emit_optimizer_stage(
        "replay_reporting",
        "complete",
        replay_config_effective,
        completed_count=report.completed_count,
        failed_count=report.failed_count,
    )
    return report


@dataclass(frozen=True)
class _ReplaySourceReport:
    report_path: Path
    source_type: str


def _validate_replay_config(config: QwenReplayConfig) -> None:
    if config.source_priority not in REPLAY_SOURCE_PRIORITIES:
        raise ValueError(f"replay_source_priority must be one of {', '.join(REPLAY_SOURCE_PRIORITIES)}")
    if config.selection_mode not in REPLAY_SELECTION_MODES:
        raise ValueError(f"replay_selection_mode must be one of {', '.join(REPLAY_SELECTION_MODES)}")
    if config.selection_mode == REPLAY_SELECTION_MODE_EXPLICIT and not config.trial_numbers:
        raise ValueError("explicit replay selection requires replay trial numbers")
    if any(number < 0 for number in config.trial_numbers):
        raise ValueError("replay trial numbers cannot be negative")
    if not config.source_job_dir and not config.source_mlflow_run_id:
        raise ValueError("replay requires a source job directory or MLflow run id")


def _resolve_replay_source_report(
    config: QwenMultiObjectiveConfig,
    replay_config: QwenReplayConfig,
) -> _ReplaySourceReport:
    attempts: list[str] = []
    ordered_sources = _replay_ordered_sources(replay_config.source_priority)
    for source_type in ordered_sources:
        if source_type == "job_dir":
            if not replay_config.source_job_dir:
                attempts.append("job_dir: not configured")
                continue
            report_path = replay_config.source_job_dir / REPLAY_REPORT_ARTIFACT_NAME
            if report_path.exists():
                return _ReplaySourceReport(report_path=report_path, source_type=source_type)
            attempts.append(f"job_dir: missing {report_path}")
        if source_type == "mlflow":
            if not replay_config.source_mlflow_run_id:
                attempts.append("mlflow: not configured")
                continue
            try:
                report_path = _download_replay_report_from_mlflow(config, replay_config.source_mlflow_run_id)
            except Exception as exc:
                attempts.append(f"mlflow: {exc}")
                continue
            if report_path.exists():
                return _ReplaySourceReport(report_path=report_path, source_type=source_type)
            attempts.append(f"mlflow: missing downloaded {report_path}")
    raise RuntimeError(
        "unable to resolve replay source report: "
        f"source_priority={replay_config.source_priority}; "
        f"source_mlflow_run_id={replay_config.source_mlflow_run_id or ''}; "
        f"source_job_dir={replay_config.source_job_dir or ''}; "
        f"required_artifact={REPLAY_REPORT_ARTIFACT_NAME}; attempts={attempts}"
    )


def _replay_ordered_sources(source_priority: str) -> tuple[str, ...]:
    if source_priority == REPLAY_SOURCE_PRIORITY_MLFLOW_THEN_JOB_DIR:
        return ("mlflow", "job_dir")
    if source_priority == REPLAY_SOURCE_PRIORITY_JOB_DIR_THEN_MLFLOW:
        return ("job_dir", "mlflow")
    if source_priority == REPLAY_SOURCE_PRIORITY_MLFLOW_ONLY:
        return ("mlflow",)
    if source_priority == REPLAY_SOURCE_PRIORITY_JOB_DIR_ONLY:
        return ("job_dir",)
    raise ValueError(f"unsupported replay source priority: {source_priority}")


def _download_replay_report_from_mlflow(config: QwenMultiObjectiveConfig, run_id: str) -> Path:
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install tracking optional dependencies to load replay reports from MLflow") from exc
    if config.mlflow_tracking_uri:
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    dst = config.output_dir / "replay-source" / "mlflow"
    dst.mkdir(parents=True, exist_ok=True)
    downloaded = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path=REPLAY_REPORT_ARTIFACT_NAME,
        dst_path=str(dst),
    )
    return Path(downloaded)


def _download_replay_trial_quality_artifacts_from_mlflow(
    config: QwenMultiObjectiveConfig,
    ranked: Sequence[QwenMultiObjectiveTrialResult],
) -> Path:
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install tracking optional dependencies to load replay trial artifacts from MLflow") from exc
    if config.mlflow_tracking_uri:
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    source_output_dir = config.output_dir / "replay-source" / "mlflow-trials"
    missing: list[str] = []
    sample_numbers = _latency_calibration_sample_numbers(ranked, config.latency_calibration_count)
    for result in ranked:
        should_materialize = result.finalist_candidate or (
            config.latency_calibration_enabled and result.trial_number in sample_numbers
        )
        if not should_materialize or result.state != "COMPLETE":
            continue
        if not result.mlflow_run_id:
            missing.append(f"trial-{result.trial_number:04d}:missing_mlflow_run_id")
            continue
        quality_dir = source_output_dir / f"trial-{result.trial_number:04d}" / "quality"
        quality_dir.mkdir(parents=True, exist_ok=True)
        artifact_root = f"qwen-candidates/{result.candidate_id}"
        try:
            mlflow.artifacts.download_artifacts(
                run_id=result.mlflow_run_id,
                artifact_path=f"{artifact_root}/qwen-quality-search-report.json",
                dst_path=str(quality_dir),
            )
        except Exception as exc:
            missing.append(f"trial-{result.trial_number:04d}:qwen-quality-search-report.json:{exc}")
            continue
        try:
            mlflow.artifacts.download_artifacts(
                run_id=result.mlflow_run_id,
                artifact_path=f"{artifact_root}/qwen-width-pruning-group-map.json",
                dst_path=str(quality_dir),
            )
        except Exception:
            pass
    if missing:
        raise RuntimeError("unable to download replay trial quality artifacts from MLflow: " + "; ".join(missing))
    return source_output_dir


def _replay_source_output_dir(replay_config: QwenReplayConfig, source: _ReplaySourceReport) -> Path | None:
    if source.source_type == "job_dir":
        if replay_config.source_job_dir and replay_config.source_job_dir.exists():
            return replay_config.source_job_dir
        return source.report_path.parent
    return None


def _trial_result_from_report_payload(payload: Mapping[str, object]) -> QwenMultiObjectiveTrialResult:
    return QwenMultiObjectiveTrialResult(
        trial_number=int(payload["trial_number"]),
        candidate_id=str(payload["candidate_id"]),
        params=dict(payload.get("params", {}) or {}),
        benchmark_score=float(payload.get("benchmark_score", 0.0) or 0.0),
        latency_p95_seconds=float(payload.get("latency_p95_seconds", FAILED_TRIAL_LATENCY_P95_SECONDS) or 0.0),
        state=str(payload.get("state", "FAIL")),
        pareto_candidate=bool(payload.get("pareto_candidate", False)),
        materialization_policy=str(payload.get("materialization_policy", MATERIALIZATION_POLICY_LEAN)),
        finalist_candidate=False,
        search_gpu_device=_optional_str(payload.get("search_gpu_device")),
        search_worker_index=_optional_int(payload.get("search_worker_index")),
        search_started_at=_optional_float(payload.get("search_started_at")),
        search_finished_at=_optional_float(payload.get("search_finished_at")),
        search_latency_semantics=str(payload.get("search_latency_semantics", "") or ""),
        benchmark_gpu_device=_optional_str(payload.get("benchmark_gpu_device")),
        benchmark_started_at=_optional_float(payload.get("benchmark_started_at")),
        benchmark_finished_at=_optional_float(payload.get("benchmark_finished_at")),
        benchmark_isolation_mode=str(payload.get("benchmark_isolation_mode", BENCHMARK_ISOLATION_NONE)),
        benchmark_isolation_applied=bool(payload.get("benchmark_isolation_applied", False)),
        objective_quality_score=_optional_float(payload.get("objective_quality_score")),
        objective_latency_score=_optional_float(payload.get("objective_latency_score")),
        objective_quality_retention=_optional_float(payload.get("objective_quality_retention")),
        objective_quality_saturated=bool(payload.get("objective_quality_saturated", False)),
        objective_priority_mode=str(payload.get("objective_priority_mode", OBJECTIVE_PRIORITY_MODE_PARETO)),
        materialized=False,
        artifact_uri=None,
        mlflow_run_id=_optional_str(payload.get("mlflow_run_id")),
        recipe=dict(payload.get("recipe", {}) or {}),
        metrics={str(key): float(value) for key, value in dict(payload.get("metrics", {}) or {}).items() if _optional_float(value) is not None},
        benchmark_contract=dict(payload.get("benchmark_contract", {}) or {}),
        failure_modes=tuple(str(item) for item in payload.get("failure_modes", ()) or ()),
        failure_details=dict(payload.get("failure_details", {}) or {}),
        architecture_hash=str(payload.get("architecture_hash", "")),
        architecture_hash_suffix=str(payload.get("architecture_hash_suffix", "")),
        architecture_descriptor=dict(payload.get("architecture_descriptor", {}) or {}),
    )


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text or None


def _select_replay_trial_numbers(
    trials: Sequence[QwenMultiObjectiveTrialResult],
    replay_config: QwenReplayConfig,
    *,
    finalist_top_k: int,
    pareto_finalist_top_k: int | None,
    finalist_selection_mode: str,
) -> set[int]:
    by_number = {trial.trial_number: trial for trial in trials}
    if replay_config.selection_mode == REPLAY_SELECTION_MODE_EXPLICIT:
        selected = set(replay_config.trial_numbers)
        missing = sorted(selected - set(by_number))
        if missing:
            raise ValueError(f"replay requested unknown trial numbers: {missing}")
        invalid = sorted(number for number in selected if by_number[number].state != "COMPLETE")
        if invalid:
            raise ValueError(f"replay requested non-complete trial numbers: {invalid}")
        missing_recipe = sorted(number for number in selected if not by_number[number].params)
        if missing_recipe:
            raise ValueError(f"replay requested trials without materialization params: {missing_recipe}")
        return selected
    completed_trials = tuple(trial for trial in trials if trial.state == "COMPLETE")
    pareto_numbers = {point.trial_number for point in _compute_pareto_front(completed_trials)}
    return _select_finalist_trial_numbers(
        completed_trials,
        pareto_numbers,
        finalist_top_k,
        pareto_finalist_top_k=pareto_finalist_top_k,
        finalist_selection_mode=finalist_selection_mode,
    )


def _replay_source_config_warnings(payload: Mapping[str, object]) -> list[str]:
    warnings: list[str] = []
    if not isinstance(payload.get("run_parameters"), Mapping):
        warnings.append("missing_run_parameters")
    if not _replay_source_model_id(payload):
        warnings.append("missing_model_id")
    if not isinstance(payload.get("trials"), Sequence) or not payload.get("trials"):
        warnings.append("missing_trials")
    if not isinstance(payload.get("baseline_metrics"), Mapping):
        warnings.append("missing_baseline_metrics")
    return warnings


def _replay_source_model_id(payload: Mapping[str, object]) -> str:
    run_parameters = payload.get("run_parameters", {})
    baseline_contract = payload.get("baseline_benchmark_contract", {})
    candidates: list[object] = [
        payload.get("model_id"),
        dict(run_parameters).get("model_id") if isinstance(run_parameters, Mapping) else None,
    ]
    model_identity = dict(baseline_contract).get("model_identity", {}) if isinstance(baseline_contract, Mapping) else {}
    candidates.append(dict(model_identity).get("model_id") if isinstance(model_identity, Mapping) else None)
    for trial in payload.get("trials", ()) or ():
        if isinstance(trial, Mapping):
            candidates.append(dict(trial.get("recipe", {}) or {}).get("base_model_id"))
    for candidate in candidates:
        if candidate is None:
            continue
        model_id = str(candidate).strip()
        if model_id:
            return model_id
    return ""


def _with_replay_source_width_group_map(
    config: QwenMultiObjectiveConfig,
    source_payload: Mapping[str, object],
    source: _ReplaySourceReport,
) -> QwenMultiObjectiveConfig:
    if config.width_pruning_group_map_path:
        return config
    configured = str(source_payload.get("width_pruning_group_map_path", "") or "")
    candidates = []
    if configured:
        candidates.append(Path(configured))
    candidates.append(source.report_path.parent / "qwen-width-pruning-group-map.json")
    for candidate in candidates:
        if candidate.exists():
            return replace(config, width_pruning_group_map_path=str(candidate))
    return config


def _replay_user_overrides(
    source_parameters: Mapping[str, object],
    effective_parameters: Mapping[str, object],
) -> dict[str, Mapping[str, object]]:
    overrides: dict[str, Mapping[str, object]] = {}
    for key, effective_value in effective_parameters.items():
        if key not in source_parameters:
            continue
        original_value = source_parameters.get(key)
        if original_value != effective_value:
            overrides[str(key)] = {
                "original": original_value,
                "effective": effective_value,
            }
    return overrides


def _compute_pareto_front(trial_results: Sequence[QwenMultiObjectiveTrialResult]) -> tuple[object, ...]:
    completed = tuple(result for result in trial_results if result.state == "COMPLETE")
    by_trial_number = {result.trial_number: result for result in completed}
    objective_front = compute_pareto_front(
        tuple(
            NASTrial(
                number=result.trial_number,
                params=dict(result.params),
                benchmark_score=_trial_objective_quality_score(result),
                latency_p95=_trial_objective_latency_score(result),
                state=TrialState.COMPLETE if result.state == "COMPLETE" else TrialState.FAIL,
                error=";".join(result.failure_modes) if result.failure_modes else None,
            )
            for result in completed
        )
    )
    return tuple(
        QwenParetoReportPoint(
            trial_number=point.trial_number,
            benchmark_score=float(by_trial_number[point.trial_number].benchmark_score),
            latency_p95=float(by_trial_number[point.trial_number].latency_p95_seconds),
            objective_quality_score=float(point.benchmark_score),
            objective_latency_score=float(point.latency_p95),
            params=point.params,
        )
        for point in objective_front
    )


def _rank_trials_for_report(
    config: QwenMultiObjectiveConfig,
    trial_results: Sequence[QwenMultiObjectiveTrialResult],
) -> tuple[tuple[object, ...], set[int], set[int], set[int], tuple[QwenMultiObjectiveTrialResult, ...]]:
    pareto_front = _compute_pareto_front(trial_results)
    pareto_numbers = {point.trial_number for point in pareto_front}
    retained_pareto_numbers = _select_pareto_finalist_trial_numbers(
        trial_results,
        pareto_numbers,
        config.pareto_finalist_top_k,
    )
    finalist_numbers = _select_finalist_trial_numbers(
        trial_results,
        pareto_numbers,
        config.finalist_top_k,
        pareto_finalist_top_k=config.pareto_finalist_top_k,
        finalist_selection_mode=config.finalist_selection_mode,
    )
    ranked = _rank_trials(
        trial_results,
        pareto_numbers,
        finalist_numbers,
        retained_pareto_numbers,
        finalist_selection_mode=config.finalist_selection_mode,
    )
    return pareto_front, pareto_numbers, retained_pareto_numbers, finalist_numbers, ranked


def _trial_objective_quality_score(result: QwenMultiObjectiveTrialResult) -> float:
    if result.objective_quality_score is not None:
        return float(result.objective_quality_score)
    return float(result.benchmark_score)


def _trial_objective_latency_score(result: QwenMultiObjectiveTrialResult) -> float:
    if result.objective_latency_score is not None:
        return float(result.objective_latency_score)
    return float(result.latency_p95_seconds)


def _objective_config_payload(
    config: QwenMultiObjectiveConfig,
    baseline_metrics: Mapping[str, float] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "qwen-objective-config-v1",
        "objective_priority_mode": config.objective_priority_mode,
        "materialization_policy": config.materialization_policy,
    }
    if config.materialization_policy == MATERIALIZATION_POLICY_PER_TRIAL:
        payload.update(
            {
                "per_trial_kd_enabled": bool(config.per_trial_kd_enabled),
                "per_trial_tinybenchmarks_enabled": bool(config.per_trial_tinybenchmarks_enabled),
                "per_trial_deployment_benchmark_mode": config.per_trial_deployment_benchmark_mode,
                "per_trial_quality_gate_stage": _effective_per_trial_quality_gate_stage(config),
                "deferred_benchmark_objective_latency_source": (
                    config.deferred_benchmark_objective_latency_source
                ),
            }
        )
    if config.objective_priority_mode == OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY:
        payload.update(
            {
                "objective_quality_target_retention": config.objective_quality_target_retention,
                "objective_quality_weight": float(config.objective_quality_weight),
                "objective_latency_weight": float(config.objective_latency_weight),
                "objective_baseline_quality_score": _baseline_objective_quality_score(baseline_metrics or {}),
            }
        )
    return payload


def _objective_config_hash(
    config: QwenMultiObjectiveConfig,
    baseline_metrics: Mapping[str, float] | None = None,
) -> str:
    encoded = json.dumps(
        _objective_config_payload(config, baseline_metrics),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _optuna_study_trial_count(study: object) -> int:
    get_trials = getattr(study, "get_trials", None)
    if callable(get_trials):
        try:
            return len(get_trials(deepcopy=False))
        except TypeError:
            return len(get_trials())
    return len(getattr(study, "trials", ()) or ())


def _validate_or_set_optuna_objective_config(
    study: object,
    config: QwenMultiObjectiveConfig,
    baseline_metrics: Mapping[str, float] | None = None,
) -> None:
    if not config.optuna_storage_url:
        return
    expected_hash = _objective_config_hash(config, baseline_metrics)
    expected_payload = _objective_config_payload(config, baseline_metrics)
    user_attrs = dict(getattr(study, "user_attrs", {}) or {})
    existing_hash = str(user_attrs.get(OPTUNA_OBJECTIVE_CONFIG_HASH_ATTR, "") or "")
    trial_count = _optuna_study_trial_count(study)
    if existing_hash and existing_hash != expected_hash and trial_count > 0:
        raise RuntimeError(
            "optuna_objective_config_mismatch: existing stored study objective configuration "
            f"{existing_hash} does not match current configuration {expected_hash}; use a new study_name, "
            "clear the Optuna storage, or rerun with the original objective priority settings."
        )
    if (
        not existing_hash
        and trial_count > 0
        and config.objective_priority_mode != OBJECTIVE_PRIORITY_MODE_PARETO
    ):
        raise RuntimeError(
            "optuna_objective_config_missing: existing stored study has trials but no objective configuration "
            "signature; use a new study_name or clear the Optuna storage before running objective priority modes."
        )
    set_user_attr = getattr(study, "set_user_attr", None)
    if callable(set_user_attr):
        set_user_attr(OPTUNA_OBJECTIVE_CONFIG_HASH_ATTR, expected_hash)
        set_user_attr(OPTUNA_OBJECTIVE_CONFIG_JSON_ATTR, json.dumps(expected_payload, sort_keys=True))


def _with_objective_scores(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    baseline_metrics: Mapping[str, float],
) -> QwenMultiObjectiveTrialResult:
    raw_quality = float(result.benchmark_score)
    raw_latency = float(result.latency_p95_seconds)
    quality_score = raw_quality
    latency_score = raw_latency
    retention = _objective_quality_retention(result, raw_quality, baseline_metrics)
    saturated = False

    if config.objective_priority_mode == OBJECTIVE_PRIORITY_MODE_QUALITY_SATURATED_LATENCY:
        target_retention = config.objective_quality_target_retention
        baseline_score = _baseline_objective_quality_score_for_result(result, baseline_metrics)
        if target_retention is not None and baseline_score is not None:
            quality_ceiling = baseline_score * float(target_retention)
            saturated = raw_quality >= quality_ceiling
            quality_score = min(raw_quality, quality_ceiling)
        quality_score *= float(config.objective_quality_weight)
        latency_score *= float(config.objective_latency_weight)

    metrics = dict(result.metrics)
    metrics.update(
        {
            "objective.raw_benchmark_score": raw_quality,
            "objective.raw_latency_p95_seconds": raw_latency,
            "objective.quality_score": float(quality_score),
            "objective.latency_score": float(latency_score),
            "objective.quality_weight": float(config.objective_quality_weight),
            "objective.latency_weight": float(config.objective_latency_weight),
            "objective.quality_saturated": 1.0 if saturated else 0.0,
        }
    )
    if retention is not None:
        metrics["objective.quality_retention"] = float(retention)
    if config.objective_quality_target_retention is not None:
        metrics["objective.quality_target_retention"] = float(config.objective_quality_target_retention)

    return replace(
        result,
        objective_quality_score=float(quality_score),
        objective_latency_score=float(latency_score),
        objective_quality_retention=retention,
        objective_quality_saturated=saturated,
        objective_priority_mode=config.objective_priority_mode,
        metrics=metrics,
    )


def _with_objective_scores_and_tracking(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    baseline_metrics: Mapping[str, float],
) -> QwenMultiObjectiveTrialResult:
    scored = _with_objective_scores(config, result, baseline_metrics)
    _log_objective_scores_to_mlflow(config, scored)
    return scored


def _objective_quality_retention(
    result: QwenMultiObjectiveTrialResult,
    raw_quality: float,
    baseline_metrics: Mapping[str, float],
) -> float | None:
    baseline_score = _baseline_objective_quality_score_for_result(result, baseline_metrics)
    if baseline_score is None:
        return None
    return float(raw_quality) / baseline_score


def _baseline_objective_quality_score_for_result(
    result: QwenMultiObjectiveTrialResult,
    baseline_metrics: Mapping[str, float],
) -> float | None:
    metrics = dict(result.metrics)
    if result.materialization_policy == MATERIALIZATION_POLICY_LEAN:
        tinybench_skipped = _optional_float(metrics.get("tinybenchmarks.skipped")) == 1.0
        has_materialized_quality = _positive_float(metrics.get("tinybenchmarks.composite_score")) is not None
        if tinybench_skipped or not has_materialized_quality:
            return 1.0
    if result.materialization_policy == MATERIALIZATION_POLICY_PER_TRIAL:
        tinybench_skipped = _optional_float(metrics.get("tinybenchmarks.skipped")) == 1.0
        quality_source_proxy = _optional_float(metrics.get("objective.quality_source.search_proxy")) == 1.0
        quality_source_materialized = _optional_float(metrics.get("objective.quality_source.materialized_heldout")) == 1.0
        if tinybench_skipped and (quality_source_proxy or quality_source_materialized):
            return 1.0
    return _baseline_objective_quality_score(baseline_metrics)


def _baseline_objective_quality_score(baseline_metrics: Mapping[str, float]) -> float | None:
    for key in ("baseline.tinybenchmarks.composite_score", "baseline.objective.benchmark_score"):
        score = _positive_float(baseline_metrics.get(key))
        if score is not None:
            return score
    return None


def _with_width_pruning_group_preflight(config: QwenMultiObjectiveConfig) -> QwenMultiObjectiveConfig:
    if not config.width_group_discovery_enabled:
        return config
    if config.width_pruning_group_map_path:
        group_map = load_qwen_width_group_map(config.width_pruning_group_map_path)
        return _with_structured_width_group_choices(
            config,
            group_map,
            width_group_discovery_metadata={
                "source": "explicit_map",
                "cache_status": "",
                "cache_path": "",
                "scoring_device": str(group_map.config.get("scoring_device", "")),
                "duration_seconds": 0.0,
            },
        )
    if not _width_pruning_requested(config.search_space):
        return config

    torch, _, model_cls = _require_hf_runtime()
    dtype = torch.float32
    model = model_cls.from_pretrained(
        config.model_id,
        local_files_only=config.local_files_only,
        trust_remote_code=True,
        dtype=dtype,
    )
    discovery = discover_qwen_width_pruning_groups_with_cache(
        model,
        model_id=config.model_id,
        width_targets=config.search_space.width_targets,
        max_workers=config.width_group_discovery_max_workers,
        include_weight_magnitude=_width_group_requires_weight_magnitude(config),
        cache_mode=config.width_group_discovery_cache_mode,
        discovery_order=config.width_group_discovery_order,
        cache_dir=config.width_group_discovery_cache_dir,
    )
    group_map = discovery.group_map
    path = config.output_dir / "qwen-width-pruning-group-map.json"
    path.write_text(qwen_width_group_map_to_json(group_map), encoding="utf-8")
    return _with_structured_width_group_choices(
        config,
        group_map,
        width_pruning_group_map_path=str(path),
        width_group_discovery_metadata=discovery.metadata(),
    )


def _with_structured_width_group_choices(
    config: QwenMultiObjectiveConfig,
    group_map: QwenWidthPruningGroupMap,
    *,
    width_pruning_group_map_path: str | None = None,
    width_group_discovery_metadata: Mapping[str, object] | None = None,
) -> QwenMultiObjectiveConfig:
    choices, filter_summary = _materialization_filtered_width_group_choices(config, group_map)
    updated_space = replace(
        config.search_space,
        width_group_ids=tuple(choice.group_id for choice in choices),
        width_group_choices=choices,
    )
    if updated_space.width_group_search_mode == WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES:
        updated_space = replace(
            updated_space,
            width_recipe_bundles=_categorical_width_recipe_bundle_catalog(updated_space),
        )
    return replace(
        config,
        search_space=updated_space,
        width_materialization_filter_summary=filter_summary,
        width_pruning_group_map_path=width_pruning_group_map_path or config.width_pruning_group_map_path,
        width_pruning_group_map_hash=group_map.artifact_hash,
        width_group_discovery_metadata=(
            dict(width_group_discovery_metadata)
            if width_group_discovery_metadata is not None
            else dict(config.width_group_discovery_metadata)
        ),
    )


def _width_group_requires_weight_magnitude(config: QwenMultiObjectiveConfig) -> bool:
    return config.width_group_include_weight_magnitude or config.width_group_score_strategy == "weight_magnitude"


def _structured_width_group_choices_from_map(
    config: QwenMultiObjectiveConfig,
    group_map: QwenWidthPruningGroupMap,
) -> tuple[QwenStructuredWidthGroupChoice, ...]:
    raw_choices = tuple(
        QwenStructuredWidthGroupChoice(
            group_id=group.group_id,
            layer_index=group.layer_index,
            target=group.target,
            ordinal=index,
            affected_channel_count=max(1, len(group.channel_indices)),
            score=group.score,
        )
        for index, group in enumerate(group_map.groups)
    )
    if config.width_group_score_strategy == "none":
        return raw_choices
    if config.width_group_score_strategy != "weight_magnitude":
        raise ValueError(f"unsupported width_group_score_strategy: {config.width_group_score_strategy}")
    missing_scores = tuple(choice.group_id for choice in raw_choices if choice.score is None)
    if missing_scores:
        raise ValueError(
            "width_group_score_strategy=weight_magnitude requires scored width groups; "
            "regenerate the width-pruning group map with weight magnitudes or disable scoring/top-k. "
            f"Missing scores for: {', '.join(missing_scores[:10])}"
        )
    return _rank_and_filter_width_group_choices(
        raw_choices,
        top_k_per_bucket=config.width_group_score_top_k_per_bucket,
    )


def _materialization_filtered_width_group_choices(
    config: QwenMultiObjectiveConfig,
    group_map: QwenWidthPruningGroupMap,
) -> tuple[tuple[QwenStructuredWidthGroupChoice, ...], dict[str, object]]:
    raw_choices = _structured_width_group_choices_from_map(config, group_map)
    raw_by_id = {choice.group_id: choice for choice in raw_choices}
    raw_counts = _width_group_choice_counts(raw_choices)
    summary: dict[str, object] = {
        "policy": config.width_materialization_policy,
        "raw_choice_count": len(raw_choices),
        "raw_counts_by_target": raw_counts,
        "filtered_choice_count": len(raw_choices),
        "filtered_counts_by_target": raw_counts,
        "excluded_choice_count": 0,
        "excluded_counts_by_target": {},
        "excluded_reasons": {},
    }
    if config.width_materialization_policy == WIDTH_MATERIALIZATION_POLICY_SEARCH_SAFE:
        return raw_choices, summary

    materializable_group_ids, excluded = _hf_structural_materializable_group_ids(group_map)
    uniform_attention_choices, uniform_summary = _uniform_attention_width_group_choices(config, group_map, len(raw_choices))
    global_mlp_choices, global_mlp_summary = _global_mlp_width_group_choices(
        config,
        raw_choices,
        group_map,
        len(raw_choices) + len(uniform_attention_choices),
    )
    layer_local_attention_choices, layer_local_summary = _layer_local_attention_width_group_choices(
        config,
        group_map,
        len(raw_choices) + len(uniform_attention_choices) + len(global_mlp_choices),
    )
    filtered = (
        tuple(choice for choice in raw_choices if choice.group_id in materializable_group_ids)
        + uniform_attention_choices
        + global_mlp_choices
        + layer_local_attention_choices
    )
    filtered_counts = _width_group_choice_counts(filtered)
    excluded_choices = tuple(choice for choice in raw_choices if choice.group_id not in materializable_group_ids)
    excluded_counts = _width_group_choice_counts(excluded_choices)
    summary.update(
        {
            "filtered_choice_count": len(filtered),
            "filtered_counts_by_target": filtered_counts,
            "excluded_choice_count": len(excluded_choices),
            "excluded_counts_by_target": excluded_counts,
            "excluded_reasons": excluded,
            "uniform_attention_enabled": config.uniform_attention_width_pruning_enabled,
            "uniform_attention_generated_choice_count": len(uniform_attention_choices),
            "uniform_attention_summary": uniform_summary,
            "global_mlp_generated_choice_count": len(global_mlp_choices),
            "global_mlp_summary": global_mlp_summary,
            "layer_local_attention_enabled": config.layer_local_attention_width_pruning_enabled,
            "layer_local_attention_generated_choice_count": len(layer_local_attention_choices),
            "layer_local_attention_summary": layer_local_summary,
        }
    )
    if _width_pruning_requested(config.search_space) and raw_choices and not filtered:
        raise ValueError(
            "width_materialization_policy=hf_structural filtered all discovered width groups; "
            "use MLP-compatible width targets, implement uniform attention pruning, or explicitly set "
            "width_materialization_policy=search_safe for exploratory dense-fallback runs"
        )
    # Preserve raw ordering/ranking metadata. Re-rank only after filtering-by-score has already happened.
    return tuple(raw_by_id.get(choice.group_id, choice) for choice in filtered), summary


def _hf_structural_materializable_group_ids(
    group_map: QwenWidthPruningGroupMap,
) -> tuple[set[str], dict[str, int]]:
    allowed: set[str] = set()
    excluded: dict[str, int] = {}
    for group in group_map.groups:
        if group.kind == "mlp_intermediate_channel":
            _increment_count(excluded, "per_layer_mlp_requires_global_uniform_intermediate_size")
        elif group.kind == "attention_head":
            _increment_count(excluded, "sparse_attention_requires_uniform_all_layer_primitive")
        else:
            _increment_count(excluded, f"unsupported_group_kind:{group.kind}")
    return allowed, excluded


def _global_mlp_width_group_choices(
    config: QwenMultiObjectiveConfig,
    raw_choices: Sequence[QwenStructuredWidthGroupChoice],
    group_map: QwenWidthPruningGroupMap,
    ordinal_offset: int,
) -> tuple[tuple[QwenStructuredWidthGroupChoice, ...], dict[str, object]]:
    expected_layers = tuple(int(layer) for layer in group_map.layers)
    summary: dict[str, object] = {
        "enabled": config.width_materialization_policy == WIDTH_MATERIALIZATION_POLICY_HF_STRUCTURAL,
        "generated_choice_count": 0,
        "layer_count": len(expected_layers),
        "rank_count": 0,
        "skipped": {},
    }
    if not expected_layers:
        _increment_count(summary["skipped"], "no_layers")
        return (), summary
    by_layer: dict[int, list[QwenStructuredWidthGroupChoice]] = {layer: [] for layer in expected_layers}
    for choice in raw_choices:
        if choice.target == "mlp" and int(choice.layer_index) in by_layer:
            by_layer[int(choice.layer_index)].append(choice)
    missing_layers = tuple(layer for layer, choices in by_layer.items() if not choices)
    if missing_layers:
        _increment_count(summary["skipped"], "missing_mlp_groups_for_some_layers")
        summary["missing_layers"] = list(missing_layers[:16])
        return (), summary
    ordered_by_layer = {
        layer: tuple(
            sorted(
                choices,
                key=lambda choice: (
                    int(choice.score_rank) if choice.score_rank is not None else 10**9,
                    _width_group_score_sort_value(choice.score),
                    choice.ordinal,
                    choice.group_id,
                ),
            )
        )
        for layer, choices in by_layer.items()
    }
    rank_count = min(len(choices) for choices in ordered_by_layer.values())
    summary["rank_count"] = rank_count
    choices: list[QwenStructuredWidthGroupChoice] = []
    for rank in range(rank_count):
        selected = tuple(ordered_by_layer[layer][rank] for layer in expected_layers)
        per_layer_channel_counts = tuple(_structured_width_choice_channel_count(choice) for choice in selected)
        if len(set(per_layer_channel_counts)) != 1:
            _increment_count(summary["skipped"], f"rank_{rank + 1}_unequal_channel_counts")
            continue
        expanded_group_ids = _expanded_structured_width_group_ids(selected)
        scores = tuple(float(choice.score) for choice in selected if choice.score is not None)
        score_ranks = tuple(int(choice.score_rank) for choice in selected if choice.score_rank is not None)
        channels_per_layer = int(per_layer_channel_counts[0])
        choice_ids_token = _stable_short_token("|".join(choice.group_id for choice in selected))
        choices.append(
            QwenStructuredWidthGroupChoice(
                group_id=f"global-mlp-rank{rank + 1}-channels-per-layer-{channels_per_layer}-{choice_ids_token}",
                layer_index=-1,
                target="mlp",
                ordinal=ordinal_offset + len(choices),
                affected_channel_count=sum(per_layer_channel_counts),
                score=(sum(scores) / len(scores)) if scores else None,
                score_rank=(min(score_ranks) if score_ranks else None),
                expanded_group_ids=expanded_group_ids,
                metadata={
                    "global_mlp": True,
                    "mlp_choice_mode": "global_uniform_intermediate_size",
                    "channels_removed_per_layer": channels_per_layer,
                    "layer_count": len(expected_layers),
                    "selection_rank": rank + 1,
                    "selection_strategy": "weight_magnitude" if scores else "discovery_order",
                },
            )
        )
    summary["generated_choice_count"] = len(choices)
    print(
        json.dumps(
            {
                "event": "qwen_global_mlp_width_generation",
                "generated_choice_count": summary.get("generated_choice_count"),
                "layer_count": summary.get("layer_count"),
                "rank_count": summary.get("rank_count"),
                "skipped": summary.get("skipped"),
            },
            sort_keys=True,
        ),
        file=sys.stderr,
        flush=True,
    )
    return tuple(choices), summary

def _attention_width_unit_context(group_map: QwenWidthPruningGroupMap) -> dict[str, object]:
    attention_groups = tuple(group for group in group_map.groups if group.kind == "attention_head")
    if not attention_groups:
        return {
            "attention_groups": (),
            "expected_layers": (),
            "materializable_units_by_layer": {},
            "attention_width_mode": "unknown",
            "attention_query_heads_per_kv": None,
            "attention_materializable_unit_count": 0,
            "attention_materializable_unit_count_per_layer": {},
        }
    expected_layers = tuple(int(layer) for layer in group_map.layers)
    if not expected_layers:
        expected_layers = tuple(sorted({int(group.layer_index) for group in attention_groups}))
    by_layer: dict[int, list[QwenWidthPruningGroup]] = {int(layer): [] for layer in expected_layers}
    for group in attention_groups:
        if int(group.layer_index) in by_layer:
            by_layer[int(group.layer_index)].append(group)
    materializable_units_by_layer = {
        layer: _attention_materializable_units(groups) for layer, groups in by_layer.items()
    }
    unit_sizes = [
        int(unit["head_count"])
        for units in materializable_units_by_layer.values()
        for unit in units
        if int(unit["head_count"]) > 0
    ]
    attention_mode = _attention_width_mode(materializable_units_by_layer)
    query_heads_per_kv = max(unit_sizes) if attention_mode == "gqa" and unit_sizes else 1 if attention_mode == "mha" else None
    return {
        "attention_groups": attention_groups,
        "expected_layers": expected_layers,
        "materializable_units_by_layer": materializable_units_by_layer,
        "attention_width_mode": attention_mode,
        "attention_query_heads_per_kv": query_heads_per_kv,
        "attention_materializable_unit_count": sum(len(units) for units in materializable_units_by_layer.values()),
        "attention_materializable_unit_count_per_layer": {
            str(layer): len(units) for layer, units in materializable_units_by_layer.items()
        },
    }


def _attention_width_summary_fields(context: Mapping[str, object]) -> dict[str, object]:
    return {
        "attention_width_mode": context.get("attention_width_mode"),
        "attention_query_heads_per_kv": context.get("attention_query_heads_per_kv"),
        "attention_materializable_unit_count": context.get("attention_materializable_unit_count", 0),
        "attention_materializable_unit_count_per_layer": dict(
            context.get("attention_materializable_unit_count_per_layer", {}) or {}
        ),
    }


def _uniform_attention_width_group_choices(
    config: QwenMultiObjectiveConfig,
    group_map: QwenWidthPruningGroupMap,
    ordinal_offset: int,
) -> tuple[tuple[QwenStructuredWidthGroupChoice, ...], dict[str, object]]:
    summary: dict[str, object] = {
        "enabled": config.uniform_attention_width_pruning_enabled,
        "heads_removed_per_layer": list(config.uniform_attention_heads_removed_per_layer),
        "requested_choice_count": len(config.uniform_attention_heads_removed_per_layer),
        "generated_choice_count": 0,
        "filtered_choice_count": 0,
        "availability_status": "disabled",
        "materialization_safe": False,
        "skipped": {},
    }
    if not config.uniform_attention_width_pruning_enabled:
        return (), summary
    summary["availability_status"] = "evaluating"
    context = _attention_width_unit_context(group_map)
    if not context.get("attention_groups"):
        _increment_count(summary["skipped"], "no_attention_head_groups")
        summary["availability_status"] = "unavailable_no_attention_head_groups"
        return (), summary
    materializable_units_by_layer = dict(context["materializable_units_by_layer"])  # type: ignore[arg-type]
    expected_layers = tuple(int(layer) for layer in context["expected_layers"])  # type: ignore[arg-type]
    attention_mode = str(context.get("attention_width_mode") or "unknown")
    query_heads_per_kv = context.get("attention_query_heads_per_kv")
    summary.update(
        _attention_width_summary_fields(context)
    )
    if attention_mode == "mqa_unsupported":
        _increment_count(summary["skipped"], "mqa_attention_width_pruning_unsupported")
        summary["availability_status"] = "unsupported_mqa"
        return (), summary
    choices: list[QwenStructuredWidthGroupChoice] = []
    for raw_count in config.uniform_attention_heads_removed_per_layer:
        count = int(raw_count)
        if count <= 0:
            _increment_count(summary["skipped"], "non_positive_head_count")
            continue
        if any(sum(int(unit["head_count"]) for unit in units) < count for units in materializable_units_by_layer.values()):
            _increment_count(summary["skipped"], f"insufficient_groups_for_{count}_heads_per_layer")
            continue
        selected_units: list[dict[str, object]] = []
        incomplete = False
        for layer in expected_layers:
            layer_units = _rank_attention_materializable_units(materializable_units_by_layer[layer])
            selected_for_layer, exact = _select_attention_units_for_head_count(layer_units, count)
            if not exact:
                incomplete = True
                break
            selected_units.extend(selected_for_layer)
        if incomplete:
            _increment_count(summary["skipped"], f"incomplete_kv_share_group_for_{count}_heads_per_layer")
            continue
        selected = tuple(
            group
            for unit in selected_units
            for group in tuple(unit["groups"])  # type: ignore[arg-type]
            if isinstance(group, QwenWidthPruningGroup)
        )
        if not selected:
            continue
        expanded_group_ids = tuple(str(group.group_id) for group in selected)
        affected_channels = sum(max(1, len(tuple(getattr(group, "channel_indices", ()) or ()))) for group in selected)
        scores = [float(group.score) for group in selected if getattr(group, "score", None) is not None]
        choices.append(
            QwenStructuredWidthGroupChoice(
                group_id=f"uniform-attn-heads-per-layer-{count}",
                layer_index=-1,
                target="self_attn",
                ordinal=ordinal_offset + len(choices),
                affected_channel_count=max(1, affected_channels),
                score=(sum(scores) / len(scores)) if scores else None,
                score_rank=1 if scores else None,
                expanded_group_ids=expanded_group_ids,
                metadata={
                    "uniform_attention": True,
                    "heads_removed_per_layer": count,
                    "layer_count": len(expected_layers),
                    "selection_strategy": "weight_magnitude" if scores else "discovery_order",
                    "kv_handling": "complete_kv_share_groups_only",
                    "attention_width_mode": attention_mode,
                    "attention_query_heads_per_kv": query_heads_per_kv,
                    "materializable_unit_count": len(selected_units),
                },
            )
        )
    summary["generated_choice_count"] = len(choices)
    summary["filtered_choice_count"] = sum(int(count or 0) for count in dict(summary["skipped"]).values())
    summary["materialization_safe"] = bool(choices)
    summary["availability_status"] = "available" if choices else "filtered_no_materializable_uniform_choice"
    print(
        json.dumps(
            {
                "event": "qwen_uniform_attention_width_generation",
                "availability_status": summary.get("availability_status"),
                "attention_width_mode": summary.get("attention_width_mode"),
                "attention_query_heads_per_kv": summary.get("attention_query_heads_per_kv"),
                "filtered_choice_count": summary.get("filtered_choice_count"),
                "generated_choice_count": summary.get("generated_choice_count"),
                "heads_removed_per_layer": summary.get("heads_removed_per_layer"),
                "materialization_safe": summary.get("materialization_safe"),
                "skipped": summary.get("skipped"),
            },
            sort_keys=True,
        ),
        file=sys.stderr,
        flush=True,
    )
    return tuple(choices), summary


def _layer_local_attention_width_group_choices(
    config: QwenMultiObjectiveConfig,
    group_map: QwenWidthPruningGroupMap,
    ordinal_offset: int,
) -> tuple[tuple[QwenStructuredWidthGroupChoice, ...], dict[str, object]]:
    summary: dict[str, object] = {
        "enabled": config.layer_local_attention_width_pruning_enabled,
        "generated_choice_count": 0,
        "filtered_choice_count": 0,
        "availability_status": "disabled",
        "materialization_safe": False,
        "skipped": {},
    }
    if not config.layer_local_attention_width_pruning_enabled:
        return (), summary
    summary["availability_status"] = "evaluating"
    context = _attention_width_unit_context(group_map)
    if not context.get("attention_groups"):
        _increment_count(summary["skipped"], "no_attention_head_groups")
        summary["availability_status"] = "unavailable_no_attention_head_groups"
        return (), summary
    summary.update(_attention_width_summary_fields(context))
    attention_mode = str(context.get("attention_width_mode") or "unknown")
    if attention_mode == "mqa_unsupported":
        _increment_count(summary["skipped"], "mqa_attention_width_pruning_unsupported")
        summary["availability_status"] = "unsupported_mqa"
        return (), summary
    if attention_mode not in {"mha", "gqa"}:
        _increment_count(summary["skipped"], f"unsupported_attention_width_mode:{attention_mode}")
        summary["availability_status"] = f"unsupported_attention_width_mode:{attention_mode}"
        return (), summary

    materializable_units_by_layer = dict(context["materializable_units_by_layer"])  # type: ignore[arg-type]
    query_heads_per_kv = context.get("attention_query_heads_per_kv")
    choices: list[QwenStructuredWidthGroupChoice] = []
    for layer in sorted(int(layer) for layer in materializable_units_by_layer):
        layer_units = _rank_attention_materializable_units(materializable_units_by_layer[layer])
        if not layer_units:
            _increment_count(summary["skipped"], f"no_materializable_units_for_layer_{layer}")
            continue
        for unit_index, unit in enumerate(layer_units):
            selected = tuple(
                group
                for group in tuple(unit["groups"])  # type: ignore[arg-type]
                if isinstance(group, QwenWidthPruningGroup)
            )
            if not selected:
                _increment_count(summary["skipped"], f"empty_materializable_unit_for_layer_{layer}")
                continue
            expanded_group_ids = tuple(str(group.group_id) for group in selected)
            affected_channels = sum(max(1, len(tuple(getattr(group, "channel_indices", ()) or ()))) for group in selected)
            scores = [float(group.score) for group in selected if getattr(group, "score", None) is not None]
            choice_mode = f"{attention_mode}_layer_local_structural_attention"
            choices.append(
                QwenStructuredWidthGroupChoice(
                    group_id=f"layer{layer}.self_attn.{attention_mode}_kv_unit{unit_index}",
                    layer_index=layer,
                    target="self_attn",
                    ordinal=ordinal_offset + len(choices),
                    affected_channel_count=max(1, affected_channels),
                    score=(sum(scores) / len(scores)) if scores else None,
                    score_rank=unit_index + 1 if scores else None,
                    expanded_group_ids=expanded_group_ids,
                    metadata={
                        "layer_local_attention": True,
                        "attention_choice_mode": choice_mode,
                        "heads_removed": int(unit["head_count"]),
                        "layer_index": layer,
                        "selection_strategy": "weight_magnitude" if scores else "discovery_order",
                        "kv_handling": "complete_kv_share_groups_only",
                        "attention_width_mode": attention_mode,
                        "attention_query_heads_per_kv": query_heads_per_kv,
                        "materializable_unit_count": 1,
                    },
                )
            )
    summary["generated_choice_count"] = len(choices)
    summary["filtered_choice_count"] = sum(int(count or 0) for count in dict(summary["skipped"]).values())
    summary["materialization_safe"] = bool(choices)
    summary["availability_status"] = "available" if choices else "filtered_no_materializable_layer_local_choice"
    print(
        json.dumps(
            {
                "event": "qwen_layer_local_attention_width_generation",
                "availability_status": summary.get("availability_status"),
                "attention_width_mode": summary.get("attention_width_mode"),
                "attention_query_heads_per_kv": summary.get("attention_query_heads_per_kv"),
                "filtered_choice_count": summary.get("filtered_choice_count"),
                "generated_choice_count": summary.get("generated_choice_count"),
                "materialization_safe": summary.get("materialization_safe"),
                "skipped": summary.get("skipped"),
            },
            sort_keys=True,
        ),
        file=sys.stderr,
        flush=True,
    )
    return tuple(choices), summary


def _attention_materializable_units(groups: Sequence[QwenWidthPruningGroup]) -> tuple[dict[str, object], ...]:
    keyed: dict[tuple[tuple[str, tuple[int, ...]], ...], list[QwenWidthPruningGroup]] = {}
    unkeyed: list[QwenWidthPruningGroup] = []
    for group in groups:
        kv_key = _attention_kv_share_key(group)
        if kv_key is None:
            unkeyed.append(group)
        else:
            keyed.setdefault(kv_key, []).append(group)
    units: list[dict[str, object]] = [
        _attention_materializable_unit((group,), None) for group in unkeyed
    ]
    units.extend(_attention_materializable_unit(tuple(grouped), kv_key) for kv_key, grouped in keyed.items())
    return tuple(units)


def _attention_materializable_unit(
    groups: Sequence[QwenWidthPruningGroup],
    kv_key: tuple[tuple[str, tuple[int, ...]], ...] | None,
) -> dict[str, object]:
    scores = [float(group.score) for group in groups if group.score is not None]
    return {
        "groups": tuple(groups),
        "head_count": len(groups),
        "kv_key": kv_key,
        "score": (sum(scores) / len(scores)) if scores else None,
        "first_group_id": min((str(group.group_id) for group in groups), default=""),
    }


def _attention_kv_share_key(group: QwenWidthPruningGroup) -> tuple[tuple[str, tuple[int, ...]], ...] | None:
    if group.kind != "attention_head":
        return None
    module_indices = dict(getattr(group, "module_channel_indices", {}) or {})
    if not module_indices:
        module_indices = {str(module_name): tuple(group.channel_indices) for module_name in group.module_names}
    kv_items = tuple(
        sorted(
            (str(module_name), tuple(int(index) for index in indices))
            for module_name, indices in module_indices.items()
            if str(module_name).endswith(("k_proj", "v_proj"))
        )
    )
    return kv_items or None


def _attention_width_mode(units_by_layer: Mapping[int, Sequence[dict[str, object]]]) -> str:
    unit_sizes_by_layer = {
        int(layer): tuple(int(unit["head_count"]) for unit in units)
        for layer, units in units_by_layer.items()
    }
    if not unit_sizes_by_layer or any(not sizes for sizes in unit_sizes_by_layer.values()):
        return "unknown"
    max_unit_size = max(max(sizes) for sizes in unit_sizes_by_layer.values())
    if max_unit_size <= 1:
        return "mha"
    if any(len(sizes) == 1 and sizes[0] > 1 for sizes in unit_sizes_by_layer.values()):
        return "mqa_unsupported"
    return "gqa"


def _rank_attention_materializable_units(units: Sequence[dict[str, object]]) -> tuple[dict[str, object], ...]:
    return tuple(
        sorted(
            units,
            key=lambda unit: (
                -float(unit.get("score", 0.0) if unit.get("score") is not None else 0.0),
                str(unit.get("first_group_id", "")),
            ),
        )
    )


def _select_attention_units_for_head_count(
    units: Sequence[dict[str, object]],
    head_count: int,
) -> tuple[tuple[dict[str, object], ...], bool]:
    selected: list[dict[str, object]] = []
    remaining = int(head_count)
    for unit in units:
        unit_heads = int(unit["head_count"])
        if unit_heads > remaining:
            continue
        selected.append(unit)
        remaining -= unit_heads
        if remaining == 0:
            return tuple(selected), True
    return tuple(selected), False


def _width_group_choice_counts(choices: Sequence[QwenStructuredWidthGroupChoice]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for choice in choices:
        _increment_count(counts, choice.target)
    return counts


def _increment_count(counts: dict[str, int], key: str) -> None:
    counts[str(key)] = int(counts.get(str(key), 0)) + 1


def _rank_and_filter_width_group_choices(
    choices: Sequence[QwenStructuredWidthGroupChoice],
    *,
    top_k_per_bucket: int | None,
) -> tuple[QwenStructuredWidthGroupChoice, ...]:
    ranked: list[QwenStructuredWidthGroupChoice] = []
    buckets: dict[tuple[str, int], list[QwenStructuredWidthGroupChoice]] = {}
    for choice in choices:
        buckets.setdefault((choice.target, choice.layer_index), []).append(choice)
    for bucket in buckets.values():
        ordered = sorted(
            bucket,
            key=lambda choice: (
                _width_group_score_sort_value(choice.score),
                choice.ordinal,
            ),
        )
        if top_k_per_bucket is not None:
            ordered = ordered[:top_k_per_bucket]
        ranked.extend(
            replace(choice, ordinal=rank, score_rank=rank + 1)
            for rank, choice in enumerate(ordered)
        )
    return tuple(ranked)


def _width_group_score_sort_value(score: float | None) -> float:
    if score is None:
        return math.inf
    return -float(score)


def _with_multi_objective_heldout_prompts(config: QwenMultiObjectiveConfig) -> QwenMultiObjectiveConfig:
    resolved = resolve_qwen_prompt_splits(
        QwenPromptSplitConfig(
            prompt_source=config.prompt_source,
            heldout_prompt_file=config.heldout_prompt_file,
            kd_prompt_file=config.kd_prompt_file,
            benchmark_prompt_file=config.benchmark_prompt_file,
            tinybenchmarks_split_datasets=config.tinybenchmarks_split_datasets,
            tinybenchmarks_split_dataset_weights=config.tinybenchmarks_split_dataset_weights,
            tinybenchmarks_split_ratios=config.tinybenchmarks_split_ratios,
            tinybenchmarks_split_seed=config.tinybenchmarks_split_seed,
            tinybenchmarks_split_version=config.tinybenchmarks_split_version,
            tinybenchmarks_split_source_file=config.tinybenchmarks_split_source_file,
        )
    )
    metadata = dict(resolved.metadata)
    _write_prompt_split_manifest(config.output_dir, metadata)
    return replace(
        config,
        heldout_prompts=resolved.quality_proxy_prompts,
        heldout_prompt_file=config.heldout_prompt_file if config.prompt_source == PROMPT_SOURCE_PROMPT_FILE else None,
        kd_prompts=resolved.kd_prompts,
        benchmark_prompts=resolved.benchmark_prompts,
        heldout_prompt_metadata=metadata,
    )


def _write_prompt_split_manifest(output_dir: Path, metadata: Mapping[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qwen-prompt-split-manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "qwen-prompt-split-manifest-v1",
                "metadata": dict(metadata),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _multi_objective_heldout_prompt_metadata(config: QwenMultiObjectiveConfig) -> dict[str, object]:
    metadata = dict(config.heldout_prompt_metadata or {})
    if metadata:
        return metadata
    return {
        "heldout_prompt_source": "config",
        "heldout_prompt_file": "" if config.heldout_prompt_file is None else str(config.heldout_prompt_file),
        "heldout_prompt_count": len(config.heldout_prompts),
        "heldout_prompt_hash": _heldout_prompt_hash(config.heldout_prompts),
        "heldout_prompt_duplicate_count": 0,
    }


def _resident_quality_evaluator_for_lean(config: QwenMultiObjectiveConfig) -> QwenResidentQualityEvaluator:
    discovery_ratio = min(_all_width_keep_ratios(config.search_space))
    evaluator_config = QwenQualitySearchConfig(
        run_id=f"{config.run_id}-resident-quality-runtime",
        output_dir=config.output_dir,
        model_id=config.model_id,
        local_files_only=config.local_files_only,
        device=config.device,
        max_loss_regression=config.max_loss_regression,
        heldout_prompts=config.heldout_prompts,
        heldout_prompt_file=config.heldout_prompt_file,
        heldout_prompt_metadata=config.heldout_prompt_metadata,
        benchmark_iterations=_effective_search_benchmark_iterations(config),
        benchmark_warmup_iterations=_effective_search_benchmark_warmup_iterations(config),
        benchmark_max_new_tokens=_effective_search_benchmark_max_new_tokens(config),
        benchmark_prompts=config.benchmark_prompts,
        benchmark_prompt_batch_size=config.benchmark_prompt_batch_size,
        quality_proxy_batch_size=config.quality_proxy_batch_size,
        candidates=(
            QwenPruningMaskSpec(
                candidate_id="resident-width-discovery",
                width_keep_ratio=discovery_ratio,
                width_targets=config.search_space.width_targets,
            ),
        ),
        mlflow_tracking_uri=config.mlflow_tracking_uri,
        mlflow_experiment_name=config.mlflow_experiment_name,
        mlflow_logging_mode=MLFLOW_LOGGING_CALLER_OWNED,
        artifact_root=config.artifact_root,
        width_group_discovery_enabled=config.width_group_discovery_enabled,
        width_group_discovery_max_workers=config.width_group_discovery_max_workers,
        width_group_include_weight_magnitude=_width_group_requires_weight_magnitude(config),
        width_group_discovery_cache_mode=config.width_group_discovery_cache_mode,
        width_group_discovery_order=config.width_group_discovery_order,
        width_group_discovery_cache_dir=config.width_group_discovery_cache_dir,
        width_pruning_group_map_path=config.width_pruning_group_map_path,
    )
    return QwenResidentQualityEvaluator.from_config(evaluator_config)


def _all_width_keep_ratios(search_space: QwenMultiObjectiveSearchSpace) -> tuple[float, ...]:
    ratios = [float(ratio) for ratio in search_space.width_keep_ratios]
    for target_ratios in search_space.width_keep_ratios_by_target.values():
        ratios.extend(float(ratio) for ratio in target_ratios)
    return tuple(ratios or [1.0])


def _width_pruning_requested(search_space: QwenMultiObjectiveSearchSpace) -> bool:
    return any(float(ratio) < 1.0 for ratio in _all_width_keep_ratios(search_space))


def _effective_search_benchmark_iterations(config: QwenMultiObjectiveConfig) -> int:
    return int(config.search_benchmark_iterations or config.benchmark_iterations)


def _effective_search_benchmark_warmup_iterations(config: QwenMultiObjectiveConfig) -> int:
    if config.search_benchmark_warmup_iterations is not None:
        return int(config.search_benchmark_warmup_iterations)
    return QwenQualitySearchConfig().benchmark_warmup_iterations


def _effective_search_benchmark_max_new_tokens(config: QwenMultiObjectiveConfig) -> int:
    return int(config.search_benchmark_max_new_tokens or config.benchmark_max_new_tokens)


def _effective_materialized_probe_benchmark_iterations(config: QwenMultiObjectiveConfig) -> int:
    return int(config.materialized_probe_benchmark_iterations or _effective_search_benchmark_iterations(config))


def _effective_materialized_probe_benchmark_warmup_iterations(config: QwenMultiObjectiveConfig) -> int:
    if config.materialized_probe_benchmark_warmup_iterations is not None:
        return int(config.materialized_probe_benchmark_warmup_iterations)
    return _effective_search_benchmark_warmup_iterations(config)


def _effective_materialized_probe_max_new_tokens(config: QwenMultiObjectiveConfig) -> int:
    return int(config.materialized_probe_max_new_tokens or _effective_search_benchmark_max_new_tokens(config))


def _materialized_probe_config(config: QwenMultiObjectiveConfig) -> QwenMultiObjectiveConfig:
    return replace(
        config,
        benchmark_iterations=_effective_materialized_probe_benchmark_iterations(config),
        benchmark_max_new_tokens=_effective_materialized_probe_max_new_tokens(config),
        benchmark_data_sharding_mode=BENCHMARK_DATA_SHARDING_REPLICATE,
        benchmark_max_parallelism=1,
    )


def _with_resident_width_pruning_group_map(
    config: QwenMultiObjectiveConfig,
    evaluator: QwenResidentQualityEvaluator,
) -> QwenMultiObjectiveConfig:
    if evaluator.width_group_map is None:
        return config
    group_map_path = config.width_pruning_group_map_path or str(config.output_dir / "qwen-width-pruning-group-map.json")
    path = Path(group_map_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(qwen_width_group_map_to_json(evaluator.width_group_map), encoding="utf-8")
    return _with_structured_width_group_choices(
        config,
        evaluator.width_group_map,
        width_pruning_group_map_path=group_map_path,
        width_group_discovery_metadata=_discovery_metadata_from_group_map(evaluator.width_group_map),
    )


def _discovery_metadata_from_group_map(group_map: QwenWidthPruningGroupMap) -> dict[str, object]:
    return {
        "source": str(group_map.config.get("discovery_source", "")),
        "cache_status": "",
        "cache_path": "",
        "scoring_device": str(group_map.config.get("scoring_device", "")),
        "duration_seconds": 0.0,
    }


def _ensure_quality_report_width_group_map(config: QwenMultiObjectiveConfig, quality_dir: Path) -> None:
    if not config.width_pruning_group_map_path:
        return
    source = Path(config.width_pruning_group_map_path)
    target = quality_dir / "qwen-width-pruning-group-map.json"
    if not source.exists():
        return
    try:
        if source.resolve() == target.resolve():
            return
    except FileNotFoundError:
        return
    if target.exists() and source.read_bytes() == target.read_bytes():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _prepare_replay_quality_dir(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    source_output_dir: Path,
) -> Path:
    source_quality_dir = source_output_dir / f"trial-{result.trial_number:04d}" / "quality"
    target_quality_dir = config.output_dir / f"trial-{result.trial_number:04d}" / "quality"
    for name in ("qwen-quality-search-report.json", "qwen-width-pruning-group-map.json"):
        source = source_quality_dir / name
        if not source.exists():
            continue
        target = target_quality_dir / name
        if target.exists() and source.read_bytes() == target.read_bytes():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return target_quality_dir


def _rank_trials(
    trial_results: Sequence[QwenMultiObjectiveTrialResult],
    pareto_numbers: set[int],
    finalist_numbers: set[int],
    retained_pareto_numbers: set[int] | None = None,
    finalist_selection_mode: str = FINALIST_SELECTION_QUALITY_FIRST,
) -> tuple[QwenMultiObjectiveTrialResult, ...]:
    retained_pareto_numbers = set(pareto_numbers if retained_pareto_numbers is None else retained_pareto_numbers)
    return tuple(
        QwenMultiObjectiveTrialResult(
            trial_number=result.trial_number,
            candidate_id=result.candidate_id,
            params=result.params,
            benchmark_score=result.benchmark_score,
            latency_p95_seconds=result.latency_p95_seconds,
            objective_quality_score=result.objective_quality_score,
            objective_latency_score=result.objective_latency_score,
            objective_quality_retention=result.objective_quality_retention,
            objective_quality_saturated=result.objective_quality_saturated,
            objective_priority_mode=result.objective_priority_mode,
            state=result.state,
            pareto_candidate=result.trial_number in pareto_numbers,
            materialization_policy=result.materialization_policy,
            finalist_candidate=result.trial_number in finalist_numbers,
            search_gpu_device=result.search_gpu_device,
            search_worker_index=result.search_worker_index,
            search_started_at=result.search_started_at,
            search_finished_at=result.search_finished_at,
            search_latency_semantics=result.search_latency_semantics,
            benchmark_gpu_device=result.benchmark_gpu_device,
            benchmark_started_at=result.benchmark_started_at,
            benchmark_finished_at=result.benchmark_finished_at,
            benchmark_isolation_mode=result.benchmark_isolation_mode,
            benchmark_isolation_applied=result.benchmark_isolation_applied,
            pareto_finalist_retained=result.trial_number in retained_pareto_numbers,
            pareto_finalist_skipped=result.trial_number in pareto_numbers and result.trial_number not in retained_pareto_numbers,
            extra_quality_finalist=result.trial_number in finalist_numbers and result.trial_number not in pareto_numbers,
            finalist_selection_mode=finalist_selection_mode if result.trial_number in finalist_numbers else "",
            finalist_selection_reason=_finalist_selection_reason(
                result.trial_number,
                pareto_numbers,
                retained_pareto_numbers,
                finalist_numbers,
                finalist_selection_mode,
            ),
            materialized=result.materialized,
            artifact_uri=result.artifact_uri,
            mlflow_run_id=getattr(result, "mlflow_run_id", None),
            recipe=result.recipe,
            metrics=result.metrics,
            benchmark_contract=result.benchmark_contract,
            failure_modes=result.failure_modes,
            failure_details=result.failure_details,
            architecture_hash=result.architecture_hash,
            architecture_hash_suffix=result.architecture_hash_suffix,
            architecture_descriptor=result.architecture_descriptor,
        )
        for result in sorted(
            trial_results,
            key=lambda item: (
                item.trial_number not in pareto_numbers,
                -item.benchmark_score,
                item.latency_p95_seconds,
            ),
        )
    )


def _finalist_selection_reason(
    trial_number: int,
    pareto_numbers: set[int],
    retained_pareto_numbers: set[int],
    finalist_numbers: set[int],
    finalist_selection_mode: str,
) -> str:
    if trial_number in retained_pareto_numbers:
        return "pareto"
    if trial_number in pareto_numbers:
        return "pareto_skipped"
    if trial_number in finalist_numbers:
        return f"top_k_{finalist_selection_mode}"
    return ""


def _effective_per_trial_quality_gate_stage(config: QwenMultiObjectiveConfig) -> str:
    configured = str(config.per_trial_quality_gate_stage or "").strip()
    if configured:
        return configured
    if config.materialization_policy == MATERIALIZATION_POLICY_PER_TRIAL:
        return PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED
    return PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY


def _per_trial_quality_gate_stage_metrics(stage: str) -> dict[str, float]:
    return {
        f"per_trial.quality_gate.stage.{candidate_stage}": 1.0 if stage == candidate_stage else 0.0
        for candidate_stage in PER_TRIAL_QUALITY_GATE_STAGES
    }


def _quality_candidate_metrics(candidate: object, *, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}.loss_regression": float(getattr(candidate, "loss_regression")),
        f"{prefix}.heldout_loss": float(getattr(candidate, "heldout_loss")),
        f"{prefix}.perplexity": float(getattr(candidate, "perplexity")),
        f"{prefix}.accepted": 1.0 if bool(getattr(candidate, "accepted", False)) else 0.0,
        f"{prefix}.score": max(0.0, 1.0 - float(getattr(candidate, "loss_regression"))),
        f"{prefix}.microbatch_count": float(getattr(candidate, "quality_proxy_microbatch_count", 0.0)),
        f"{prefix}.skipped_zero_token_microbatch_count": float(
            getattr(candidate, "quality_proxy_skipped_zero_token_microbatch_count", 0.0)
        ),
    }


def _select_proxy_quality_candidate(quality_report: object) -> object:
    accepted = next((candidate for candidate in quality_report.candidates if candidate.accepted), None)
    if accepted is not None:
        return accepted
    rejected = next((candidate for candidate in quality_report.candidates if not candidate.accepted), None)
    if rejected is not None:
        return rejected
    raise RuntimeError("quality_candidate_missing")


def _prepare_quality_report_for_materialization(
    quality_dir: Path,
    *,
    candidate_id: str,
    quality_gate_stage: str,
) -> None:
    report_path = quality_dir / "qwen-quality-search-report.json"
    if not report_path.exists():
        return
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    updated = False
    for candidate in payload.get("candidates", []):
        if str(candidate.get("candidate_id", "")) != candidate_id:
            continue
        original_accepted = bool(candidate.get("accepted", False))
        candidate["accepted_by_masked_proxy"] = original_accepted
        candidate["accepted_for_materialization"] = True
        candidate["quality_gate_stage"] = quality_gate_stage
        candidate["accepted"] = True
        updated = True
        break
    if updated:
        payload["per_trial_quality_gate_stage"] = quality_gate_stage
        payload["accepted_for_materialization_count"] = sum(
            1 for candidate in payload.get("candidates", []) if bool(candidate.get("accepted_for_materialization", False))
        )
        report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _materialized_heldout_quality_metrics(
    config: QwenMultiObjectiveConfig,
    candidate_dir: Path,
    baseline_metrics: Mapping[str, float] | None,
) -> dict[str, float]:
    baseline_loss = None if baseline_metrics is None else baseline_metrics.get("baseline.heldout_loss")
    if baseline_loss is None or float(baseline_loss) <= 0.0:
        return {"quality.materialized.skipped_missing_baseline": 1.0}
    if not candidate_dir.exists():
        return {"quality.materialized.skipped_missing_candidate_dir": 1.0}
    torch, tokenizer_cls, model_cls = _require_hf_runtime()
    device = _resolve_quality_device(torch, config.device)
    model_kwargs: dict[str, object] = {}
    if device.startswith("cuda"):
        dtype = _benchmark_torch_dtype(torch, config.benchmark_torch_dtype, device)
        if dtype is not None:
            model_kwargs["torch_dtype"] = dtype
    tokenizer = tokenizer_cls.from_pretrained(candidate_dir, local_files_only=config.local_files_only, trust_remote_code=True)
    model = load_materialized_qwen_candidate_model(
        candidate_dir,
        model_cls=model_cls,
        local_files_only=config.local_files_only,
        model_kwargs=model_kwargs,
    )
    try:
        model.to(device)
        model.eval()
        heldout_batch = _prepare_prompt_batch(
            torch,
            tokenizer,
            config.heldout_prompts,
            device,
            batch_size=max(1, int(config.quality_proxy_batch_size)),
            include_labels=True,
        )
        heldout_loss = float(
            _heldout_next_token_loss(
                torch,
                model,
                tokenizer,
                config.heldout_prompts,
                device,
                prompt_batch=heldout_batch,
            )
        )
    finally:
        del model
        gc.collect()
        if device.startswith("cuda") and getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    loss_regression = (heldout_loss - float(baseline_loss)) / float(baseline_loss)
    score = max(0.0, 1.0 - loss_regression)
    return {
        "quality.materialized.skipped_missing_baseline": 0.0,
        "quality.materialized.heldout_loss": heldout_loss,
        "quality.materialized.loss_regression": loss_regression,
        "quality.materialized.perplexity": math.exp(heldout_loss) if heldout_loss < 700 else float("inf"),
        "quality.materialized.score": score,
        "quality.materialized.accepted": 1.0 if loss_regression <= config.max_loss_regression else 0.0,
    }


def _benchmark_torch_dtype(torch: object, dtype_name: str, device: str) -> object | None:
    normalized = str(dtype_name or "auto").strip().lower()
    if normalized in {"", "auto"}:
        return getattr(torch, "float16", None) if device.startswith("cuda") else None
    if normalized in {"default", "none"}:
        return None
    if normalized == "float16":
        return getattr(torch, "float16")
    if normalized == "bfloat16":
        return getattr(torch, "bfloat16")
    if normalized == "float32":
        return getattr(torch, "float32")
    return None


def _apply_materialized_quality_gate(
    config: QwenMultiObjectiveConfig,
    metrics: dict[str, float],
    candidate_dir: Path,
    baseline_metrics: Mapping[str, float] | None,
    *,
    stage: str,
) -> tuple[float | None, dict[str, float]]:
    if stage == PER_TRIAL_QUALITY_GATE_STAGE_DISABLED:
        metrics.update(
            {
                "per_trial.quality_gate.disabled": 1.0,
                "quality.materialized.gate_applied": 0.0,
            }
        )
        return None, metrics
    metrics["quality.materialized.gate_applied"] = 1.0
    materialized_metrics = _materialized_heldout_quality_metrics(config, candidate_dir, baseline_metrics)
    metrics.update(materialized_metrics)
    if metrics.get("quality.materialized.skipped_missing_baseline") == 1.0:
        metrics["quality.materialized.gate_skipped_missing_baseline"] = 1.0
        return None, metrics
    if metrics.get("quality.materialized.skipped_missing_candidate_dir") == 1.0:
        metrics["quality.materialized.gate_skipped_missing_candidate_dir"] = 1.0
        return None, metrics
    metrics.update(
        {
            "quality.loss_regression": float(materialized_metrics["quality.materialized.loss_regression"]),
            "quality.heldout_loss": float(materialized_metrics["quality.materialized.heldout_loss"]),
            "quality.perplexity": float(materialized_metrics["quality.materialized.perplexity"]),
            "objective.quality_source.materialized_heldout": 1.0,
            "objective.quality_source.search_proxy": 0.0,
        }
    )
    materialized_score = float(materialized_metrics["quality.materialized.score"])
    if materialized_metrics["quality.materialized.accepted"] != 1.0:
        raise RuntimeError(f"quality_gate_rejected:{stage}")
    return materialized_score, metrics


def _delete_per_trial_materialization_dir(
    config: QwenMultiObjectiveConfig,
    trial_number: int,
    metrics: dict[str, float],
) -> dict[str, float]:
    materialization_dir = config.output_dir / f"trial-{trial_number:04d}" / "materialization"
    previously_deleted = float(metrics.get("materialization.retention.deleted", 0.0) or 0.0)
    metrics["materialization.retention.deleted"] = previously_deleted
    if materialization_dir.exists():
        shutil.rmtree(materialization_dir)
        metrics["materialization.retention.deleted"] = 1.0
    return metrics


def _apply_per_trial_artifact_retention(
    config: QwenMultiObjectiveConfig,
    ranked: Sequence[QwenMultiObjectiveTrialResult],
) -> tuple[QwenMultiObjectiveTrialResult, ...]:
    if config.materialization_policy != MATERIALIZATION_POLICY_PER_TRIAL:
        return tuple(ranked)
    retained: list[QwenMultiObjectiveTrialResult] = []
    for trial in ranked:
        metrics = dict(trial.metrics)
        if not trial.materialized:
            retained.append(trial)
            continue
        if trial.state != "COMPLETE":
            metrics = _delete_per_trial_materialization_dir(config, trial.trial_number, metrics)
            metrics["materialization.retained_artifact"] = 0.0
            metrics["materialization.retention.non_complete"] = 1.0
            updated = replace(trial, metrics=metrics)
            _log_per_trial_retention_to_mlflow(config, updated)
            retained.append(updated)
            continue
        should_retain = bool(trial.finalist_candidate or trial.pareto_finalist_retained)
        metrics.update(
            {
                "materialization.retained_artifact": 1.0 if should_retain else 0.0,
                "materialization.retention.finalist": 1.0 if trial.finalist_candidate else 0.0,
                "materialization.retention.pareto": 1.0 if trial.pareto_finalist_retained else 0.0,
                "materialization.retention.deleted": 0.0,
                "materialization.retention.non_retained": 0.0 if should_retain else 1.0,
            }
        )
        if not should_retain:
            metrics = _delete_per_trial_materialization_dir(config, trial.trial_number, metrics)
        updated = replace(trial, metrics=metrics)
        _log_per_trial_retention_to_mlflow(config, updated)
        retained.append(updated)
    return tuple(retained)


def run_qwen_multi_objective_trial(
    trial_number: int,
    params: Mapping[str, object],
    config: QwenMultiObjectiveConfig,
    *,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport] = run_tinybenchmarks,
    resident_quality_evaluator: QwenResidentQualityEvaluator | _ResidentQualityEvaluatorInitFailure | None = None,
    baseline_metrics: Mapping[str, float] | None = None,
    adaptive_reject_decision: _AdaptiveRejectDecision | None = None,
) -> QwenMultiObjectiveTrialResult:
    """Run one Qwen candidate according to the configured materialization policy."""

    config = _config_with_normalized_benchmark_isolation_mode(config)
    depth_layers = _depth_layers_from_params(params)
    architecture = _trial_architecture_identity(params, config)
    candidate_id = f"trial-{trial_number:04d}-{architecture['hash_suffix']}"
    trial_root = config.output_dir / f"trial-{trial_number:04d}"
    quality_dir = trial_root / "quality"
    materialization_dir = trial_root / "materialization"
    tinybench_dir = trial_root / "tinybenchmarks"
    materialized_probe_dir = trial_root / "materialized-probe"
    benchmark_dir = trial_root / "benchmark"
    failure_modes: list[str] = []
    artifact_uri: str | None = None
    metrics: dict[str, float] = {}
    recipe = _candidate_recipe(candidate_id, params, config, architecture=architecture)
    prompt_metadata = _multi_objective_heldout_prompt_metadata(config)
    quality_gate_stage = _effective_per_trial_quality_gate_stage(config)
    failure_stage = "quality_search"

    try:
        metrics.update(_per_trial_quality_gate_stage_metrics(quality_gate_stage))
        quality_config = QwenQualitySearchConfig(
            run_id=f"{config.run_id}-{candidate_id}",
            output_dir=quality_dir,
            model_id=config.model_id,
            local_files_only=config.local_files_only,
            device=config.device,
            max_loss_regression=config.max_loss_regression,
            heldout_prompts=config.heldout_prompts,
            heldout_prompt_file=config.heldout_prompt_file,
            heldout_prompt_metadata=config.heldout_prompt_metadata,
            benchmark_iterations=_effective_search_benchmark_iterations(config),
            benchmark_warmup_iterations=_effective_search_benchmark_warmup_iterations(config),
            benchmark_max_new_tokens=_effective_search_benchmark_max_new_tokens(config),
            benchmark_prompts=config.benchmark_prompts,
            benchmark_prompt_batch_size=config.benchmark_prompt_batch_size,
            quality_proxy_batch_size=config.quality_proxy_batch_size,
            candidates=(
                QwenPruningMaskSpec(
                    candidate_id=candidate_id,
                    depth_layers=depth_layers,
                    width_keep_ratio=float(params["width_keep_ratio"]),
                    width_targets=tuple(str(target) for target in params["width_targets"]),
                    width_group_ids=tuple(str(group_id) for group_id in params.get("width_group_ids", ())),
                    width_mask_seed=int(architecture["width_mask_seed"]),
                ),
            ),
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_logging_mode=MLFLOW_LOGGING_CALLER_OWNED,
            artifact_root=config.artifact_root,
            width_group_discovery_enabled=False,
            width_pruning_group_map_path=config.width_pruning_group_map_path,
        )
        if resident_quality_evaluator is not None and config.materialization_policy == MATERIALIZATION_POLICY_LEAN:
            quality_report = resident_quality_evaluator.evaluate(quality_config)
        else:
            quality_report = run_qwen_quality_search(quality_config)
        if quality_report.failure_modes:
            raise RuntimeError(";".join(quality_report.failure_modes))
        proxy_candidate = _select_proxy_quality_candidate(quality_report)
        proxy_accepted = bool(getattr(proxy_candidate, "accepted", False))
        quality_proxy_score = max(0.0, 1.0 - float(proxy_candidate.loss_regression))
        search_latency_semantics = str(
            getattr(proxy_candidate, "search_latency_semantics", "")
            or _latency_semantics_for_prompt_batch_size(config.benchmark_prompt_batch_size)
        )
        search_latency_skipped = bool(getattr(proxy_candidate, "search_latency_skipped", False))
        search_latency_skip_reason = str(getattr(proxy_candidate, "search_latency_skip_reason", ""))
        search_latency = (
            FAILED_TRIAL_LATENCY_P95_SECONDS
            if search_latency_skipped
            else float(proxy_candidate.search_latency_p95_seconds)
        )
        metrics.update(
            {
                "materialization.policy.lean": 1.0
                if config.materialization_policy == MATERIALIZATION_POLICY_LEAN
                else 0.0,
                "materialization.policy.per_trial": 1.0
                if config.materialization_policy == MATERIALIZATION_POLICY_PER_TRIAL
                else 0.0,
                "quality.loss_regression": float(proxy_candidate.loss_regression),
                "quality.max_loss_regression": float(config.max_loss_regression),
                "quality.heldout_loss": float(proxy_candidate.heldout_loss),
                "quality.perplexity": float(proxy_candidate.perplexity),
                "quality.proxy_score": quality_proxy_score,
                "quality.proxy.accepted": 1.0 if proxy_accepted else 0.0,
                "quality.proxy.rejected": 0.0 if proxy_accepted else 1.0,
                "quality.heldout_prompt_count": float(prompt_metadata.get("heldout_prompt_count", 0)),
                "quality.proxy_microbatch_count": float(
                    getattr(proxy_candidate, "quality_proxy_microbatch_count", 0.0)
                ),
                "quality.proxy_skipped_zero_token_microbatch_count": float(
                    getattr(proxy_candidate, "quality_proxy_skipped_zero_token_microbatch_count", 0.0)
                ),
                **_quality_candidate_metrics(proxy_candidate, prefix="quality.proxy"),
                "search.wall_clock_seconds": float(getattr(quality_report, "wall_clock_seconds", 0.0)),
                "search.latency_p50_seconds": float(proxy_candidate.search_latency_p50_seconds),
                "search.latency_p95_seconds": float(proxy_candidate.search_latency_p95_seconds),
                "search.tokens_per_second": float(proxy_candidate.search_tokens_per_second),
                "search.benchmark_iterations": float(proxy_candidate.search_benchmark_iterations),
                "search.benchmark_warmup_iterations": float(proxy_candidate.search_benchmark_warmup_iterations),
                "search.generated_tokens": float(getattr(proxy_candidate, "search_generated_tokens", 0.0)),
                "search.prompt_batch_size": float(getattr(proxy_candidate, "search_prompt_batch_size", 0.0)),
                "search.prompt_batch_count": float(getattr(proxy_candidate, "search_prompt_batch_count", 0.0)),
                "search.max_prompt_tokens": float(getattr(proxy_candidate, "search_max_prompt_tokens", 0.0)),
                "search.latency_skipped": 1.0 if search_latency_skipped else 0.0,
                "search.latency_skip_reason.quality_gate_rejected": 1.0
                if search_latency_skip_reason == "quality_gate_rejected"
                else 0.0,
            }
        )
        if not proxy_accepted and (
            config.materialization_policy == MATERIALIZATION_POLICY_LEAN
            or quality_gate_stage == PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY
        ):
            metrics["per_trial.quality_gate.rejected_by_masked_proxy"] = 1.0
            raise RuntimeError("quality_gate_rejected")
        if not proxy_accepted:
            metrics["per_trial.quality_gate.masked_proxy_rejection_deferred"] = 1.0

        if config.materialization_policy == MATERIALIZATION_POLICY_LEAN:
            metrics.update(
                {
                    "objective.benchmark_score": quality_proxy_score,
                    "objective.latency_p95_seconds": search_latency,
                    "objective.latency_source.search_masked": 1.0,
                    "objective.latency_source.deployment": 0.0,
                    "quality.proxy_score": quality_proxy_score,
                    "materialization.skipped_per_trial": 1.0,
                    "materialization.retained_artifact": 0.0,
                }
            )
            quality_proxy_score, metrics = _metrics_with_adaptive_reject_decision(
                metrics,
                quality_proxy_score,
                "COMPLETE",
                adaptive_reject_decision,
            )
            _ensure_quality_report_width_group_map(config, quality_dir)
            mlflow_run_id = _log_trial_to_mlflow(
                config,
                candidate_id,
                params,
                metrics,
                artifact_uri,
                (),
                artifact_paths=(quality_dir,),
                architecture=architecture,
                trial_number=trial_number,
            )
            return QwenMultiObjectiveTrialResult(
                trial_number=trial_number,
                candidate_id=candidate_id,
                params=dict(params),
                benchmark_score=quality_proxy_score,
                latency_p95_seconds=search_latency,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=config.materialization_policy,
                finalist_candidate=False,
                search_latency_semantics=search_latency_semantics,
                materialized=False,
                artifact_uri=None,
                mlflow_run_id=mlflow_run_id,
                recipe=recipe,
                metrics=metrics,
                failure_details={},
                architecture_hash=str(architecture["hash"]),
                architecture_hash_suffix=str(architecture["hash_suffix"]),
                architecture_descriptor=dict(architecture["descriptor"]),
            )

        failure_stage = "materialization"
        _ensure_quality_report_width_group_map(config, quality_dir)
        if not proxy_accepted:
            _prepare_quality_report_for_materialization(
                quality_dir,
                candidate_id=candidate_id,
                quality_gate_stage=quality_gate_stage,
            )
        materialization_report = materialize_qwen_candidates(
            QwenCandidateMaterializationConfig(
                run_id=f"{config.run_id}-{candidate_id}",
                quality_report_path=quality_dir / "qwen-quality-search-report.json",
                output_dir=materialization_dir,
                model_id=config.model_id,
                local_files_only=config.local_files_only,
                artifact_root=config.artifact_root,
                experiment_name=config.mlflow_experiment_name,
                mlflow_tracking_uri=config.mlflow_tracking_uri,
                mlflow_experiment_name=config.mlflow_experiment_name,
                mlflow_logging_mode=MLFLOW_LOGGING_CALLER_OWNED,
                allow_width_dense_fallback=config.allow_width_dense_fallback,
            )
        )
        if materialization_report.materialized_count == 0:
            reasons = ",".join(str(item.get("reason", "unknown")) for item in materialization_report.skipped_candidates)
            raise RuntimeError(f"materialization_failed: {reasons}")
        candidate_manifest = materialization_report.candidates[0]
        artifact_uri = candidate_manifest.artifact_uri
        kd_loss_curve: tuple[float, ...] = ()
        materialized_quality_score: float | None = None
        materialized_probe_latency: float | None = None
        metrics.update(
            {
                "per_trial.kd.enabled": 1.0 if config.per_trial_kd_enabled else 0.0,
                "per_trial.kd.ran": 0.0,
                "per_trial.kd.failed": 0.0,
                "per_trial.kd.skipped": 1.0,
                "per_trial.tinybenchmarks.enabled": 1.0
                if config.per_trial_tinybenchmarks_enabled
                else 0.0,
                "per_trial.tinybenchmarks.ran": 0.0,
                "per_trial.tinybenchmarks.failed": 0.0,
                "per_trial.tinybenchmarks.skipped": 1.0,
                "per_trial.deployment_benchmark.deferred": 0.0,
                "per_trial.deployment_benchmark.ran": 0.0,
                "per_trial.deployment_benchmark.completed": 0.0,
                "per_trial.deployment_benchmark.failed": 0.0,
                "per_trial.deployment_benchmark.skipped": 0.0,
                "per_trial.deployment_benchmark.mode.deferred": 1.0
                if config.per_trial_deployment_benchmark_mode == PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED
                else 0.0,
                "per_trial.deployment_benchmark.mode.inline": 1.0
                if config.per_trial_deployment_benchmark_mode == PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE
                else 0.0,
                "per_trial.deployment_benchmark.mode.disabled": 1.0
                if config.per_trial_deployment_benchmark_mode == PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DISABLED
                else 0.0,
                "per_trial.optimizer_latency_source.search_proxy": 1.0
                if config.per_trial_optimizer_latency_source == PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_SEARCH_PROXY
                else 0.0,
                "per_trial.optimizer_latency_source.materialized_probe": 1.0
                if config.per_trial_optimizer_latency_source == PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_MATERIALIZED_PROBE
                else 0.0,
                "per_trial.materialized_probe.ran": 0.0,
                "per_trial.materialized_probe.completed": 0.0,
                "per_trial.materialized_probe.failed": 0.0,
            }
        )
        pre_benchmark_result = QwenMultiObjectiveTrialResult(
            trial_number=trial_number,
            candidate_id=candidate_id,
            params=dict(params),
            benchmark_score=quality_proxy_score,
            latency_p95_seconds=search_latency,
            state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=config.materialization_policy,
            finalist_candidate=False,
            search_latency_semantics=search_latency_semantics,
            materialized=True,
            artifact_uri=artifact_uri,
            recipe=recipe,
            metrics=metrics,
            failure_details={},
            architecture_hash=str(architecture["hash"]),
            architecture_hash_suffix=str(architecture["hash_suffix"]),
                architecture_descriptor=dict(architecture["descriptor"]),
            )
        if quality_gate_stage == PER_TRIAL_QUALITY_GATE_STAGE_POST_MATERIALIZATION:
            failure_stage = "materialized_quality_gate"
            materialized_quality_score, metrics = _apply_materialized_quality_gate(
                config,
                metrics,
                Path(candidate_manifest.candidate_dir),
                baseline_metrics,
                stage=quality_gate_stage,
            )
        if config.per_trial_kd_enabled:
            failure_stage = "kd"
            metrics["per_trial.kd.ran"] = 1.0
            metrics["per_trial.kd.failed"] = 1.0
            metrics["per_trial.kd.skipped"] = 0.0
            metrics.update(_run_candidate_kd(config, candidate_manifest.candidate_dir, pre_benchmark_result))
            metrics["per_trial.kd.failed"] = 0.0
            kd_loss_curve = _read_candidate_kd_loss_curve(candidate_manifest.candidate_dir)
        else:
            metrics.update(
                {
                    "kd.enabled": 0.0,
                    "kd.skipped_per_trial_disabled": 1.0,
                }
            )
        if quality_gate_stage == PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED:
            failure_stage = "post_kd_materialized_quality_gate"
            materialized_quality_score, metrics = _apply_materialized_quality_gate(
                config,
                metrics,
                Path(candidate_manifest.candidate_dir),
                baseline_metrics,
                stage=quality_gate_stage,
            )

        if config.per_trial_tinybenchmarks_enabled:
            failure_stage = "tinybenchmarks"
            metrics["per_trial.tinybenchmarks.ran"] = 1.0
            metrics["per_trial.tinybenchmarks.failed"] = 1.0
            metrics["per_trial.tinybenchmarks.skipped"] = 0.0
            tinybench_report = tinybenchmarks_runner(
                TinyBenchmarksConfig(
                    run_id=f"{config.run_id}-{candidate_id}",
                    model_path=str(candidate_manifest.candidate_dir),
                    output_dir=tinybench_dir,
                    tasks=config.tinybenchmarks_tasks,
                    device=config.device,
                    batch_size=config.tinybenchmarks_batch_size,
                    local_files_only=config.local_files_only,
                    limit=config.tinybenchmarks_limit,
                    generation_max_tokens=config.tinybenchmarks_generation_max_tokens,
                    torch_dtype=config.benchmark_torch_dtype,
                )
            )
            if tinybench_report.failure_modes:
                raise RuntimeError(";".join(tinybench_report.failure_modes))
            benchmark_score = float(tinybench_report.benchmark_score)
            metrics.update(tinybench_report.mlflow_metrics())
            metrics.update(
                {
                    "per_trial.tinybenchmarks.failed": 0.0,
                    "tinybenchmarks.skipped": 0.0,
                    "objective.quality_source.search_proxy": 0.0,
                    "objective.quality_source.tinybenchmarks": 1.0,
                }
            )
        else:
            benchmark_score = materialized_quality_score if materialized_quality_score is not None else quality_proxy_score
            metrics.update(
                {
                    "tinybenchmarks.skipped": 1.0,
                    "tinybenchmarks.skipped_per_trial_disabled": 1.0,
                    "objective.quality_source.search_proxy": 0.0 if materialized_quality_score is not None else 1.0,
                    "objective.quality_source.materialized_heldout": 1.0
                    if materialized_quality_score is not None
                    else float(metrics.get("objective.quality_source.materialized_heldout", 0.0)),
                    "objective.quality_source.tinybenchmarks": 0.0,
                }
            )

        if (
            config.per_trial_deployment_benchmark_mode == PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED
            and config.per_trial_optimizer_latency_source == PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_MATERIALIZED_PROBE
        ):
            failure_stage = "materialized_latency_probe"
            metrics["per_trial.materialized_probe.ran"] = 1.0
            metrics["per_trial.materialized_probe.failed"] = 1.0
            probe_config = _materialized_probe_config(config)
            probe_benchmark = _benchmark_materialization_report(
                probe_config,
                run_id=f"{config.run_id}-{candidate_id}-materialized-probe",
                materialization_report_path=materialization_dir / "qwen-candidate-materialization-report.json",
                output_dir=materialized_probe_dir,
                warmup_iterations=_effective_materialized_probe_benchmark_warmup_iterations(config),
            )
            materialized_probe_latency = float(probe_benchmark.latency_p95_seconds)
            metrics.update(_materialized_probe_benchmark_metrics(probe_benchmark))
            metrics.update(
                {
                    "per_trial.materialized_probe.completed": 1.0,
                    "per_trial.materialized_probe.failed": 0.0,
                    "objective.latency_source.materialized_probe": 1.0,
                    "objective.latency_source.search_masked": 0.0,
                    "objective.latency_source.deployment": 0.0,
                }
            )

        if config.per_trial_deployment_benchmark_mode != PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE:
            metrics.update(_candidate_materialization_metrics(candidate_manifest))
            metrics.update(
                {
                    "objective.benchmark_score": benchmark_score,
                    "quality.loss_regression": float(metrics.get("quality.loss_regression", 0.0)),
                    "materialization.skipped_per_trial": 0.0,
                    "materialization.retained_artifact": 1.0,
                }
            )
            if config.per_trial_deployment_benchmark_mode == PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED:
                deferred_latency = (
                    materialized_probe_latency
                    if materialized_probe_latency is not None
                    else _deferred_per_trial_objective_latency(config, search_latency)
                )
                metrics.update(
                    {
                        "per_trial.deployment_benchmark.deferred": 1.0,
                        "per_trial.deployment_benchmark.skipped": 1.0,
                        "objective.latency_p95_seconds": deferred_latency,
                        "objective.latency_source.search_masked": 1.0
                        if materialized_probe_latency is None
                        and config.deferred_benchmark_objective_latency_source
                        == DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE_SEARCH_PROXY
                        else 0.0,
                        "objective.latency_source.placeholder": 1.0
                        if materialized_probe_latency is None
                        and config.deferred_benchmark_objective_latency_source
                        == DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE_PLACEHOLDER
                        else 0.0,
                        "objective.latency_source.materialized_probe": 1.0
                        if materialized_probe_latency is not None
                        else 0.0,
                        "objective.latency_source.deployment": 0.0,
                    }
                )
            else:
                metrics.update(
                    {
                        "per_trial.deployment_benchmark.skipped": 1.0,
                        "per_trial.deployment_benchmark.skipped_disabled": 1.0,
                        "objective.latency_p95_seconds": search_latency,
                        "objective.latency_source.search_masked": 1.0,
                        "objective.latency_source.materialized_probe": 0.0,
                        "objective.latency_source.deployment": 0.0,
                    }
                )
            benchmark_score, metrics = _metrics_with_adaptive_reject_decision(
                metrics,
                benchmark_score,
                "COMPLETE",
                adaptive_reject_decision,
            )
            mlflow_run_id = _log_trial_to_mlflow(
                config,
                candidate_id,
                params,
                metrics,
                artifact_uri,
                (),
                artifact_paths=(Path(candidate_manifest.candidate_dir),),
                architecture=architecture,
                trial_number=trial_number,
                kd_loss_curve=kd_loss_curve,
            )
            return _with_objective_scores(
                config,
                QwenMultiObjectiveTrialResult(
                    trial_number=trial_number,
                    candidate_id=candidate_id,
                    params=dict(params),
                    benchmark_score=benchmark_score,
                    latency_p95_seconds=float(metrics["objective.latency_p95_seconds"]),
                    state="COMPLETE",
                    pareto_candidate=False,
                    materialization_policy=config.materialization_policy,
                    finalist_candidate=False,
                    search_latency_semantics=search_latency_semantics,
                    materialized=True,
                    artifact_uri=artifact_uri,
                    mlflow_run_id=mlflow_run_id,
                    recipe=recipe,
                    metrics=metrics,
                    architecture_hash=str(architecture["hash"]),
                    architecture_hash_suffix=str(architecture["hash_suffix"]),
                    architecture_descriptor=dict(architecture["descriptor"]),
                ),
                baseline_metrics or {},
            )

        failure_stage = "benchmark"
        metrics["per_trial.deployment_benchmark.ran"] = 1.0
        metrics["per_trial.deployment_benchmark.failed"] = 1.0
        metrics.update(_benchmark_isolation_metrics(config, trial_number=trial_number))
        benchmark = _benchmark_materialization_report(
            config,
            run_id=f"{config.run_id}-{candidate_id}",
            materialization_report_path=materialization_dir / "qwen-candidate-materialization-report.json",
            output_dir=benchmark_dir,
        )
        metrics.update(_deployment_benchmark_metrics(benchmark))
        metrics.update(_candidate_materialization_metrics(candidate_manifest))
        inline_quality_loss_regression = float(dict(benchmark.quality).get("loss_regression", 0.0))
        if float(metrics.get("objective.quality_source.materialized_heldout", 0.0) or 0.0) == 1.0:
            inline_quality_loss_regression = float(metrics.get("quality.loss_regression", inline_quality_loss_regression))
        metrics.update(
            {
                "per_trial.deployment_benchmark.completed": 1.0,
                "per_trial.deployment_benchmark.failed": 0.0,
                "objective.benchmark_score": benchmark_score,
                "objective.latency_p95_seconds": benchmark.latency_p95_seconds,
                "objective.latency_source.search_masked": 0.0,
                "objective.latency_source.materialized_probe": 0.0,
                "objective.latency_source.deployment": 1.0,
                "quality.loss_regression": inline_quality_loss_regression,
                "materialization.skipped_per_trial": 0.0,
                "materialization.retained_artifact": 1.0,
            }
        )
        metrics = _metrics_with_single_latency_calibration(metrics, benchmark.latency_p95_seconds)
        metrics = _metrics_with_baseline_deltas(metrics, baseline_metrics or {})
        benchmark_score, metrics = _metrics_with_adaptive_reject_decision(
            metrics,
            benchmark_score,
            "COMPLETE",
            adaptive_reject_decision,
        )
        mlflow_run_id = _log_trial_to_mlflow(
            config,
            candidate_id,
            params,
            metrics,
            artifact_uri,
            (),
            artifact_paths=(Path(candidate_manifest.candidate_dir),),
            architecture=architecture,
            trial_number=trial_number,
            kd_loss_curve=kd_loss_curve,
        )
        return QwenMultiObjectiveTrialResult(
                trial_number=trial_number,
                candidate_id=candidate_id,
                params=dict(params),
                benchmark_score=benchmark_score,
                latency_p95_seconds=benchmark.latency_p95_seconds,
                state="COMPLETE",
            pareto_candidate=False,
            materialization_policy=config.materialization_policy,
            finalist_candidate=False,
            search_latency_semantics=search_latency_semantics,
            materialized=True,
            artifact_uri=artifact_uri,
            mlflow_run_id=mlflow_run_id,
            recipe=recipe,
            metrics=metrics,
            benchmark_contract=dict(getattr(benchmark, "benchmark_contract", {}) or {}),
            benchmark_isolation_mode=config.benchmark_isolation_mode,
            benchmark_isolation_applied=metrics.get("benchmark.isolation.applied") == 1.0,
            architecture_hash=str(architecture["hash"]),
            architecture_hash_suffix=str(architecture["hash_suffix"]),
            architecture_descriptor=dict(architecture["descriptor"]),
        )
    except Exception as exc:
        failure_modes.append(str(exc))
        failure_details = _trial_failure_details(
            config,
            trial_number=trial_number,
            candidate_id=candidate_id,
            params=params,
            recipe=recipe,
            stage=failure_stage,
            exc=exc,
        )
        _emit_trial_failure_event(config, failure_details)
        metrics.update(
            {
                "objective.benchmark_score": 0.0,
                "objective.latency_p95_seconds": FAILED_TRIAL_LATENCY_P95_SECONDS,
                "objective.latency_source.materialized_probe": 0.0,
                **_trial_failure_metrics(failure_details),
            }
        )
        if (
            config.materialization_policy == MATERIALIZATION_POLICY_PER_TRIAL
            and artifact_uri is not None
            and failure_details.get("category") == "quality_gate"
            and str(failure_details.get("stage", "")).endswith("quality_gate")
        ):
            metrics = _delete_per_trial_materialization_dir(config, trial_number, metrics)
            metrics["materialization.retained_artifact"] = 0.0
            metrics["materialization.retention.quality_gate_reject"] = 1.0
            artifact_uri = None
        failure_score, metrics = _metrics_with_adaptive_reject_decision(
            metrics,
            0.0,
            "FAIL",
            adaptive_reject_decision,
        )
        mlflow_run_id = _log_trial_to_mlflow(
            config,
            candidate_id,
            params,
            metrics,
            artifact_uri,
            tuple(failure_modes),
            architecture=architecture,
            trial_number=trial_number,
            failure_details=failure_details,
        )
        return QwenMultiObjectiveTrialResult(
            trial_number=trial_number,
            candidate_id=candidate_id,
            params=dict(params),
            benchmark_score=failure_score,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            state="FAIL",
            pareto_candidate=False,
            materialization_policy=config.materialization_policy,
            finalist_candidate=False,
            materialized=artifact_uri is not None,
            artifact_uri=artifact_uri,
            mlflow_run_id=mlflow_run_id,
            recipe=recipe,
            metrics=metrics,
            benchmark_isolation_mode=config.benchmark_isolation_mode,
            benchmark_isolation_applied=metrics.get("benchmark.isolation.applied") == 1.0,
            failure_modes=tuple(failure_modes),
            failure_details=failure_details,
            architecture_hash=str(architecture["hash"]),
            architecture_hash_suffix=str(architecture["hash_suffix"]),
            architecture_descriptor=dict(architecture["descriptor"]),
        )


def _materialize_lean_finalists(
    config: QwenMultiObjectiveConfig,
    ranked: Sequence[QwenMultiObjectiveTrialResult],
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
    baseline_metrics: Mapping[str, float],
    source_output_dir: Path | None = None,
) -> tuple[QwenMultiObjectiveTrialResult, ...]:
    sample_numbers = _latency_calibration_sample_numbers(ranked, config.latency_calibration_count)
    work: list[tuple[int, QwenMultiObjectiveTrialResult, bool]] = []
    calibrated: list[QwenMultiObjectiveTrialResult | None] = []
    for result in ranked:
        should_calibrate = result.finalist_candidate or (
            config.latency_calibration_enabled and result.trial_number in sample_numbers
        )
        if not should_calibrate or result.state != "COMPLETE":
            calibrated.append(result)
            continue
        index = len(calibrated)
        calibrated.append(None)
        work.append((index, result, result.finalist_candidate))
    if _use_parallel_finalist_materialization(config, tinybenchmarks_runner, len(work)):
        materialized_results = _materialize_lean_finalists_parallel(
            config,
            work,
            baseline_metrics,
            source_output_dir=source_output_dir,
        )
    else:
        materialized_results = _materialize_lean_finalists_serial(
            config,
            work,
            tinybenchmarks_runner,
            baseline_metrics=baseline_metrics,
            source_output_dir=source_output_dir,
        )
    benchmark_ready: list[tuple[int, QwenMultiObjectiveTrialResult, bool]] = []
    for index, _, retain_artifact in work:
        materialized = materialized_results[index]
        if materialized.state != "COMPLETE":
            calibrated[index] = materialized
            continue
        benchmark_ready.append((index, materialized, retain_artifact))
    if _use_parallel_benchmarking(config, tinybenchmarks_runner, len(benchmark_ready)):
        for index, materialized in _materialize_lean_calibration_candidates_parallel(
            config,
            benchmark_ready,
            baseline_metrics,
        ).items():
            calibrated[index] = materialized
    else:
        for index, result, retain_artifact in benchmark_ready:
            calibrated[index] = _benchmark_materialized_lean_calibration_candidate(
                config,
                result,
                tinybenchmarks_runner,
                retain_artifact=retain_artifact,
                baseline_metrics=baseline_metrics,
            )
    return _add_latency_calibration_metrics(tuple(result for result in calibrated if result is not None), enabled=config.latency_calibration_enabled)


def _use_parallel_finalist_materialization(
    config: QwenMultiObjectiveConfig,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
    candidate_count: int,
) -> bool:
    return bool(
        candidate_count > 1
        and _effective_finalist_materialization_parallelism(config, candidate_count) > 1
        and tinybenchmarks_runner is run_tinybenchmarks
    )


def _materialize_lean_finalists_serial(
    config: QwenMultiObjectiveConfig,
    work: Sequence[tuple[int, QwenMultiObjectiveTrialResult, bool]],
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
    baseline_metrics: Mapping[str, float],
    source_output_dir: Path | None = None,
) -> dict[int, QwenMultiObjectiveTrialResult]:
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    if config.kd_gpu_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(config.kd_gpu_devices)
    try:
        return {
            index: _materialize_lean_calibration_candidate(
                config,
                result,
                tinybenchmarks_runner,
                retain_artifact=retain_artifact,
                baseline_metrics=baseline_metrics,
                skip_benchmark=True,
                source_output_dir=source_output_dir,
            )
            for index, result, retain_artifact in work
        }
    finally:
        if config.kd_gpu_devices:
            if previous is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous


def _use_parallel_benchmarking(
    config: QwenMultiObjectiveConfig,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
    candidate_count: int,
) -> bool:
    return bool(
        candidate_count > 1
        and config.benchmark_gpu_devices
        and config.benchmark_data_sharding_mode != BENCHMARK_DATA_SHARDING_SPLIT
        and _effective_benchmark_parallelism(config, candidate_count) > 1
        and tinybenchmarks_runner is run_tinybenchmarks
    )


def _deferred_per_trial_objective_latency(config: QwenMultiObjectiveConfig, search_latency: float) -> float:
    if config.deferred_benchmark_objective_latency_source == DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE_PLACEHOLDER:
        return FAILED_TRIAL_LATENCY_P95_SECONDS
    return search_latency


def _per_trial_deployment_benchmark_deferred(result: QwenMultiObjectiveTrialResult) -> bool:
    return bool(
        result.state == "COMPLETE"
        and result.materialization_policy == MATERIALIZATION_POLICY_PER_TRIAL
        and result.materialized
        and result.metrics.get("per_trial.deployment_benchmark.deferred") == 1.0
    )


def _benchmark_deferred_per_trial_candidates(
    config: QwenMultiObjectiveConfig,
    ranked: Sequence[QwenMultiObjectiveTrialResult],
    baseline_metrics: Mapping[str, float],
) -> tuple[QwenMultiObjectiveTrialResult, ...]:
    work: list[tuple[int, QwenMultiObjectiveTrialResult]] = [
        (index, result) for index, result in enumerate(ranked) if _per_trial_deployment_benchmark_deferred(result)
    ]
    if not work:
        return tuple(ranked)
    if (
        len(work) > 1
        and config.benchmark_gpu_devices
        and config.benchmark_data_sharding_mode != BENCHMARK_DATA_SHARDING_SPLIT
        and _effective_benchmark_parallelism(config, len(work)) > 1
    ):
        benchmarked = _benchmark_deferred_per_trial_candidates_parallel(config, work, baseline_metrics)
    else:
        benchmarked = {
            index: _benchmark_deferred_per_trial_candidate_serial(config, result, baseline_metrics=baseline_metrics)
            for index, result in work
        }
    updated = list(ranked)
    for index, result in benchmarked.items():
        updated[index] = result
    return tuple(updated)


def _benchmark_deferred_per_trial_candidate_serial(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    *,
    baseline_metrics: Mapping[str, float],
) -> QwenMultiObjectiveTrialResult:
    gpu_device = config.benchmark_gpu_devices[0] if config.benchmark_gpu_devices else None
    if gpu_device is None:
        return _benchmark_deferred_per_trial_candidate(config, result, baseline_metrics=baseline_metrics)
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_device
    try:
        return _benchmark_deferred_per_trial_candidate(
            config,
            result,
            baseline_metrics=baseline_metrics,
            benchmark_gpu_device=gpu_device,
        )
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


def _benchmark_deferred_per_trial_candidates_parallel(
    config: QwenMultiObjectiveConfig,
    work: Sequence[tuple[int, QwenMultiObjectiveTrialResult]],
    baseline_metrics: Mapping[str, float],
) -> dict[int, QwenMultiObjectiveTrialResult]:
    results: dict[int, QwenMultiObjectiveTrialResult] = {}
    worker_count = _effective_benchmark_parallelism(config, len(work))
    devices = config.benchmark_gpu_devices[:worker_count]
    batches: list[list[tuple[int, QwenMultiObjectiveTrialResult]]] = [[] for _ in devices]
    for offset, item in enumerate(work):
        batches[offset % len(devices)].append(item)
    workers = [
        _launch_per_trial_benchmark_worker_subprocess(config, batch, dict(baseline_metrics), device)
        for batch, device in zip(batches, devices)
        if batch
    ]
    for worker in workers:
        return_code = worker["process"].wait()
        batch = worker["batch"]
        device = str(worker["device"])
        worker_log_path = Path(worker["worker_log_path"])
        result_path = Path(worker["result_path"])
        if return_code == 0 and result_path.exists():
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                worker_results = _per_trial_benchmark_worker_results_from_payload(payload)
                missing_indexes = [index for index, _ in batch if index not in worker_results]
                if not missing_indexes:
                    results.update(worker_results)
                    continue
                failure_exc = RuntimeError(f"per_trial_benchmark_worker_result_missing_indexes:{missing_indexes}")
            except Exception as exc:
                failure_exc = RuntimeError(f"per_trial_benchmark_worker_result_read_failed: {exc}")
        else:
            if return_code == 0:
                failure_exc = RuntimeError("per_trial_benchmark_worker_result_missing")
            elif return_code < 0:
                failure_exc = RuntimeError(f"per_trial_benchmark_worker_signal:{-return_code}")
            else:
                failure_exc = RuntimeError(f"per_trial_benchmark_worker_exit_code:{return_code}")
        for index, result in batch:
            results[index] = _per_trial_benchmark_worker_failure_result(
                config,
                result,
                device,
                failure_exc,
                worker_log_path,
                failure_metadata=_benchmark_worker_failure_metadata(worker, return_code),
            )
    return results


def _use_parallel_search(
    config: QwenMultiObjectiveConfig,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
) -> bool:
    return bool(
        config.use_optuna
        and config.search_gpu_devices
        and _effective_search_parallelism(config, config.trial_count) > 1
        and tinybenchmarks_runner is run_tinybenchmarks
    )


def _effective_search_parallelism(config: QwenMultiObjectiveConfig, trial_count: int) -> int:
    if trial_count <= 0:
        return 0
    if not config.search_gpu_devices:
        return 1
    return max(1, len(_search_worker_gpu_assignments(config, trial_count)))


def _search_worker_gpu_assignments(config: QwenMultiObjectiveConfig, trial_count: int | None = None) -> tuple[str, ...]:
    if not config.search_gpu_devices:
        return ()
    workers_per_gpu = max(1, int(config.search_workers_per_gpu))
    assignments = tuple(
        device
        for _slot_index in range(workers_per_gpu)
        for device in config.search_gpu_devices
    )
    requested = max(1, min(int(config.search_parallelism), len(assignments)))
    if trial_count is not None:
        requested = min(requested, max(0, int(trial_count)))
    return assignments[:requested]


def _search_worker_gpu_density(assignments: Sequence[str]) -> dict[str, int]:
    return dict(Counter(str(device) for device in assignments))


def _search_worker_slot_indexes(assignments: Sequence[str]) -> tuple[int, ...]:
    seen: Counter[str] = Counter()
    slots: list[int] = []
    for device in assignments:
        key = str(device)
        slots.append(seen[key])
        seen[key] += 1
    return tuple(slots)


def _kd_requires_multi_device_visibility(config: QwenMultiObjectiveConfig) -> bool:
    """Return true when finalist KD must see more than the worker-pinned GPU."""

    if config.kd_mode != KD_MODE_QWEN_TEACHER_STUDENT:
        return False
    if config.kd_teacher_device or config.kd_student_device:
        teacher_device = config.kd_teacher_device or config.kd_student_device or config.device
        student_device = config.kd_student_device or config.kd_teacher_device or config.device
        return _resolve_kd_device_name(teacher_device) != _resolve_kd_device_name(student_device)
    if config.kd_device_strategy in {KD_DEVICE_STRATEGY_AUTO, KD_DEVICE_STRATEGY_SPLIT}:
        return _resolve_kd_device_name(config.device).startswith("cuda")
    return False


def _resolve_kd_device_name(device: str) -> str:
    return "cuda:0" if device == "cuda" else device


def _effective_benchmark_parallelism(config: QwenMultiObjectiveConfig, candidate_count: int) -> int:
    if candidate_count <= 0:
        return 0
    if not config.benchmark_gpu_devices:
        return 1
    return max(1, min(config.benchmark_max_parallelism, len(config.benchmark_gpu_devices), candidate_count))


def _effective_benchmark_shard_parallelism(config: QwenMultiObjectiveConfig) -> int:
    if config.benchmark_data_sharding_mode != BENCHMARK_DATA_SHARDING_SPLIT:
        return 1
    if not config.benchmark_gpu_devices or not config.benchmark_prompts:
        return 1
    return max(1, min(config.benchmark_max_parallelism, len(config.benchmark_gpu_devices), len(config.benchmark_prompts)))


def _effective_finalist_materialization_parallelism(config: QwenMultiObjectiveConfig, candidate_count: int) -> int:
    if candidate_count <= 0:
        return 0
    return max(1, min(config.finalist_materialization_parallelism, candidate_count))


def _effective_baseline_parallelism(config: QwenMultiObjectiveConfig) -> int:
    if not config.baseline_gpu_devices:
        return 1
    parallelism = max(1, min(config.baseline_max_parallelism, len(config.baseline_gpu_devices)))
    if config.benchmark_data_sharding_mode == BENCHMARK_DATA_SHARDING_SPLIT and config.benchmark_prompts:
        return max(1, min(parallelism, len(config.benchmark_prompts)))
    return parallelism


def _benchmark_prompt_shards(
    prompts: Sequence[str],
    *,
    worker_count: int,
    mode: str,
) -> tuple[dict[str, object], ...]:
    normalized = tuple(str(prompt) for prompt in prompts)
    if worker_count <= 0 or not normalized:
        return ()
    full_prompt_hash = _heldout_prompt_hash(normalized)
    if mode == BENCHMARK_DATA_SHARDING_REPLICATE:
        return tuple(
            {
                "prompts": normalized,
                "prompt_indexes": tuple(range(len(normalized))),
                "full_prompt_hash": full_prompt_hash,
                "shard_index": index,
                "shard_count": worker_count,
            }
            for index in range(worker_count)
        )
    shard_count = min(worker_count, len(normalized))
    shards: list[list[tuple[int, str]]] = [[] for _ in range(shard_count)]
    for index, prompt in enumerate(normalized):
        shards[index % shard_count].append((index, prompt))
    return tuple(
        {
            "prompts": tuple(prompt for _, prompt in shard),
            "prompt_indexes": tuple(index for index, _ in shard),
            "full_prompt_hash": full_prompt_hash,
            "shard_index": shard_index,
            "shard_count": shard_count,
        }
        for shard_index, shard in enumerate(shards)
        if shard
    )


def _use_parallel_baseline(
    config: QwenMultiObjectiveConfig,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
) -> bool:
    return bool(_effective_baseline_parallelism(config) > 1 and tinybenchmarks_runner is run_tinybenchmarks)


def _materialize_lean_finalists_parallel(
    config: QwenMultiObjectiveConfig,
    work: Sequence[tuple[int, QwenMultiObjectiveTrialResult, bool]],
    baseline_metrics: Mapping[str, float],
    source_output_dir: Path | None = None,
) -> dict[int, QwenMultiObjectiveTrialResult]:
    results: dict[int, QwenMultiObjectiveTrialResult] = {}
    worker_count = _effective_finalist_materialization_parallelism(config, len(work))
    batches: list[list[tuple[int, QwenMultiObjectiveTrialResult, bool]]] = [[] for _ in range(worker_count)]
    for offset, item in enumerate(work):
        batches[offset % worker_count].append(item)
    workers = [
        _launch_materialization_worker_subprocess(
            config,
            batch,
            dict(baseline_metrics),
            worker_index,
            worker_count,
            source_output_dir=source_output_dir,
        )
        for worker_index, batch in enumerate(batches)
        if batch
    ]
    for worker in workers:
        return_code = worker["process"].wait()
        batch = worker["batch"]
        worker_index = int(worker["worker_index"])
        worker_log_path = Path(worker["worker_log_path"])
        result_path = Path(worker["result_path"])
        if return_code == 0 and result_path.exists():
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                worker_results = _materialization_worker_results_from_payload(payload)
                missing_indexes = [index for index, _, _ in batch if index not in worker_results]
                if not missing_indexes:
                    results.update(worker_results)
                    continue
                failure_exc = RuntimeError(f"materialization_worker_result_missing_indexes:{missing_indexes}")
            except Exception as exc:
                failure_exc = RuntimeError(f"materialization_worker_result_read_failed: {exc}")
        else:
            if return_code == 0:
                failure_exc = RuntimeError("materialization_worker_result_missing")
            elif return_code < 0:
                failure_exc = RuntimeError(f"materialization_worker_signal:{-return_code}")
            else:
                failure_exc = RuntimeError(f"materialization_worker_exit_code:{return_code}")
        for index, result, retain_artifact in batch:
            if not retain_artifact:
                _cleanup_materialized_lean_candidate(config, result, retain_artifact=retain_artifact)
            results[index] = _materialization_worker_failure_result(
                config,
                result,
                worker_index,
                failure_exc,
                worker_log_path,
                batch,
                failure_metadata=_benchmark_worker_failure_metadata(worker, return_code),
            )
    return results


def _materialize_lean_calibration_candidates_parallel(
    config: QwenMultiObjectiveConfig,
    work: Sequence[tuple[int, QwenMultiObjectiveTrialResult, bool]],
    baseline_metrics: Mapping[str, float],
) -> dict[int, QwenMultiObjectiveTrialResult]:
    results: dict[int, QwenMultiObjectiveTrialResult] = {}
    worker_count = _effective_benchmark_parallelism(config, len(work))
    devices = config.benchmark_gpu_devices[:worker_count]
    batches: list[list[tuple[int, QwenMultiObjectiveTrialResult, bool]]] = [[] for _ in devices]
    for offset, item in enumerate(work):
        batches[offset % len(devices)].append(item)
    workers = [
        _launch_benchmark_worker_subprocess(config, batch, dict(baseline_metrics), device)
        for batch, device in zip(batches, devices)
        if batch
    ]
    for worker in workers:
        return_code = worker["process"].wait()
        batch = worker["batch"]
        device = str(worker["device"])
        worker_log_path = Path(worker["worker_log_path"])
        result_path = Path(worker["result_path"])
        if return_code == 0 and result_path.exists():
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                worker_results = _benchmark_worker_results_from_payload(payload)
                missing_indexes = [index for index, _, _ in batch if index not in worker_results]
                if not missing_indexes:
                    results.update(worker_results)
                    continue
                failure_exc = RuntimeError(f"benchmark_worker_result_missing_indexes:{missing_indexes}")
            except Exception as exc:
                failure_exc = RuntimeError(f"benchmark_worker_result_read_failed: {exc}")
        else:
            if return_code == 0:
                failure_exc = RuntimeError("benchmark_worker_result_missing")
            elif return_code < 0:
                failure_exc = RuntimeError(f"benchmark_worker_signal:{-return_code}")
            else:
                failure_exc = RuntimeError(f"benchmark_worker_exit_code:{return_code}")
        for index, result, retain_artifact in batch:
            if not retain_artifact:
                _cleanup_materialized_lean_candidate(config, result, retain_artifact=retain_artifact)
            results[index] = _benchmark_worker_failure_result(
                config,
                result,
                device,
                failure_exc,
                worker_log_path,
                batch,
                failure_metadata=_benchmark_worker_failure_metadata(worker, return_code),
            )
    return results


def _cleanup_materialized_lean_candidate(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    *,
    retain_artifact: bool,
    stage: str | None = None,
) -> None:
    if retain_artifact:
        return
    stage_name = stage or "calibration"
    trial_root = config.output_dir / f"trial-{result.trial_number:04d}"
    shutil.rmtree(trial_root / f"{stage_name}-materialization", ignore_errors=True)


def _launch_materialization_worker_subprocess(
    config: QwenMultiObjectiveConfig,
    batch: Sequence[tuple[int, QwenMultiObjectiveTrialResult, bool]],
    baseline_metrics: Mapping[str, float],
    worker_index: int,
    worker_count: int,
    source_output_dir: Path | None = None,
) -> dict[str, object]:
    worker_dir = config.output_dir / "materialization-worker-subprocesses"
    request_dir = worker_dir / "requests"
    result_dir = worker_dir / "results"
    stdout_dir = worker_dir / "stdout"
    stderr_dir = worker_dir / "stderr"
    for directory in (request_dir, result_dir, stdout_dir, stderr_dir):
        directory.mkdir(parents=True, exist_ok=True)
    token = _safe_evidence_token(str(worker_index))
    request_path = request_dir / f"worker-{token}.json"
    result_path = result_dir / f"worker-{token}.json"
    stdout_path = stdout_dir / f"worker-{token}.log"
    stderr_path = stderr_dir / f"worker-{token}.log"
    worker_log_path = _materialization_worker_log_path(config, worker_index)
    request_payload = _materialization_worker_request_payload(
        config,
        batch,
        baseline_metrics,
        worker_index,
        worker_count,
        source_output_dir=source_output_dir,
    )
    request_path.write_text(json.dumps(request_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update(BENCHMARK_WORKER_THREAD_ENV)
    if config.kd_gpu_devices:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(config.kd_gpu_devices)
    command = [
        sys.executable,
        "-m",
        "slm_optimizer.optimization.qwen_multi_objective_benchmark_worker",
        "--materialization-request-path",
        str(request_path),
        "--result-path",
        str(result_path),
    ]
    stdout_handle = stdout_path.open("wb")
    stderr_handle = stderr_path.open("wb")
    try:
        process = subprocess.Popen(command, env=env, stdout=stdout_handle, stderr=stderr_handle)
    finally:
        stdout_handle.close()
        stderr_handle.close()
    return {
        "process": process,
        "command": command,
        "worker_index": worker_index,
        "worker_count": worker_count,
        "device": ",".join(config.kd_gpu_devices),
        "batch": tuple(batch),
        "worker_log_path": worker_log_path,
        "request_path": request_path,
        "result_path": result_path,
        "stdout_path": stdout_path,
        "stderr_path": stderr_path,
        "thread_env": dict(BENCHMARK_WORKER_THREAD_ENV),
    }


def _launch_benchmark_worker_subprocess(
    config: QwenMultiObjectiveConfig,
    batch: Sequence[tuple[int, QwenMultiObjectiveTrialResult, bool]],
    baseline_metrics: Mapping[str, float],
    gpu_device: str,
) -> dict[str, object]:
    worker_dir = config.output_dir / "benchmark-worker-subprocesses"
    request_dir = worker_dir / "requests"
    result_dir = worker_dir / "results"
    stdout_dir = worker_dir / "stdout"
    stderr_dir = worker_dir / "stderr"
    for directory in (request_dir, result_dir, stdout_dir, stderr_dir):
        directory.mkdir(parents=True, exist_ok=True)
    token = _safe_evidence_token(gpu_device)
    request_path = request_dir / f"worker-gpu-{token}.json"
    result_path = result_dir / f"worker-gpu-{token}.json"
    stdout_path = stdout_dir / f"worker-gpu-{token}.log"
    stderr_path = stderr_dir / f"worker-gpu-{token}.log"
    worker_log_path = _benchmark_worker_log_path(config, gpu_device)
    request_payload = _benchmark_worker_request_payload(config, batch, baseline_metrics, gpu_device)
    request_path.write_text(json.dumps(request_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update(BENCHMARK_WORKER_THREAD_ENV)
    env["CUDA_VISIBLE_DEVICES"] = gpu_device
    command = [
        sys.executable,
        "-m",
        "slm_optimizer.optimization.qwen_multi_objective_benchmark_worker",
        "--request-path",
        str(request_path),
        "--result-path",
        str(result_path),
    ]
    stdout_handle = stdout_path.open("wb")
    stderr_handle = stderr_path.open("wb")
    try:
        process = subprocess.Popen(command, env=env, stdout=stdout_handle, stderr=stderr_handle)
    finally:
        stdout_handle.close()
        stderr_handle.close()
    return {
        "process": process,
        "command": command,
        "device": gpu_device,
        "batch": tuple(batch),
        "worker_log_path": worker_log_path,
        "request_path": request_path,
        "result_path": result_path,
        "stdout_path": stdout_path,
        "stderr_path": stderr_path,
        "thread_env": dict(BENCHMARK_WORKER_THREAD_ENV),
    }


def _benchmark_materialization_report(
    config: QwenMultiObjectiveConfig,
    *,
    run_id: str,
    materialization_report_path: Path,
    output_dir: Path,
    warmup_iterations: int | None = None,
) -> object:
    if _effective_benchmark_shard_parallelism(config) <= 1:
        report = benchmark_qwen_candidates(
            QwenCandidateBenchmarkConfig(
                run_id=run_id,
                materialization_report_path=materialization_report_path,
                output_dir=output_dir,
                device=config.device,
                prompts=config.benchmark_prompts,
                benchmark_iterations=config.benchmark_iterations,
                warmup_iterations=(
                    QwenCandidateBenchmarkConfig.__dataclass_fields__["warmup_iterations"].default
                    if warmup_iterations is None
                    else warmup_iterations
                ),
                max_new_tokens=config.benchmark_max_new_tokens,
                prompt_batch_size=config.benchmark_prompt_batch_size,
                torch_dtype=config.benchmark_torch_dtype,
                benchmark_data_sharding_mode=config.benchmark_data_sharding_mode,
                local_files_only=config.local_files_only,
                mlflow_tracking_uri=config.mlflow_tracking_uri,
                mlflow_experiment_name=config.mlflow_experiment_name,
                mlflow_logging_mode=MLFLOW_LOGGING_CALLER_OWNED,
            )
        )
        if report.failed_count:
            raise RuntimeError(";".join(_benchmark_report_failure_modes(report)))
        return report.candidates[0]
    return _benchmark_materialization_report_sharded(
        config,
        run_id=run_id,
        materialization_report_path=materialization_report_path,
        output_dir=output_dir,
    )


def _benchmark_materialization_report_sharded(
    config: QwenMultiObjectiveConfig,
    *,
    run_id: str,
    materialization_report_path: Path,
    output_dir: Path,
) -> object:
    worker_count = _effective_benchmark_shard_parallelism(config)
    devices = config.benchmark_gpu_devices[:worker_count]
    prompt_shards = _benchmark_prompt_shards(
        config.benchmark_prompts,
        worker_count=len(devices),
        mode=config.benchmark_data_sharding_mode,
    )
    if len(prompt_shards) != len(devices):
        raise RuntimeError(
            "parallel baseline benchmarking requires resolved benchmark prompts for each worker; "
            "run prompt split resolution before launching baseline workers"
        )
    workers = [
        _launch_benchmark_shard_worker_subprocess(
            config,
            run_id=f"{run_id}-shard-{int(shard['shard_index'])}",
            materialization_report_path=materialization_report_path,
            output_dir=output_dir / f"benchmark-shard-gpu-{_safe_evidence_token(device)}",
            gpu_device=device,
            prompt_shard=shard,
        )
        for device, shard in zip(devices, prompt_shards, strict=True)
    ]
    shard_results = []
    failures: list[str] = []
    for worker in workers:
        return_code = worker["process"].wait()
        result_path = Path(worker["result_path"])
        stderr_path = Path(worker["stderr_path"])
        device = str(worker["device"])
        if return_code == 0 and result_path.exists():
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                if payload.get("schema_version") != BENCHMARK_SHARD_WORKER_RESULT_SCHEMA_VERSION:
                    raise ValueError(f"unsupported benchmark shard result schema: {payload.get('schema_version')}")
                report_payload = dict(payload.get("benchmark_report", {}))
                candidates = tuple(report_payload.get("candidates", ()) or ())
                if not candidates:
                    raise ValueError("benchmark shard result missing candidate")
                shard_results.append(benchmark_result_from_dict(dict(candidates[0])))
                continue
            except Exception as exc:
                failures.append(f"{device}:{type(exc).__name__}:{exc}")
                continue
        stderr_tail = stderr_path.read_text(encoding="utf-8")[-500:] if stderr_path.exists() else ""
        failures.append(f"{device}:exit_{return_code}:{stderr_tail}")
    if failures:
        raise RuntimeError(f"benchmark_shard_worker_failed:{';'.join(failures)}")
    merged = merge_sharded_benchmark_results(shard_results)
    if not getattr(merged, "benchmark_passed", False):
        raise RuntimeError(";".join(getattr(merged, "failure_modes", ()) or ("benchmark_shard_merge_failed",)))
    return merged


def _launch_benchmark_shard_worker_subprocess(
    config: QwenMultiObjectiveConfig,
    *,
    run_id: str,
    materialization_report_path: Path,
    output_dir: Path,
    gpu_device: str,
    prompt_shard: Mapping[str, object],
) -> dict[str, object]:
    worker_dir = config.output_dir / "benchmark-shard-worker-subprocesses"
    request_dir = worker_dir / "requests"
    result_dir = worker_dir / "results"
    stdout_dir = worker_dir / "stdout"
    stderr_dir = worker_dir / "stderr"
    for directory in (request_dir, result_dir, stdout_dir, stderr_dir):
        directory.mkdir(parents=True, exist_ok=True)
    token = f"{_safe_evidence_token(gpu_device)}-{int(prompt_shard.get('shard_index', 0) or 0)}"
    request_path = request_dir / f"worker-gpu-{token}.json"
    result_path = result_dir / f"worker-gpu-{token}.json"
    stdout_path = stdout_dir / f"worker-gpu-{token}.log"
    stderr_path = stderr_dir / f"worker-gpu-{token}.log"
    request_payload = {
        "schema_version": BENCHMARK_SHARD_WORKER_REQUEST_SCHEMA_VERSION,
        "config": _config_to_worker_payload(config),
        "run_id": run_id,
        "materialization_report_path": str(materialization_report_path),
        "output_dir": str(output_dir),
        "gpu_device": gpu_device,
        "prompt_shard": dict(prompt_shard),
    }
    request_path.write_text(json.dumps(request_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update(BENCHMARK_WORKER_THREAD_ENV)
    env["CUDA_VISIBLE_DEVICES"] = gpu_device
    command = [
        sys.executable,
        "-m",
        "slm_optimizer.optimization.qwen_multi_objective_benchmark_worker",
        "--benchmark-shard-request-path",
        str(request_path),
        "--result-path",
        str(result_path),
    ]
    stdout_handle = stdout_path.open("wb")
    stderr_handle = stderr_path.open("wb")
    try:
        process = subprocess.Popen(command, env=env, stdout=stdout_handle, stderr=stderr_handle)
    finally:
        stdout_handle.close()
        stderr_handle.close()
    return {
        "process": process,
        "command": command,
        "device": gpu_device,
        "prompt_shard": dict(prompt_shard),
        "request_path": request_path,
        "result_path": result_path,
        "stdout_path": stdout_path,
        "stderr_path": stderr_path,
        "thread_env": dict(BENCHMARK_WORKER_THREAD_ENV),
    }


def _materialize_lean_calibration_candidate_worker_batch(
    config: QwenMultiObjectiveConfig,
    batch: Sequence[tuple[int, QwenMultiObjectiveTrialResult, bool]],
    baseline_metrics: Mapping[str, float],
    gpu_device: str,
) -> dict[int, QwenMultiObjectiveTrialResult]:
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_device
    worker_log_path = _benchmark_worker_log_path(config, gpu_device)
    batch_payload = [
        {
            "candidate_id": result.candidate_id,
            "trial_number": result.trial_number,
            "retain_artifact": retain_artifact,
        }
        for _, result, retain_artifact in batch
    ]
    _append_benchmark_worker_event(
        worker_log_path,
        {
            "event": "qwen_benchmark_worker_start",
            "run_id": config.run_id,
            "gpu_device": gpu_device,
            "batch": batch_payload,
        },
    )
    print(
        json.dumps(
            {
                "event": "qwen_benchmark_worker_start",
                "run_id": config.run_id,
                "gpu_device": gpu_device,
                "batch_size": len(batch),
                "worker_log_path": str(worker_log_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    try:
        results: dict[int, QwenMultiObjectiveTrialResult] = {}
        for index, result, retain_artifact in batch:
            assignment_event = {
                "event": "qwen_benchmark_gpu_assignment",
                "run_id": config.run_id,
                "candidate_id": result.candidate_id,
                "trial_number": result.trial_number,
                "gpu_device": gpu_device,
            }
            _append_benchmark_worker_event(worker_log_path, assignment_event)
            print(json.dumps(assignment_event, sort_keys=True), flush=True)
            results[index] = _benchmark_materialized_lean_calibration_candidate(
                config,
                result,
                run_tinybenchmarks,
                retain_artifact=retain_artifact,
                baseline_metrics=baseline_metrics,
                benchmark_gpu_device=gpu_device,
            )
            _append_benchmark_worker_event(
                worker_log_path,
                {
                    "event": "qwen_benchmark_worker_candidate_complete",
                    "run_id": config.run_id,
                    "candidate_id": result.candidate_id,
                    "trial_number": result.trial_number,
                    "gpu_device": gpu_device,
                    "state": results[index].state,
                    "failure_modes": list(results[index].failure_modes),
                },
            )
        _append_benchmark_worker_event(
            worker_log_path,
            {
                "event": "qwen_benchmark_worker_complete",
                "run_id": config.run_id,
                "gpu_device": gpu_device,
                "completed_count": len(results),
            },
        )
        return results
    except Exception as exc:
        _append_benchmark_worker_event(
            worker_log_path,
            {
                "event": "qwen_benchmark_worker_exception",
                "run_id": config.run_id,
                "gpu_device": gpu_device,
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous


def _materialize_lean_finalist_materialization_worker_batch(
    config: QwenMultiObjectiveConfig,
    batch: Sequence[tuple[int, QwenMultiObjectiveTrialResult, bool]],
    baseline_metrics: Mapping[str, float],
    worker_index: int,
    worker_count: int,
    source_output_dir: Path | None = None,
) -> dict[int, QwenMultiObjectiveTrialResult]:
    worker_log_path = _materialization_worker_log_path(config, worker_index)
    gpu_devices = ",".join(config.kd_gpu_devices)
    batch_payload = [
        {
            "candidate_id": result.candidate_id,
            "trial_number": result.trial_number,
            "retain_artifact": retain_artifact,
        }
        for _, result, retain_artifact in batch
    ]
    _append_materialization_worker_event(
        worker_log_path,
        {
            "event": "qwen_materialization_worker_start",
            "run_id": config.run_id,
            "worker_index": worker_index,
            "worker_count": worker_count,
            "kd_gpu_devices": list(config.kd_gpu_devices),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "batch": batch_payload,
        },
    )
    print(
        json.dumps(
            {
                "event": "qwen_materialization_worker_start",
                "run_id": config.run_id,
                "worker_index": worker_index,
                "worker_count": worker_count,
                "kd_gpu_devices": gpu_devices,
                "batch_size": len(batch),
                "worker_log_path": str(worker_log_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    started = time.perf_counter()
    try:
        results: dict[int, QwenMultiObjectiveTrialResult] = {}
        for index, result, retain_artifact in batch:
            assignment_event = {
                "event": "qwen_materialization_worker_candidate_assignment",
                "run_id": config.run_id,
                "candidate_id": result.candidate_id,
                "trial_number": result.trial_number,
                "worker_index": worker_index,
                "kd_gpu_devices": list(config.kd_gpu_devices),
            }
            _append_materialization_worker_event(worker_log_path, assignment_event)
            print(json.dumps(assignment_event, sort_keys=True), flush=True)
            materialized = _materialize_lean_calibration_candidate(
                config,
                result,
                run_tinybenchmarks,
                retain_artifact=retain_artifact,
                baseline_metrics=baseline_metrics,
                skip_benchmark=True,
                source_output_dir=source_output_dir,
            )
            metrics = dict(materialized.metrics)
            metrics.update(
                {
                    "materialization.worker_index": float(worker_index),
                    "materialization.worker_count": float(worker_count),
                    "materialization.kd_gpu_device_count": float(len(config.kd_gpu_devices)),
                }
            )
            results[index] = replace(materialized, metrics=metrics)
            _append_materialization_worker_event(
                worker_log_path,
                {
                    "event": "qwen_materialization_worker_candidate_complete",
                    "run_id": config.run_id,
                    "candidate_id": result.candidate_id,
                    "trial_number": result.trial_number,
                    "worker_index": worker_index,
                    "state": results[index].state,
                    "failure_modes": list(results[index].failure_modes),
                },
            )
        _append_materialization_worker_event(
            worker_log_path,
            {
                "event": "qwen_materialization_worker_complete",
                "run_id": config.run_id,
                "worker_index": worker_index,
                "worker_count": worker_count,
                "completed_count": len(results),
                "wall_clock_seconds": time.perf_counter() - started,
            },
        )
        return results
    except Exception as exc:
        _append_materialization_worker_event(
            worker_log_path,
            {
                "event": "qwen_materialization_worker_exception",
                "run_id": config.run_id,
                "worker_index": worker_index,
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


def _benchmark_worker_request_payload(
    config: QwenMultiObjectiveConfig,
    batch: Sequence[tuple[int, QwenMultiObjectiveTrialResult, bool]],
    baseline_metrics: Mapping[str, float],
    gpu_device: str,
) -> dict[str, object]:
    return {
        "schema_version": BENCHMARK_WORKER_REQUEST_SCHEMA_VERSION,
        "config": _config_to_worker_payload(config),
        "baseline_metrics": dict(baseline_metrics),
        "gpu_device": gpu_device,
        "batch": [
            {
                "index": index,
                "result": result.to_dict(),
                "retain_artifact": retain_artifact,
            }
            for index, result, retain_artifact in batch
        ],
    }


def _materialization_worker_request_payload(
    config: QwenMultiObjectiveConfig,
    batch: Sequence[tuple[int, QwenMultiObjectiveTrialResult, bool]],
    baseline_metrics: Mapping[str, float],
    worker_index: int,
    worker_count: int,
    source_output_dir: Path | None = None,
) -> dict[str, object]:
    return {
        "schema_version": MATERIALIZATION_WORKER_REQUEST_SCHEMA_VERSION,
        "config": _config_to_worker_payload(config),
        "baseline_metrics": dict(baseline_metrics),
        "worker_index": worker_index,
        "worker_count": worker_count,
        "source_output_dir": "" if source_output_dir is None else str(source_output_dir),
        "batch": [
            {
                "index": index,
                "result": result.to_dict(),
                "retain_artifact": retain_artifact,
            }
            for index, result, retain_artifact in batch
        ],
    }


def _launch_per_trial_benchmark_worker_subprocess(
    config: QwenMultiObjectiveConfig,
    batch: Sequence[tuple[int, QwenMultiObjectiveTrialResult]],
    baseline_metrics: Mapping[str, float],
    gpu_device: str,
) -> dict[str, object]:
    worker_dir = config.output_dir / "per-trial-benchmark-worker-subprocesses"
    request_dir = worker_dir / "requests"
    result_dir = worker_dir / "results"
    stdout_dir = worker_dir / "stdout"
    stderr_dir = worker_dir / "stderr"
    for directory in (request_dir, result_dir, stdout_dir, stderr_dir):
        directory.mkdir(parents=True, exist_ok=True)
    token = _safe_evidence_token(gpu_device)
    request_path = request_dir / f"worker-gpu-{token}.json"
    result_path = result_dir / f"worker-gpu-{token}.json"
    stdout_path = stdout_dir / f"worker-gpu-{token}.log"
    stderr_path = stderr_dir / f"worker-gpu-{token}.log"
    worker_log_path = _benchmark_worker_log_path(config, gpu_device)
    request_payload = _per_trial_benchmark_worker_request_payload(config, batch, baseline_metrics, gpu_device)
    request_path.write_text(json.dumps(request_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update(BENCHMARK_WORKER_THREAD_ENV)
    env["CUDA_VISIBLE_DEVICES"] = gpu_device
    command = [
        sys.executable,
        "-m",
        "slm_optimizer.optimization.qwen_multi_objective_benchmark_worker",
        "--per-trial-benchmark-request-path",
        str(request_path),
        "--result-path",
        str(result_path),
    ]
    stdout_handle = stdout_path.open("wb")
    stderr_handle = stderr_path.open("wb")
    try:
        process = subprocess.Popen(command, env=env, stdout=stdout_handle, stderr=stderr_handle)
    finally:
        stdout_handle.close()
        stderr_handle.close()
    return {
        "process": process,
        "command": command,
        "device": gpu_device,
        "batch": tuple(batch),
        "worker_log_path": worker_log_path,
        "request_path": request_path,
        "result_path": result_path,
        "stdout_path": stdout_path,
        "stderr_path": stderr_path,
        "thread_env": dict(BENCHMARK_WORKER_THREAD_ENV),
    }


def _per_trial_benchmark_worker_request_payload(
    config: QwenMultiObjectiveConfig,
    batch: Sequence[tuple[int, QwenMultiObjectiveTrialResult]],
    baseline_metrics: Mapping[str, float],
    gpu_device: str,
) -> dict[str, object]:
    return {
        "schema_version": PER_TRIAL_BENCHMARK_WORKER_REQUEST_SCHEMA_VERSION,
        "config": _config_to_worker_payload(config),
        "baseline_metrics": dict(baseline_metrics),
        "gpu_device": gpu_device,
        "batch": [
            {
                "index": index,
                "result": result.to_dict(),
            }
            for index, result in batch
        ],
    }


def _run_benchmark_worker_request(request_path: Path, result_path: Path) -> None:
    payload = json.loads(request_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != BENCHMARK_WORKER_REQUEST_SCHEMA_VERSION:
        raise ValueError(f"unsupported benchmark worker request schema: {payload.get('schema_version')}")
    config = _config_from_worker_payload(payload["config"])
    batch = tuple(
        (
            int(item["index"]),
            _trial_result_from_worker_payload(item["result"]),
            bool(item["retain_artifact"]),
        )
        for item in payload["batch"]
    )
    results = _materialize_lean_calibration_candidate_worker_batch(
        config,
        batch,
        dict(payload["baseline_metrics"]),
        str(payload["gpu_device"]),
    )
    result_payload = {
        "schema_version": BENCHMARK_WORKER_RESULT_SCHEMA_VERSION,
        "results": {str(index): result.to_dict() for index, result in results.items()},
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _run_benchmark_shard_worker_request(request_path: Path, result_path: Path) -> None:
    payload = json.loads(request_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != BENCHMARK_SHARD_WORKER_REQUEST_SCHEMA_VERSION:
        raise ValueError(f"unsupported benchmark shard worker request schema: {payload.get('schema_version')}")
    config = _config_from_worker_payload(payload["config"])
    shard = dict(payload["prompt_shard"])
    gpu_device = str(payload["gpu_device"])
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_device
    try:
        report = benchmark_qwen_candidates(
            QwenCandidateBenchmarkConfig(
                run_id=str(payload["run_id"]),
                materialization_report_path=Path(str(payload["materialization_report_path"])),
                output_dir=Path(str(payload["output_dir"])),
                device=config.device,
                prompts=tuple(str(prompt) for prompt in shard.get("prompts", ())),
                benchmark_iterations=config.benchmark_iterations,
                max_new_tokens=config.benchmark_max_new_tokens,
                prompt_batch_size=config.benchmark_prompt_batch_size,
                torch_dtype=config.benchmark_torch_dtype,
                benchmark_data_sharding_mode=config.benchmark_data_sharding_mode,
                prompt_indexes=tuple(int(index) for index in shard.get("prompt_indexes", ()) or ()),
                full_prompt_hash=str(shard.get("full_prompt_hash", "")),
                shard_index=int(shard.get("shard_index", 0) or 0),
                shard_count=int(shard.get("shard_count", 1) or 1),
                local_files_only=config.local_files_only,
                mlflow_tracking_uri=config.mlflow_tracking_uri,
                mlflow_experiment_name=config.mlflow_experiment_name,
                mlflow_logging_mode=MLFLOW_LOGGING_CALLER_OWNED,
            )
        )
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous
    result_payload = {
        "schema_version": BENCHMARK_SHARD_WORKER_RESULT_SCHEMA_VERSION,
        "gpu_device": gpu_device,
        "prompt_shard": shard,
        "benchmark_report": report.to_dict(),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _run_per_trial_benchmark_worker_request(request_path: Path, result_path: Path) -> None:
    payload = json.loads(request_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != PER_TRIAL_BENCHMARK_WORKER_REQUEST_SCHEMA_VERSION:
        raise ValueError(f"unsupported per-trial benchmark worker request schema: {payload.get('schema_version')}")
    config = _config_from_worker_payload(payload["config"])
    gpu_device = str(payload["gpu_device"])
    batch = tuple(
        (
            int(item["index"]),
            _trial_result_from_worker_payload(item["result"]),
        )
        for item in payload["batch"]
    )
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_device
    try:
        results = {
            index: _benchmark_deferred_per_trial_candidate(
                config,
                result,
                baseline_metrics=dict(payload["baseline_metrics"]),
                benchmark_gpu_device=gpu_device,
            )
            for index, result in batch
        }
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous
    result_payload = {
        "schema_version": PER_TRIAL_BENCHMARK_WORKER_RESULT_SCHEMA_VERSION,
        "results": {str(index): result.to_dict() for index, result in results.items()},
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _run_materialization_worker_request(request_path: Path, result_path: Path) -> None:
    payload = json.loads(request_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != MATERIALIZATION_WORKER_REQUEST_SCHEMA_VERSION:
        raise ValueError(f"unsupported materialization worker request schema: {payload.get('schema_version')}")
    config = _config_from_worker_payload(payload["config"])
    batch = tuple(
        (
            int(item["index"]),
            _trial_result_from_worker_payload(item["result"]),
            bool(item["retain_artifact"]),
        )
        for item in payload["batch"]
    )
    results = _materialize_lean_finalist_materialization_worker_batch(
        config,
        batch,
        dict(payload["baseline_metrics"]),
        int(payload["worker_index"]),
        int(payload["worker_count"]),
        source_output_dir=Path(str(payload["source_output_dir"])) if payload.get("source_output_dir") else None,
    )
    result_payload = {
        "schema_version": MATERIALIZATION_WORKER_RESULT_SCHEMA_VERSION,
        "results": {str(index): result.to_dict() for index, result in results.items()},
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _launch_baseline_worker_subprocess(
    config: QwenMultiObjectiveConfig,
    baseline_materialization_report: Path,
    quality_metrics: Mapping[str, float],
    gpu_device: str,
    tasks: Sequence[str],
    prompt_shard: Mapping[str, object],
) -> dict[str, object]:
    worker_dir = config.output_dir / "baseline-worker-subprocesses"
    request_dir = worker_dir / "requests"
    result_dir = worker_dir / "results"
    stdout_dir = worker_dir / "stdout"
    stderr_dir = worker_dir / "stderr"
    for directory in (request_dir, result_dir, stdout_dir, stderr_dir):
        directory.mkdir(parents=True, exist_ok=True)
    token = _safe_evidence_token(gpu_device)
    request_path = request_dir / f"worker-gpu-{token}.json"
    result_path = result_dir / f"worker-gpu-{token}.json"
    stdout_path = stdout_dir / f"worker-gpu-{token}.log"
    stderr_path = stderr_dir / f"worker-gpu-{token}.log"
    request_payload = {
        "schema_version": BASELINE_WORKER_REQUEST_SCHEMA_VERSION,
        "config": _config_to_worker_payload(config),
        "baseline_materialization_report": str(baseline_materialization_report),
        "quality_metrics": dict(quality_metrics),
        "gpu_device": gpu_device,
        "tasks": list(tasks),
        "prompt_shard": dict(prompt_shard),
    }
    request_path.write_text(json.dumps(request_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update(BENCHMARK_WORKER_THREAD_ENV)
    env["CUDA_VISIBLE_DEVICES"] = gpu_device
    command = [
        sys.executable,
        "-m",
        "slm_optimizer.optimization.qwen_multi_objective_benchmark_worker",
        "--baseline-request-path",
        str(request_path),
        "--result-path",
        str(result_path),
    ]
    stdout_handle = stdout_path.open("wb")
    stderr_handle = stderr_path.open("wb")
    try:
        process = subprocess.Popen(command, env=env, stdout=stdout_handle, stderr=stderr_handle)
    finally:
        stdout_handle.close()
        stderr_handle.close()
    return {
        "process": process,
        "command": command,
        "device": gpu_device,
        "request_path": request_path,
        "result_path": result_path,
        "stdout_path": stdout_path,
        "stderr_path": stderr_path,
    }


def _run_baseline_worker_request(request_path: Path, result_path: Path) -> None:
    payload = json.loads(request_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != BASELINE_WORKER_REQUEST_SCHEMA_VERSION:
        raise ValueError(f"unsupported baseline worker request schema: {payload.get('schema_version')}")
    config = _config_from_worker_payload(payload["config"])
    gpu_device = str(payload["gpu_device"])
    metrics, benchmark_result = _run_baseline_worker(
        config,
        Path(str(payload["baseline_materialization_report"])),
        dict(payload.get("quality_metrics", {})),
        gpu_device,
        tuple(str(task) for task in payload.get("tasks", config.tinybenchmarks_tasks)),
        dict(payload.get("prompt_shard", {})),
    )
    result_payload = {
        "schema_version": BASELINE_WORKER_RESULT_SCHEMA_VERSION,
        "gpu_device": gpu_device,
        "metrics": metrics,
        "benchmark_result": benchmark_result.to_dict(),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _run_baseline_worker(
    config: QwenMultiObjectiveConfig,
    baseline_materialization_report: Path,
    quality_metrics: Mapping[str, float],
    gpu_device: str,
    tasks: Sequence[str] | None = None,
    prompt_shard: Mapping[str, object] | None = None,
) -> tuple[dict[str, float], object]:
    token = _safe_evidence_token(gpu_device)
    benchmark_tasks = tuple(tasks or config.tinybenchmarks_tasks)
    metrics: dict[str, float] = {}
    tinybench_report = run_tinybenchmarks(
        TinyBenchmarksConfig(
            run_id=f"{config.run_id}-baseline-gpu-{token}",
            model_path=config.model_id,
            output_dir=config.output_dir / "baseline" / f"tinybenchmarks-gpu-{token}",
            tasks=benchmark_tasks,
            device=config.device,
            batch_size=config.tinybenchmarks_batch_size,
            local_files_only=config.local_files_only,
            limit=config.tinybenchmarks_limit,
            generation_max_tokens=config.tinybenchmarks_generation_max_tokens,
            torch_dtype=config.benchmark_torch_dtype,
        )
    )
    if tinybench_report.failure_modes:
        raise RuntimeError(";".join(tinybench_report.failure_modes))
    metrics.update(tinybench_report.mlflow_metrics())
    metrics["baseline_worker.task_coverage_count"] = float(max(1, len(benchmark_tasks)))
    shard = dict(prompt_shard or {})
    shard_prompts = tuple(str(prompt) for prompt in shard.get("prompts", config.benchmark_prompts))
    shard_indexes = tuple(int(index) for index in shard.get("prompt_indexes", ()) or ())
    shard_index = int(shard.get("shard_index", 0) or 0)
    shard_count = int(shard.get("shard_count", 1) or 1)
    full_prompt_hash = str(shard.get("full_prompt_hash", _heldout_prompt_hash(config.benchmark_prompts)))

    benchmark_report = benchmark_qwen_candidates(
        QwenCandidateBenchmarkConfig(
            run_id=f"{config.run_id}-baseline-gpu-{token}",
            materialization_report_path=baseline_materialization_report,
            output_dir=config.output_dir / "baseline" / f"benchmark-gpu-{token}",
            device=config.device,
            benchmark_iterations=config.benchmark_iterations,
            max_new_tokens=config.benchmark_max_new_tokens,
            prompts=shard_prompts,
            prompt_batch_size=config.benchmark_prompt_batch_size,
            torch_dtype=config.benchmark_torch_dtype,
            benchmark_data_sharding_mode=config.benchmark_data_sharding_mode,
            prompt_indexes=shard_indexes,
            full_prompt_hash=full_prompt_hash,
            shard_index=shard_index,
            shard_count=shard_count,
            local_files_only=config.local_files_only,
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_logging_mode=MLFLOW_LOGGING_CALLER_OWNED,
        )
    )
    if benchmark_report.failed_count:
        raise RuntimeError(";".join(benchmark_report.candidates[0].failure_modes))
    benchmark = benchmark_report.candidates[0]
    contract = dict(getattr(benchmark, "benchmark_contract", {}) or {})
    metrics.update(
        {
            "latency_p50_seconds": benchmark.latency_p50_seconds,
            "latency_p95_seconds": benchmark.latency_p95_seconds,
            "tokens_per_second": benchmark.tokens_per_second,
            "gpu_memory_peak_mb": benchmark.gpu_memory_peak_mb,
            "gpu_memory_allocated_mb": benchmark.gpu_memory_allocated_mb,
            "gpu_memory_model_loaded_mb": benchmark.gpu_memory_model_loaded_mb,
            "gpu_memory_model_load_delta_mb": benchmark.gpu_memory_model_load_delta_mb,
            "gpu_memory_generation_peak_delta_mb": benchmark.gpu_memory_generation_peak_delta_mb,
            "gpu_memory_reserved_mb": benchmark.gpu_memory_reserved_mb,
            "load_time_seconds": benchmark.load_time_seconds,
            "benchmark_max_new_tokens": float(contract.get("max_new_tokens", 0.0) or 0.0),
            "benchmark_iterations": float(contract.get("benchmark_iterations", 0.0) or 0.0),
            "benchmark_warmup_iterations": float(contract.get("warmup_iterations", 0.0) or 0.0),
            "benchmark_prompt_count": float(contract.get("prompt_count", 0.0) or 0.0),
            "benchmark_prompt_batch_size": float(contract.get("prompt_batch_size", 0.0) or 0.0),
            "benchmark_prompt_batch_count": float(contract.get("prompt_batch_count", 0.0) or 0.0),
            "benchmark_max_prompt_tokens": float(contract.get("max_prompt_tokens", 0.0) or 0.0),
            "benchmark_data_sharding_effective": 1.0
            if contract.get("benchmark_data_sharding_mode") == BENCHMARK_DATA_SHARDING_SPLIT
            else 0.0,
            "benchmark_shard_index": float(contract.get("shard_index", 0.0) or 0.0),
            "benchmark_shard_count": float(contract.get("shard_count", 1.0) or 1.0),
        }
    )
    metrics.update({key.removeprefix("baseline."): value for key, value in quality_metrics.items() if key.startswith("baseline.")})
    return {key: float(value) for key, value in metrics.items()}, benchmark


def _baseline_worker_metrics_from_payload(payload: Mapping[str, object]) -> tuple[str, dict[str, float], object | None]:
    if payload.get("schema_version") != BASELINE_WORKER_RESULT_SCHEMA_VERSION:
        raise ValueError(f"unsupported baseline worker result schema: {payload.get('schema_version')}")
    benchmark_payload = payload.get("benchmark_result")
    benchmark_result = benchmark_result_from_dict(dict(benchmark_payload)) if isinstance(benchmark_payload, Mapping) else None
    return (
        str(payload["gpu_device"]),
        {str(key): float(value) for key, value in dict(payload.get("metrics", {})).items()},
        benchmark_result,
    )


def _benchmark_worker_results_from_payload(payload: Mapping[str, object]) -> dict[int, QwenMultiObjectiveTrialResult]:
    if payload.get("schema_version") != BENCHMARK_WORKER_RESULT_SCHEMA_VERSION:
        raise ValueError(f"unsupported benchmark worker result schema: {payload.get('schema_version')}")
    results = payload.get("results")
    if not isinstance(results, Mapping):
        raise ValueError("benchmark worker result payload missing results")
    return {int(index): _trial_result_from_worker_payload(result) for index, result in results.items()}


def _per_trial_benchmark_worker_results_from_payload(
    payload: Mapping[str, object],
) -> dict[int, QwenMultiObjectiveTrialResult]:
    if payload.get("schema_version") != PER_TRIAL_BENCHMARK_WORKER_RESULT_SCHEMA_VERSION:
        raise ValueError(f"unsupported per-trial benchmark worker result schema: {payload.get('schema_version')}")
    results = payload.get("results")
    if not isinstance(results, Mapping):
        raise ValueError("per-trial benchmark worker result payload missing results")
    return {int(index): _trial_result_from_worker_payload(result) for index, result in results.items()}


def _materialization_worker_results_from_payload(payload: Mapping[str, object]) -> dict[int, QwenMultiObjectiveTrialResult]:
    if payload.get("schema_version") != MATERIALIZATION_WORKER_RESULT_SCHEMA_VERSION:
        raise ValueError(f"unsupported materialization worker result schema: {payload.get('schema_version')}")
    results = payload.get("results")
    if not isinstance(results, Mapping):
        raise ValueError("materialization worker result payload missing results")
    return {int(index): _trial_result_from_worker_payload(result) for index, result in results.items()}


def _candidate_manifest_from_materialization_report(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise RuntimeError(f"materialization_report_missing_candidate:{path}")
    candidate = candidates[0]
    if not isinstance(candidate, Mapping):
        raise RuntimeError(f"materialization_report_invalid_candidate:{path}")
    return dict(candidate)


def _ensure_materialization_report_file(path: Path, report: object) -> None:
    if path.exists():
        return
    if hasattr(report, "to_dict"):
        payload = report.to_dict()
    else:
        payload = {
            "schema_version": "qwen-candidate-materialization-report-v1",
            "run_id": getattr(report, "run_id", ""),
            "model_id": getattr(report, "model_id", ""),
            "source_quality_run_id": getattr(report, "source_quality_run_id", ""),
            "materialized_count": int(getattr(report, "materialized_count", 0)),
            "skipped_count": len(tuple(getattr(report, "skipped_candidates", ()))),
            "wall_clock_seconds": float(getattr(report, "wall_clock_seconds", 0.0)),
            "candidates": [_materialization_manifest_payload(candidate) for candidate in getattr(report, "candidates", ())],
            "skipped_candidates": [dict(candidate) for candidate in getattr(report, "skipped_candidates", ())],
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _materialization_manifest_payload(candidate: object) -> dict[str, object]:
    if hasattr(candidate, "to_dict"):
        return dict(candidate.to_dict())
    return {
        "candidate_id": str(getattr(candidate, "candidate_id", "")),
        "artifact_uri": str(getattr(candidate, "artifact_uri", "")),
        "candidate_dir": str(getattr(candidate, "candidate_dir")),
        "pruning": dict(getattr(candidate, "pruning", {})),
        "quality": dict(getattr(candidate, "quality", {})),
        "validation": dict(getattr(candidate, "validation", {})),
    }


def _config_to_worker_payload(config: QwenMultiObjectiveConfig) -> dict[str, object]:
    return {item.name: _json_safe_worker_value(getattr(config, item.name)) for item in fields(QwenMultiObjectiveConfig)}


def _json_safe_worker_value(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _json_safe_worker_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _json_safe_worker_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_worker_value(item) for item in value]
    return value


def _config_from_worker_payload(payload: Mapping[str, object]) -> QwenMultiObjectiveConfig:
    data = dict(payload)
    search_space_payload = dict(data.pop("search_space"))
    search_space_payload["depth_layer_counts"] = tuple(search_space_payload.get("depth_layer_counts", (1, 2)))
    search_space_payload["width_keep_ratios"] = tuple(search_space_payload.get("width_keep_ratios", (1.0,)))
    search_space_payload["width_keep_ratios_by_target"] = {
        str(target): tuple(float(ratio) for ratio in ratios)
        for target, ratios in dict(search_space_payload.get("width_keep_ratios_by_target", {})).items()
    }
    search_space_payload["width_targets"] = tuple(search_space_payload.get("width_targets", ("self_attn", "mlp")))
    search_space_payload["width_group_ids"] = tuple(search_space_payload.get("width_group_ids", ()))
    search_space_payload["width_group_targets"] = tuple(search_space_payload.get("width_group_targets", ()))
    search_space_payload["width_group_slots_enabled"] = bool(search_space_payload.get("width_group_slots_enabled", False))
    search_space_payload["width_group_choices"] = tuple(
        QwenStructuredWidthGroupChoice(**dict(choice)) for choice in search_space_payload.get("width_group_choices", ())
    )
    data["search_space"] = QwenMultiObjectiveSearchSpace(**search_space_payload)
    data["output_dir"] = Path(str(data["output_dir"]))
    data["tinybenchmarks_tasks"] = tuple(data.get("tinybenchmarks_tasks", DEFAULT_TINYBENCHMARK_TASKS))
    data["baseline_gpu_devices"] = tuple(data.get("baseline_gpu_devices", ()))
    data["search_gpu_devices"] = tuple(data.get("search_gpu_devices", ()))
    data["benchmark_gpu_devices"] = tuple(data.get("benchmark_gpu_devices", ()))
    data["kd_gpu_devices"] = tuple(data.get("kd_gpu_devices", ()))
    return QwenMultiObjectiveConfig(**data)


def _trial_result_from_worker_payload(payload: Mapping[str, object]) -> QwenMultiObjectiveTrialResult:
    data = dict(payload)
    data.pop("kd_timing", None)
    data["params"] = dict(data.get("params", {}))
    for key in ("depth_layers", "width_group_ids", "width_targets"):
        if isinstance(data["params"].get(key), list):
            data["params"][key] = tuple(data["params"][key])
    data["recipe"] = dict(data.get("recipe", {}))
    data["metrics"] = {str(key): float(value) for key, value in dict(data.get("metrics", {})).items()}
    data["benchmark_contract"] = dict(data.get("benchmark_contract", {}))
    data["failure_modes"] = tuple(data.get("failure_modes", ()))
    data["failure_details"] = dict(data.get("failure_details", {}))
    data["architecture_descriptor"] = dict(data.get("architecture_descriptor", {}))
    return QwenMultiObjectiveTrialResult(**data)


def _benchmark_worker_failure_metadata(worker: Mapping[str, object], return_code: int) -> dict[str, object]:
    signal = -return_code if return_code < 0 else None
    exit_code = return_code if return_code >= 0 else None
    return {
        "command": list(worker["command"]),
        "request_path": str(worker["request_path"]),
        "result_path": str(worker["result_path"]),
        "stdout_path": str(worker["stdout_path"]),
        "stderr_path": str(worker["stderr_path"]),
        "exit_code": exit_code,
        "signal": signal,
        "worker_count": worker.get("worker_count"),
        "thread_env": dict(worker["thread_env"]),
    }


def _benchmark_worker_failure_result(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    gpu_device: str,
    exc: Exception,
    worker_log_path: Path,
    batch: Sequence[tuple[int, QwenMultiObjectiveTrialResult, bool]],
    failure_metadata: Mapping[str, object] | None = None,
) -> QwenMultiObjectiveTrialResult:
    now = time.time()
    classification = _classify_benchmark_worker_failure(exc)
    failure_metadata = dict(failure_metadata or {})
    created_at = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
    details: dict[str, object] = {
        "schema_version": "qwen-benchmark-worker-failure-v1",
        "run_id": config.run_id,
        "classification": classification,
        "category": "benchmark_worker",
        "stage": "finalist_benchmark",
        "candidate_id": result.candidate_id,
        "trial_number": result.trial_number,
        "gpu_device": gpu_device,
        "exception_type": type(exc).__name__,
        "message": str(exc),
        "exit_code": failure_metadata.get("exit_code"),
        "signal": failure_metadata.get("signal"),
        "created_at": created_at,
        "loki_hint": _benchmark_worker_failure_loki_hint(config, result, created_at),
        "batch": [
            {
                "candidate_id": batch_result.candidate_id,
                "trial_number": batch_result.trial_number,
                "retain_artifact": retain_artifact,
            }
            for _, batch_result, retain_artifact in batch
        ],
    }
    print(
        json.dumps(
            {
                "event": "qwen_benchmark_worker_failed",
                "run_id": config.run_id,
                "candidate_id": result.candidate_id,
                "trial_number": result.trial_number,
                "gpu_device": gpu_device,
                "classification": classification,
                "message": str(exc),
                "created_at": created_at,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    metrics = dict(result.metrics)
    metrics.update(
        {
            "materialization.finalist_retained": 0.0,
            "materialization.retained_artifact": 0.0,
            "latency.calibration_sample": 1.0,
            "benchmark.started_at": now,
            "benchmark.finished_at": now,
            "benchmark.worker_failed": 1.0,
            "benchmark.worker_failure_abrupt_exit": 1.0 if classification == "worker_process_abrupt_exit" else 0.0,
        }
    )
    failure_modes = tuple([*result.failure_modes, f"benchmark_worker_failed: {exc}"])
    mlflow_run_id = _log_trial_to_mlflow(
        config,
        result.candidate_id,
        result.params,
        metrics,
        None,
        failure_modes,
        mlflow_run_id=result.mlflow_run_id,
        architecture=_architecture_from_result(result),
        trial_number=result.trial_number,
        benchmark_gpu_device=gpu_device,
        failure_details=details,
    )
    return replace(
        result,
        state="FAIL",
        benchmark_score=0.0,
        latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
        benchmark_gpu_device=gpu_device,
        benchmark_started_at=metrics["benchmark.started_at"],
        benchmark_finished_at=metrics["benchmark.finished_at"],
        materialized=False,
        artifact_uri=None,
        mlflow_run_id=mlflow_run_id or result.mlflow_run_id,
        metrics=metrics,
        failure_modes=failure_modes,
        failure_details=details,
    )


def _per_trial_benchmark_worker_failure_result(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    gpu_device: str,
    exc: Exception,
    worker_log_path: Path,
    failure_metadata: Mapping[str, object] | None = None,
) -> QwenMultiObjectiveTrialResult:
    now = time.time()
    classification = _classify_benchmark_worker_failure(exc)
    failure_metadata = dict(failure_metadata or {})
    created_at = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
    details: dict[str, object] = {
        "schema_version": "qwen-per-trial-benchmark-worker-failure-v1",
        "run_id": config.run_id,
        "classification": classification,
        "category": "benchmark_worker",
        "stage": "deferred_per_trial_benchmark",
        "candidate_id": result.candidate_id,
        "trial_number": result.trial_number,
        "gpu_device": gpu_device,
        "worker_log_path": str(worker_log_path),
        "exception_type": type(exc).__name__,
        "message": str(exc),
        "exit_code": failure_metadata.get("exit_code"),
        "signal": failure_metadata.get("signal"),
        "created_at": created_at,
        "loki_hint": _benchmark_worker_failure_loki_hint(config, result, created_at),
    }
    print(
        json.dumps(
            {
                "event": "qwen_per_trial_benchmark_worker_failed",
                "run_id": config.run_id,
                "candidate_id": result.candidate_id,
                "trial_number": result.trial_number,
                "gpu_device": gpu_device,
                "classification": classification,
                "message": str(exc),
                "created_at": created_at,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    metrics = dict(result.metrics)
    metrics.update(
        {
            "per_trial.deployment_benchmark.ran": 1.0,
            "per_trial.deployment_benchmark.completed": 0.0,
            "per_trial.deployment_benchmark.failed": 1.0,
            "per_trial.deployment_benchmark.skipped": 0.0,
            "benchmark.started_at": now,
            "benchmark.finished_at": now,
            "benchmark.worker_failed": 1.0,
            "benchmark.worker_failure_abrupt_exit": 1.0 if classification == "worker_process_abrupt_exit" else 0.0,
        }
    )
    failure_modes = tuple([*result.failure_modes, f"per_trial_benchmark_worker_failed: {exc}"])
    mlflow_run_id = _log_trial_to_mlflow(
        config,
        result.candidate_id,
        result.params,
        metrics,
        result.artifact_uri,
        failure_modes,
        mlflow_run_id=result.mlflow_run_id,
        architecture=_architecture_from_result(result),
        trial_number=result.trial_number,
        benchmark_gpu_device=gpu_device,
        failure_details=details,
    )
    return replace(
        result,
        state="FAIL",
        benchmark_score=0.0,
        latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
        benchmark_gpu_device=gpu_device,
        benchmark_started_at=metrics["benchmark.started_at"],
        benchmark_finished_at=metrics["benchmark.finished_at"],
        materialized=True,
        mlflow_run_id=mlflow_run_id or result.mlflow_run_id,
        metrics=metrics,
        failure_modes=failure_modes,
        failure_details=details,
    )


def _materialization_worker_failure_result(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    worker_index: int,
    exc: Exception,
    worker_log_path: Path,
    batch: Sequence[tuple[int, QwenMultiObjectiveTrialResult, bool]],
    failure_metadata: Mapping[str, object] | None = None,
) -> QwenMultiObjectiveTrialResult:
    now = time.time()
    classification = _classify_benchmark_worker_failure(exc)
    failure_metadata = dict(failure_metadata or {})
    created_at = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
    details: dict[str, object] = {
        "schema_version": "qwen-materialization-worker-failure-v1",
        "run_id": config.run_id,
        "classification": classification,
        "category": "materialization_worker",
        "stage": "finalist_materialization",
        "candidate_id": result.candidate_id,
        "trial_number": result.trial_number,
        "worker_index": worker_index,
        "kd_gpu_devices": list(config.kd_gpu_devices),
        "exception_type": type(exc).__name__,
        "message": str(exc),
        "exit_code": failure_metadata.get("exit_code"),
        "signal": failure_metadata.get("signal"),
        "created_at": created_at,
        "loki_hint": _benchmark_worker_failure_loki_hint(config, result, created_at),
        "worker_log_path": str(worker_log_path),
        "batch": [
            {
                "candidate_id": batch_result.candidate_id,
                "trial_number": batch_result.trial_number,
                "retain_artifact": retain_artifact,
            }
            for _, batch_result, retain_artifact in batch
        ],
    }
    print(
        json.dumps(
            {
                "event": "qwen_materialization_worker_failed",
                "run_id": config.run_id,
                "candidate_id": result.candidate_id,
                "trial_number": result.trial_number,
                "worker_index": worker_index,
                "classification": classification,
                "message": str(exc),
                "created_at": created_at,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    metrics = dict(result.metrics)
    metrics.update(
        {
            "materialization.finalist_retained": 0.0,
            "materialization.retained_artifact": 0.0,
            "materialization.started_at": now,
            "materialization.finished_at": now,
            "materialization.worker_failed": 1.0,
            "materialization.worker_failure_abrupt_exit": 1.0
            if classification == "worker_process_abrupt_exit"
            else 0.0,
            "materialization.worker_index": float(worker_index),
            "materialization.worker_count": float(failure_metadata.get("worker_count") or 0.0),
            "materialization.kd_gpu_device_count": float(len(config.kd_gpu_devices)),
        }
    )
    failure_modes = tuple([*result.failure_modes, f"materialization_worker_failed: {exc}"])
    mlflow_run_id = _log_trial_to_mlflow(
        config,
        result.candidate_id,
        result.params,
        metrics,
        None,
        failure_modes,
        mlflow_run_id=result.mlflow_run_id,
        architecture=_architecture_from_result(result),
        trial_number=result.trial_number,
        benchmark_gpu_device=result.benchmark_gpu_device,
        failure_details=details,
    )
    return replace(
        result,
        state="FAIL",
        benchmark_score=0.0,
        latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
        materialized=False,
        artifact_uri=None,
        mlflow_run_id=mlflow_run_id or result.mlflow_run_id,
        metrics=metrics,
        failure_modes=failure_modes,
        failure_details=details,
    )


def _benchmark_worker_log_path(config: QwenMultiObjectiveConfig, gpu_device: str) -> Path:
    token = _safe_evidence_token(gpu_device)
    return config.output_dir / "benchmark-worker-evidence" / f"worker-gpu-{token}.jsonl"


def _materialization_worker_log_path(config: QwenMultiObjectiveConfig, worker_index: int) -> Path:
    token = _safe_evidence_token(str(worker_index))
    return config.output_dir / "materialization-worker-evidence" / f"worker-{token}.jsonl"


def _finalist_failure_details(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    *,
    stage: str,
    exc: Exception,
    artifact_uri: str | None,
    benchmark_gpu_device: str | None,
    materialization_dir: Path,
) -> dict[str, object]:
    created_at = datetime.now(timezone.utc).isoformat()
    classification, category = _classify_trial_failure(str(exc), stage=_finalist_failure_classification_stage(stage))
    return {
        "schema_version": "qwen-finalist-failure-v1",
        "run_id": config.run_id,
        "classification": classification,
        "category": category,
        "stage": stage,
        "candidate_id": result.candidate_id,
        "trial_number": result.trial_number,
        "state": "FAIL",
        "artifact_uri": artifact_uri or "",
        "materialization_path": str(materialization_dir),
        "search_gpu_device": result.search_gpu_device or "",
        "search_worker_index": result.search_worker_index,
        "benchmark_gpu_device": benchmark_gpu_device or result.benchmark_gpu_device or "",
        "worker_id": f"benchmark-gpu-{benchmark_gpu_device}" if benchmark_gpu_device else "",
        "exception_type": type(exc).__name__,
        "exception_message": str(exc),
        "traceback": traceback.format_exc()[-4000:],
        "created_at": created_at,
        "loki_hint": _benchmark_worker_failure_loki_hint(config, result, created_at),
    }


def _finalist_failure_classification_stage(stage: str) -> str:
    normalized = stage.lower()
    if "tinybench" in normalized:
        return "tinybenchmarks"
    if "benchmark" in normalized:
        return "benchmark"
    if "kd" in normalized:
        return "kd"
    return "materialization"


def _append_benchmark_worker_event(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"created_at": datetime.now(timezone.utc).isoformat(), **dict(payload)}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def _append_materialization_worker_event(path: Path, payload: Mapping[str, object]) -> None:
    _append_benchmark_worker_event(path, payload)


def _classify_benchmark_worker_failure(exc: Exception) -> str:
    message = str(exc).lower()
    if "terminated abruptly" in message or "process pool" in message or "signal:" in message:
        return "worker_process_abrupt_exit"
    if "exit_code:" in message:
        return "worker_process_nonzero_exit"
    if "result_read_failed" in message or "result_missing" in message:
        return "worker_result_read_failed"
    return "worker_exception"


def _benchmark_worker_failure_loki_hint(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    created_at: str,
) -> dict[str, str]:
    namespace = os.environ.get("POD_NAMESPACE", "slm-training")
    pod = os.environ.get("HOSTNAME", "")
    job = os.environ.get("JOB_NAME", config.run_id)
    base_selector = f'{{namespace="{namespace}"'
    if pod:
        base_selector += f', pod="{pod}"'
    elif job:
        base_selector += f', job_name="{job}"'
    base_selector += "}"
    query = f'{base_selector} |= "{config.run_id}" |= "{result.candidate_id}"'
    return {
        "namespace": namespace,
        "job": job,
        "pod": pod,
        "run_id": config.run_id,
        "candidate_id": result.candidate_id,
        "trial_number": str(result.trial_number),
        "created_at": created_at,
        "query": query,
    }


def _safe_evidence_token(value: object) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-")
    return token or "unknown"


def _maybe_materialize_checkpoint(
    config: QwenMultiObjectiveConfig,
    trial_results: list[QwenMultiObjectiveTrialResult],
    checkpoint_state: _CheckpointState,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
    start_monotonic: float,
    baseline_metrics: Mapping[str, float],
) -> None:
    trigger = _checkpoint_trigger(config, trial_results, checkpoint_state)
    if trigger is None:
        return
    checkpoint_id = f"checkpoint-{len(checkpoint_state.records) + 1:04d}"
    _emit_optimizer_stage(
        "checkpoint_materialization",
        "start",
        config,
        checkpoint_id=checkpoint_id,
        trigger=trigger.label,
        trigger_type=trigger.trigger_type,
        interval_boundary=trigger.interval_boundary,
        target_trial_number=trigger.target_trial_number,
        trial_count=len(trial_results),
        completed_trial_count=_completed_trial_count(trial_results),
    )
    ranked = _checkpoint_selection_for_trigger(trial_results, config, trigger)
    selected_trials: list[Mapping[str, object]] = []
    skipped_trials = _checkpoint_skips_for_trigger(trial_results, trigger)
    for rank, trial in enumerate(ranked[: config.checkpoint_top_k], start=1):
        materialized = _materialize_lean_calibration_candidate(
            config,
            replace(trial, finalist_candidate=False),
            tinybenchmarks_runner,
            retain_artifact=True,
            stage=checkpoint_id,
            checkpoint_rank=rank,
            checkpoint_trial_count=_completed_trial_count(trial_results),
            baseline_metrics=baseline_metrics,
            skip_tinybenchmarks=not config.checkpoint_tinybenchmarks_enabled,
        )
        checkpoint_artifact_uri = materialized.artifact_uri
        checkpoint_metrics = {key: value for key, value in materialized.metrics.items() if key.startswith("checkpoint.")}
        updated_trial = replace(
            trial,
            mlflow_run_id=materialized.mlflow_run_id or trial.mlflow_run_id,
            metrics={**trial.metrics, **checkpoint_metrics},
        )
        _replace_trial_result(trial_results, updated_trial)
        selected_trials.append(
            {
                "rank": rank,
                "trial_number": updated_trial.trial_number,
                "candidate_id": updated_trial.candidate_id,
                "artifact_uri": checkpoint_artifact_uri,
                "recipe": dict(updated_trial.recipe),
                "metrics": {
                    key: value
                    for key, value in materialized.metrics.items()
                    if key.startswith("checkpoint.")
                },
                "failure_modes": list(materialized.failure_modes),
            }
        )
    record = QwenCheckpointMaterializationRecord(
        checkpoint_id=checkpoint_id,
        trigger=trigger.label,
        trigger_type=trigger.trigger_type,
        interval_boundary=trigger.interval_boundary,
        target_trial_number=trigger.target_trial_number,
        completed_trial_count=_completed_trial_count(trial_results),
        wall_clock_seconds=round(time.monotonic() - start_monotonic, 6),
        retained=True,
        selected_trials=tuple(selected_trials),
        skipped_trials=tuple(skipped_trials),
    )
    checkpoint_state.records.append(record)
    checkpoint_state.last_trial_count = record.completed_trial_count
    if trigger.interval_boundary is not None:
        checkpoint_state.last_trial_interval_boundary = trigger.interval_boundary
    checkpoint_state.last_monotonic = time.monotonic()
    _prune_checkpoint_materializations(config.output_dir, checkpoint_state, config.checkpoint_retention_limit)
    _write_checkpoint_report(config.output_dir, checkpoint_state.records)
    _emit_optimizer_stage(
        "checkpoint_materialization",
        "complete",
        config,
        checkpoint_id=checkpoint_id,
        trigger=trigger.label,
        trigger_type=trigger.trigger_type,
        interval_boundary=trigger.interval_boundary,
        target_trial_number=trigger.target_trial_number,
        selected_count=len(selected_trials),
        skipped_count=len(skipped_trials),
    )


def _checkpoint_trigger(
    config: QwenMultiObjectiveConfig,
    trial_results: Sequence[QwenMultiObjectiveTrialResult],
    checkpoint_state: _CheckpointState,
) -> _CheckpointTrigger | None:
    if (
        not config.checkpoint_materialization_enabled
        or config.materialization_policy != MATERIALIZATION_POLICY_LEAN
        or config.checkpoint_top_k <= 0
    ):
        return None
    if not trial_results:
        return None
    latest_trial_number = trial_results[-1].trial_number
    completed_count = _completed_trial_count(trial_results)
    if completed_count == 0:
        return None
    if (
        config.checkpoint_interval_trials > 0
        and config.checkpoint_selection_mode == CHECKPOINT_SELECTION_INTERVAL_ALIGNED
        and latest_trial_number > 0
        and latest_trial_number % config.checkpoint_interval_trials == 0
        and latest_trial_number != checkpoint_state.last_trial_interval_boundary
    ):
        target_trial_number = (
            latest_trial_number
            if config.checkpoint_selection_mode == CHECKPOINT_SELECTION_INTERVAL_ALIGNED
            else None
        )
        return _CheckpointTrigger(
            label=f"trials:{config.checkpoint_interval_trials}",
            trigger_type="trials",
            interval_boundary=latest_trial_number,
            target_trial_number=target_trial_number,
        )
    if (
        config.checkpoint_interval_trials > 0
        and config.checkpoint_selection_mode == CHECKPOINT_SELECTION_BEST_SO_FAR
        and completed_count - checkpoint_state.last_trial_count >= config.checkpoint_interval_trials
    ):
        return _CheckpointTrigger(
            label=f"trials:{config.checkpoint_interval_trials}",
            trigger_type="trials",
            interval_boundary=completed_count,
        )
    if config.checkpoint_interval_seconds > 0 and time.monotonic() - checkpoint_state.last_monotonic >= config.checkpoint_interval_seconds:
        return _CheckpointTrigger(
            label=f"seconds:{config.checkpoint_interval_seconds:g}",
            trigger_type="seconds",
        )
    return None


def _completed_trial_count(trial_results: Sequence[QwenMultiObjectiveTrialResult]) -> int:
    return len([trial for trial in trial_results if trial.state == "COMPLETE"])


def _rank_current_trials_for_checkpoint(
    trial_results: Sequence[QwenMultiObjectiveTrialResult],
    top_k: int,
) -> tuple[QwenMultiObjectiveTrialResult, ...]:
    pareto_front = _compute_pareto_front(trial_results)
    pareto_numbers = {point.trial_number for point in pareto_front}
    finalist_numbers = _select_finalist_trial_numbers(trial_results, pareto_numbers, max(0, top_k - len(pareto_numbers)))
    return tuple(trial for trial in _rank_trials(trial_results, pareto_numbers, finalist_numbers) if trial.state == "COMPLETE")


def _checkpoint_selection_for_trigger(
    trial_results: Sequence[QwenMultiObjectiveTrialResult],
    config: QwenMultiObjectiveConfig,
    trigger: _CheckpointTrigger,
) -> tuple[QwenMultiObjectiveTrialResult, ...]:
    if trigger.trigger_type != "trials" or config.checkpoint_selection_mode == CHECKPOINT_SELECTION_BEST_SO_FAR:
        return _rank_current_trials_for_checkpoint(trial_results, config.checkpoint_top_k)
    target = _trial_result_by_number(trial_results, trigger.target_trial_number)
    if target is None or target.state != "COMPLETE":
        return ()
    return (target,)


def _checkpoint_skips_for_trigger(
    trial_results: Sequence[QwenMultiObjectiveTrialResult],
    trigger: _CheckpointTrigger,
) -> tuple[Mapping[str, object], ...]:
    if trigger.trigger_type != "trials" or trigger.target_trial_number is None:
        return ()
    target = _trial_result_by_number(trial_results, trigger.target_trial_number)
    if target is None:
        return (
            {
                "trial_number": trigger.target_trial_number,
                "reason": "interval_trial_not_found",
            },
        )
    if target.state == "COMPLETE":
        return ()
    return (
        {
            "trial_number": target.trial_number,
            "candidate_id": target.candidate_id,
            "state": target.state,
            "reason": "interval_trial_not_accepted",
            "failure_modes": list(target.failure_modes),
        },
    )


def _trial_result_by_number(
    trial_results: Sequence[QwenMultiObjectiveTrialResult],
    trial_number: int | None,
) -> QwenMultiObjectiveTrialResult | None:
    if trial_number is None:
        return None
    for trial in trial_results:
        if trial.trial_number == trial_number:
            return trial
    return None


def _replace_trial_result(
    trial_results: list[QwenMultiObjectiveTrialResult],
    updated: QwenMultiObjectiveTrialResult,
) -> None:
    for index, trial in enumerate(trial_results):
        if trial.trial_number == updated.trial_number:
            trial_results[index] = updated
            return
    trial_results.append(updated)


def _write_checkpoint_report(output_dir: Path, records: Sequence[QwenCheckpointMaterializationRecord]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qwen-checkpoint-materialization-report.json").write_text(
        json.dumps(
            {
                "schema_version": "qwen-checkpoint-materialization-report-v1",
                "checkpoint_count": len(records),
                "checkpoints": [record.to_dict() for record in records],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _prune_checkpoint_materializations(
    output_dir: Path,
    checkpoint_state: _CheckpointState,
    retention_limit: int,
) -> None:
    records = checkpoint_state.records
    if not records:
        return
    retain_ids = {record.checkpoint_id for record in records[-max(0, retention_limit):]} if retention_limit else set()
    for index, record in enumerate(tuple(records)):
        if record.checkpoint_id in retain_ids:
            continue
        for selected in record.selected_trials:
            trial_number = selected.get("trial_number")
            if trial_number is None:
                continue
            trial_root = output_dir / f"trial-{int(trial_number):04d}"
            for suffix in ("materialization", "tinybenchmarks", "benchmark"):
                shutil.rmtree(trial_root / f"{record.checkpoint_id}-{suffix}", ignore_errors=True)
        records[index] = replace(record, retained=False)


def _materialize_lean_calibration_candidate(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
    *,
    retain_artifact: bool,
    baseline_metrics: Mapping[str, float],
    stage: str | None = None,
    checkpoint_rank: int | None = None,
    checkpoint_trial_count: int | None = None,
    benchmark_gpu_device: str | None = None,
    skip_tinybenchmarks: bool = False,
    skip_benchmark: bool = False,
    source_output_dir: Path | None = None,
) -> QwenMultiObjectiveTrialResult:
    trial_root = config.output_dir / f"trial-{result.trial_number:04d}"
    quality_dir = (
        _prepare_replay_quality_dir(config, result, source_output_dir)
        if source_output_dir is not None
        else trial_root / "quality"
    )
    stage_name = stage or ("finalist" if retain_artifact else "calibration")
    materialization_dir = trial_root / f"{stage_name}-materialization"
    artifact_uri: str | None = None
    metrics = dict(result.metrics)
    failure_modes = list(result.failure_modes)
    benchmark_started_at = time.time()
    failure_stage = f"{stage_name}_materialization"
    try:
        _ensure_min_free_disk(config.output_dir, config.min_free_disk_gb)
        _ensure_quality_report_width_group_map(config, quality_dir)
        materialization_report = materialize_qwen_candidates(
            QwenCandidateMaterializationConfig(
                run_id=f"{config.run_id}-{result.candidate_id}-{stage_name}",
                quality_report_path=quality_dir / "qwen-quality-search-report.json",
                output_dir=materialization_dir,
                model_id=config.model_id,
                local_files_only=config.local_files_only,
                artifact_root=config.artifact_root,
                experiment_name=config.mlflow_experiment_name,
                mlflow_tracking_uri=config.mlflow_tracking_uri,
                mlflow_experiment_name=config.mlflow_experiment_name,
                mlflow_logging_mode=MLFLOW_LOGGING_CALLER_OWNED,
                allow_width_dense_fallback=config.allow_width_dense_fallback,
            )
        )
        if materialization_report.materialized_count == 0:
            reasons = ",".join(str(item.get("reason", "unknown")) for item in materialization_report.skipped_candidates)
            raise RuntimeError(f"finalist_materialization_failed: {reasons}")
        materialization_report_path = materialization_dir / "qwen-candidate-materialization-report.json"
        _ensure_materialization_report_file(materialization_report_path, materialization_report)
        candidate_manifest = materialization_report.candidates[0]
        artifact_uri = candidate_manifest.artifact_uri
        if retain_artifact and stage_name == "finalist" and tinybenchmarks_runner is run_tinybenchmarks:
            failure_stage = f"{stage_name}_kd"
            metrics.update(_run_candidate_kd(config, candidate_manifest.candidate_dir, result))
        metrics.update(_candidate_materialization_metrics(candidate_manifest))
        metrics.update(
            {
                "materialization.finalist_retained": 1.0 if retain_artifact else 0.0,
                "materialization.retained_artifact": 1.0 if retain_artifact else 0.0,
                "latency.calibration_sample": 1.0,
            }
        )
        if checkpoint_rank is not None:
            metrics.update(
                {
                    "checkpoint.materialized": 1.0,
                    "checkpoint.rank": float(checkpoint_rank),
                    "checkpoint.completed_trial_count": float(checkpoint_trial_count or 0),
                    "checkpoint.retained": 1.0,
                    "checkpoint.tinybenchmarks_enabled": 0.0 if skip_tinybenchmarks else 1.0,
                    "checkpoint.tinybenchmarks_skipped": 1.0 if skip_tinybenchmarks else 0.0,
                }
            )
        metrics = _metrics_with_baseline_deltas(metrics, baseline_metrics)
        materialized_result = replace(
            result,
            materialized=True,
            artifact_uri=artifact_uri,
            metrics=metrics,
        )
        if skip_benchmark:
            return materialized_result
        return _benchmark_materialized_lean_calibration_candidate(
            config,
            materialized_result,
            tinybenchmarks_runner,
            retain_artifact=retain_artifact,
            baseline_metrics=baseline_metrics,
            stage=stage,
            checkpoint_rank=checkpoint_rank,
            checkpoint_trial_count=checkpoint_trial_count,
            benchmark_gpu_device=benchmark_gpu_device,
            skip_tinybenchmarks=skip_tinybenchmarks,
        )
    except Exception as exc:
        failure_modes.append(str(exc))
        metrics.update(
            {
                "materialization.finalist_retained": 0.0,
                "materialization.retained_artifact": 0.0,
                "latency.calibration_sample": 1.0,
                "benchmark.started_at": benchmark_started_at,
                "benchmark.finished_at": time.time(),
            }
        )
        if checkpoint_rank is not None:
            metrics.update(
                {
                    "checkpoint.materialized": 0.0,
                    "checkpoint.rank": float(checkpoint_rank),
                    "checkpoint.completed_trial_count": float(checkpoint_trial_count or 0),
                    "checkpoint.retained": 0.0,
                    "checkpoint.tinybenchmarks_enabled": 0.0 if skip_tinybenchmarks else 1.0,
                    "checkpoint.tinybenchmarks_ran": 0.0,
                    "checkpoint.tinybenchmarks_skipped": 1.0 if skip_tinybenchmarks else 0.0,
                }
            )
        metrics = _metrics_with_baseline_deltas(metrics, baseline_metrics)
        failure_details = _finalist_failure_details(
            config,
            result,
            stage=failure_stage,
            exc=exc,
            artifact_uri=artifact_uri if retain_artifact else None,
            benchmark_gpu_device=benchmark_gpu_device,
            materialization_dir=materialization_dir,
        )
        _emit_trial_failure_event(config, failure_details)
        metrics.update(_trial_failure_metrics(failure_details))
        if not retain_artifact:
            shutil.rmtree(materialization_dir, ignore_errors=True)
        mlflow_run_id = _log_trial_to_mlflow(
            config,
            result.candidate_id,
            result.params,
            metrics,
            artifact_uri if retain_artifact else None,
            tuple(failure_modes),
            mlflow_run_id=result.mlflow_run_id,
            architecture=_architecture_from_result(result),
            trial_number=result.trial_number,
            benchmark_gpu_device=benchmark_gpu_device,
            failure_details=failure_details,
        )
        return replace(
            result,
            state="FAIL",
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            benchmark_gpu_device=benchmark_gpu_device,
            benchmark_started_at=metrics["benchmark.started_at"],
            benchmark_finished_at=metrics["benchmark.finished_at"],
            materialized=retain_artifact and artifact_uri is not None,
            artifact_uri=artifact_uri if retain_artifact else None,
            mlflow_run_id=mlflow_run_id or result.mlflow_run_id,
            metrics=metrics,
            failure_modes=tuple(failure_modes),
            failure_details=failure_details,
        )


def _benchmark_materialized_lean_calibration_candidate(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
    *,
    retain_artifact: bool,
    baseline_metrics: Mapping[str, float],
    stage: str | None = None,
    checkpoint_rank: int | None = None,
    checkpoint_trial_count: int | None = None,
    benchmark_gpu_device: str | None = None,
    skip_tinybenchmarks: bool = False,
) -> QwenMultiObjectiveTrialResult:
    trial_root = config.output_dir / f"trial-{result.trial_number:04d}"
    stage_name = stage or ("finalist" if retain_artifact else "calibration")
    materialization_dir = trial_root / f"{stage_name}-materialization"
    tinybench_dir = trial_root / f"{stage_name}-tinybenchmarks"
    benchmark_dir = trial_root / f"{stage_name}-benchmark"
    materialization_report_path = materialization_dir / "qwen-candidate-materialization-report.json"
    artifact_uri = result.artifact_uri
    metrics = dict(result.metrics)
    failure_modes = list(result.failure_modes)
    benchmark_started_at = time.time()
    failure_stage = f"{stage_name}_manifest"
    try:
        candidate_manifest = _candidate_manifest_from_materialization_report(materialization_report_path)
        artifact_uri = artifact_uri or str(candidate_manifest.get("artifact_uri", ""))
        candidate_dir = Path(str(candidate_manifest["candidate_dir"]))
        kd_loss_curve = _read_candidate_kd_loss_curve(candidate_dir)

        effective_skip_tinybenchmarks = skip_tinybenchmarks

        if effective_skip_tinybenchmarks:
            tinybench_score = result.benchmark_score
            tinybench_ran = 0.0
            metrics["tinybenchmarks.skipped"] = 1.0
            metrics["tinybenchmarks.skipped_structural_manifest_loader"] = 0.0
        else:
            failure_stage = f"{stage_name}_tinybenchmarks"
            tinybench_report = tinybenchmarks_runner(
                TinyBenchmarksConfig(
                    run_id=f"{config.run_id}-{result.candidate_id}-{stage_name}",
                    model_path=str(candidate_dir),
                    output_dir=tinybench_dir,
                    tasks=config.tinybenchmarks_tasks,
                    device=config.device,
                    batch_size=config.tinybenchmarks_batch_size,
                    local_files_only=config.local_files_only,
                    limit=config.tinybenchmarks_limit,
                    generation_max_tokens=config.tinybenchmarks_generation_max_tokens,
                    torch_dtype=config.benchmark_torch_dtype,
                )
            )
            if tinybench_report.failure_modes:
                raise RuntimeError(";".join(tinybench_report.failure_modes))
            tinybench_score = tinybench_report.benchmark_score
            tinybench_ran = 1.0
            metrics.update(tinybench_report.mlflow_metrics())
            metrics["tinybenchmarks.skipped_structural_manifest_loader"] = 0.0

        failure_stage = f"{stage_name}_benchmark"
        benchmark = _benchmark_materialization_report(
            config,
            run_id=f"{config.run_id}-{result.candidate_id}-{stage_name}",
            materialization_report_path=materialization_report_path,
            output_dir=benchmark_dir,
        )
        metrics.update(_deployment_benchmark_metrics(benchmark))
        metrics.update(_candidate_materialization_metrics(candidate_manifest))
        metrics.update(
            {
                "objective.benchmark_score": tinybench_score,
                "objective.latency_p95_seconds": benchmark.latency_p95_seconds,
                "objective.latency_source.search_masked": 0.0,
                "objective.latency_source.deployment": 1.0,
                "quality.loss_regression": float(dict(benchmark.quality).get("loss_regression", metrics.get("quality.loss_regression", 0.0))),
                "materialization.finalist_retained": 1.0 if retain_artifact else 0.0,
                "materialization.retained_artifact": 1.0 if retain_artifact else 0.0,
                "latency.calibration_sample": 1.0,
                "benchmark.started_at": benchmark_started_at,
                "benchmark.finished_at": time.time(),
            }
        )
        if checkpoint_rank is not None:
            metrics.update(
                {
                    "checkpoint.materialized": 1.0,
                    "checkpoint.rank": float(checkpoint_rank),
                    "checkpoint.completed_trial_count": float(checkpoint_trial_count or 0),
                    "checkpoint.retained": 1.0,
                    "checkpoint.tinybenchmarks_enabled": 0.0 if skip_tinybenchmarks else 1.0,
                    "checkpoint.tinybenchmarks_ran": tinybench_ran,
                    "checkpoint.tinybenchmarks_skipped": 1.0 if effective_skip_tinybenchmarks else 0.0,
                }
            )
        metrics = _metrics_with_baseline_deltas(metrics, baseline_metrics)
        if not retain_artifact:
            artifact_uri = None
            _cleanup_materialized_lean_candidate(config, result, retain_artifact=retain_artifact, stage=stage)
        benchmarked_result = _with_objective_scores(
            config,
            replace(
                result,
                benchmark_score=tinybench_score,
                latency_p95_seconds=benchmark.latency_p95_seconds,
                benchmark_gpu_device=benchmark_gpu_device,
                benchmark_started_at=metrics["benchmark.started_at"],
                benchmark_finished_at=metrics["benchmark.finished_at"],
                materialized=retain_artifact,
                artifact_uri=artifact_uri,
                metrics=metrics,
                benchmark_contract=dict(getattr(benchmark, "benchmark_contract", {}) or {}),
            ),
            baseline_metrics,
        )
        mlflow_run_id = _log_trial_to_mlflow(
            config,
            benchmarked_result.candidate_id,
            benchmarked_result.params,
            benchmarked_result.metrics,
            artifact_uri,
            tuple(failure_modes),
            mlflow_run_id=result.mlflow_run_id,
            artifact_paths=(candidate_dir,) if retain_artifact else (),
            architecture=_architecture_from_result(benchmarked_result),
            trial_number=benchmarked_result.trial_number,
            benchmark_gpu_device=benchmark_gpu_device,
            kd_loss_curve=kd_loss_curve,
        )
        benchmarked_result = replace(
            benchmarked_result,
            mlflow_run_id=mlflow_run_id or result.mlflow_run_id,
        )
        _log_objective_scores_to_mlflow(config, benchmarked_result)
        return benchmarked_result
    except Exception as exc:
        failure_modes.append(str(exc))
        metrics.update(
            {
                "materialization.finalist_retained": 0.0,
                "materialization.retained_artifact": 0.0,
                "latency.calibration_sample": 1.0,
                "benchmark.started_at": benchmark_started_at,
                "benchmark.finished_at": time.time(),
            }
        )
        if checkpoint_rank is not None:
            metrics.update(
                {
                    "checkpoint.materialized": 0.0,
                    "checkpoint.rank": float(checkpoint_rank),
                    "checkpoint.completed_trial_count": float(checkpoint_trial_count or 0),
                    "checkpoint.retained": 0.0,
                    "checkpoint.tinybenchmarks_enabled": 0.0 if skip_tinybenchmarks else 1.0,
                    "checkpoint.tinybenchmarks_ran": 0.0,
                    "checkpoint.tinybenchmarks_skipped": 1.0 if skip_tinybenchmarks else 0.0,
                }
            )
        metrics = _metrics_with_baseline_deltas(metrics, baseline_metrics)
        failure_details = _finalist_failure_details(
            config,
            result,
            stage=failure_stage,
            exc=exc,
            artifact_uri=artifact_uri if retain_artifact else None,
            benchmark_gpu_device=benchmark_gpu_device,
            materialization_dir=materialization_dir,
        )
        _emit_trial_failure_event(config, failure_details)
        metrics.update(_trial_failure_metrics(failure_details))
        if not retain_artifact:
            _cleanup_materialized_lean_candidate(config, result, retain_artifact=retain_artifact, stage=stage)
        mlflow_run_id = _log_trial_to_mlflow(
            config,
            result.candidate_id,
            result.params,
            metrics,
            artifact_uri if retain_artifact else None,
            tuple(failure_modes),
            mlflow_run_id=result.mlflow_run_id,
            architecture=_architecture_from_result(result),
            trial_number=result.trial_number,
            benchmark_gpu_device=benchmark_gpu_device,
            failure_details=failure_details,
        )
        return replace(
            result,
            state="FAIL",
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            benchmark_gpu_device=benchmark_gpu_device,
            benchmark_started_at=metrics["benchmark.started_at"],
            benchmark_finished_at=metrics["benchmark.finished_at"],
            materialized=retain_artifact and artifact_uri is not None,
            artifact_uri=artifact_uri if retain_artifact else None,
            mlflow_run_id=mlflow_run_id or result.mlflow_run_id,
            metrics=metrics,
            failure_modes=tuple(failure_modes),
            failure_details=failure_details,
        )


def _benchmark_deferred_per_trial_candidate(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    *,
    baseline_metrics: Mapping[str, float],
    benchmark_gpu_device: str | None = None,
) -> QwenMultiObjectiveTrialResult:
    trial_root = config.output_dir / f"trial-{result.trial_number:04d}"
    materialization_dir = trial_root / "materialization"
    materialization_report_path = materialization_dir / "qwen-candidate-materialization-report.json"
    benchmark_dir = trial_root / "deferred-benchmark"
    metrics = dict(result.metrics)
    failure_modes = list(result.failure_modes)
    benchmark_started_at = time.time()
    artifact_uri = result.artifact_uri
    try:
        candidate_manifest = _candidate_manifest_from_materialization_report(materialization_report_path)
        artifact_uri = artifact_uri or str(candidate_manifest.get("artifact_uri", ""))
        candidate_dir = Path(str(candidate_manifest["candidate_dir"]))
        kd_loss_curve = _read_candidate_kd_loss_curve(candidate_dir)

        metrics["per_trial.deployment_benchmark.ran"] = 1.0
        metrics["per_trial.deployment_benchmark.failed"] = 1.0
        metrics["per_trial.deployment_benchmark.skipped"] = 0.0
        metrics.update(_benchmark_isolation_metrics(config, trial_number=result.trial_number))
        benchmark = _benchmark_materialization_report(
            config,
            run_id=f"{config.run_id}-{result.candidate_id}-deferred",
            materialization_report_path=materialization_report_path,
            output_dir=benchmark_dir,
        )
        metrics.update(_deployment_benchmark_metrics(benchmark))
        metrics.update(_candidate_materialization_metrics(candidate_manifest))
        metrics.update(
            {
                "per_trial.deployment_benchmark.completed": 1.0,
                "per_trial.deployment_benchmark.failed": 0.0,
                "per_trial.deployment_benchmark.skipped": 0.0,
                "objective.benchmark_score": result.benchmark_score,
                "objective.latency_p95_seconds": benchmark.latency_p95_seconds,
                "objective.latency_source.search_masked": 0.0,
                "objective.latency_source.placeholder": 0.0,
                "objective.latency_source.materialized_probe": 0.0,
                "objective.latency_source.deployment": 1.0,
                "materialization.skipped_per_trial": 0.0,
                "materialization.retained_artifact": 1.0,
                "benchmark.started_at": benchmark_started_at,
                "benchmark.finished_at": time.time(),
            }
        )
        metrics = _metrics_with_single_latency_calibration(metrics, benchmark.latency_p95_seconds)
        metrics = _metrics_with_baseline_deltas(metrics, baseline_metrics)
        benchmarked_result = _with_objective_scores(
            config,
            replace(
                result,
                latency_p95_seconds=benchmark.latency_p95_seconds,
                benchmark_gpu_device=benchmark_gpu_device,
                benchmark_started_at=metrics["benchmark.started_at"],
                benchmark_finished_at=metrics["benchmark.finished_at"],
                benchmark_isolation_mode=config.benchmark_isolation_mode,
                benchmark_isolation_applied=metrics.get("benchmark.isolation.applied") == 1.0,
                materialized=True,
                artifact_uri=artifact_uri,
                metrics=metrics,
                benchmark_contract=dict(getattr(benchmark, "benchmark_contract", {}) or {}),
            ),
            baseline_metrics,
        )
        mlflow_run_id = _log_trial_to_mlflow(
            config,
            benchmarked_result.candidate_id,
            benchmarked_result.params,
            benchmarked_result.metrics,
            artifact_uri,
            tuple(failure_modes),
            mlflow_run_id=result.mlflow_run_id,
            artifact_paths=(candidate_dir,),
            architecture=_architecture_from_result(benchmarked_result),
            trial_number=benchmarked_result.trial_number,
            benchmark_gpu_device=benchmark_gpu_device,
            kd_loss_curve=kd_loss_curve,
        )
        benchmarked_result = replace(benchmarked_result, mlflow_run_id=mlflow_run_id or result.mlflow_run_id)
        _log_objective_scores_to_mlflow(config, benchmarked_result)
        return benchmarked_result
    except Exception as exc:
        failure_modes.append(str(exc))
        metrics.update(
            {
                "per_trial.deployment_benchmark.ran": 1.0,
                "per_trial.deployment_benchmark.completed": 0.0,
                "per_trial.deployment_benchmark.failed": 1.0,
                "per_trial.deployment_benchmark.skipped": 0.0,
                "objective.benchmark_score": 0.0,
                "objective.latency_p95_seconds": FAILED_TRIAL_LATENCY_P95_SECONDS,
                "benchmark.started_at": benchmark_started_at,
                "benchmark.finished_at": time.time(),
            }
        )
        metrics = _metrics_with_baseline_deltas(metrics, baseline_metrics)
        failure_details = _finalist_failure_details(
            config,
            result,
            stage="deferred_per_trial_benchmark",
            exc=exc,
            artifact_uri=artifact_uri,
            benchmark_gpu_device=benchmark_gpu_device,
            materialization_dir=materialization_dir,
        )
        _emit_trial_failure_event(config, failure_details)
        metrics.update(_trial_failure_metrics(failure_details))
        mlflow_run_id = _log_trial_to_mlflow(
            config,
            result.candidate_id,
            result.params,
            metrics,
            artifact_uri,
            tuple(failure_modes),
            mlflow_run_id=result.mlflow_run_id,
            architecture=_architecture_from_result(result),
            trial_number=result.trial_number,
            benchmark_gpu_device=benchmark_gpu_device,
            failure_details=failure_details,
        )
        return replace(
            result,
            state="FAIL",
            benchmark_score=0.0,
            latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
            objective_quality_score=0.0,
            objective_latency_score=FAILED_TRIAL_LATENCY_P95_SECONDS,
            objective_quality_retention=0.0,
            objective_quality_saturated=False,
            benchmark_gpu_device=benchmark_gpu_device,
            benchmark_started_at=metrics["benchmark.started_at"],
            benchmark_finished_at=metrics["benchmark.finished_at"],
            materialized=True,
            artifact_uri=artifact_uri,
            mlflow_run_id=mlflow_run_id or result.mlflow_run_id,
            metrics=metrics,
            failure_modes=tuple(failure_modes),
            failure_details=failure_details,
        )


def _run_candidate_kd(
    config: QwenMultiObjectiveConfig,
    candidate_dir: Path,
    result: QwenMultiObjectiveTrialResult,
) -> dict[str, float]:
    if config.kd_mode == KD_MODE_DISABLED:
        return {"kd.enabled": 0.0, "kd.mode.disabled": 1.0}
    if config.kd_mode == KD_MODE_PRIMITIVE:
        return _run_primitive_kd(config, result)
    return _run_qwen_teacher_student_kd(config, candidate_dir, result)


def _run_qwen_teacher_student_kd(
    config: QwenMultiObjectiveConfig,
    candidate_dir: Path,
    result: QwenMultiObjectiveTrialResult,
) -> dict[str, float]:
    started_at = time.time()
    start = time.monotonic()
    torch, tokenizer_cls, model_cls = _require_hf_runtime()
    teacher_device, student_device = _resolve_kd_devices(torch, config)
    same_device = teacher_device == student_device
    dtype = _resolve_kd_torch_dtype(torch, config.kd_torch_dtype, student_device)
    peer_access = _cuda_peer_access_available(torch, teacher_device, student_device)
    _validate_kd_memory_mode(torch, config, teacher_device, student_device)
    tokenizer = tokenizer_cls.from_pretrained(candidate_dir, local_files_only=True)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {"torch_dtype": dtype} if dtype is not None else {}
    teacher = model_cls.from_pretrained(config.model_id, local_files_only=config.local_files_only, **model_kwargs)
    student = load_materialized_qwen_candidate_model(
        candidate_dir,
        model_cls=model_cls,
        local_files_only=True,
        model_kwargs=model_kwargs,
    )
    teacher.to(teacher_device)
    student.to(student_device)
    teacher.eval()
    student.train()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    if not config.kd_prompts:
        raise ValueError("kd prompts cannot be empty; configure prompt_source prompt splits before KD")
    encoded = tokenizer(tuple(config.kd_prompts), return_tensors="pt", padding=True)
    teacher_encoded = _move_batch_to_device(encoded, teacher_device)
    student_encoded = _move_batch_to_device(encoded, student_device)
    parameters = [parameter for parameter in student.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("qwen_kd_no_trainable_student_parameters")
    optimizer = _build_kd_optimizer(torch, parameters, config.kd_optimizer)
    temperature = 2.0
    loss_initial: float | None = None
    loss_final = 0.0
    loss_curve: list[float] = []
    transfer_latencies: list[float] = []
    transfer_bytes = 0
    teacher_memory_peak = 0
    student_memory_peak = 0
    for _ in range(config.kd_epochs):
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            teacher_logits = teacher(**teacher_encoded).logits[:, :-1, :]
        teacher_logits, transfer_latency = _move_teacher_logits_to_student_device(
            torch, teacher_logits, teacher_device, student_device
        )
        if transfer_latency is not None:
            transfer_latencies.append(transfer_latency)
            transfer_bytes += int(teacher_logits.numel() * teacher_logits.element_size())
        student_logits = student(**student_encoded).logits[:, :-1, :]
        mask = student_encoded.get("attention_mask")
        token_mask = mask[:, 1:].to(student_logits.device).bool() if mask is not None else None
        teacher_logits, student_logits, token_mask = _align_qwen_kd_logits_and_mask(
            teacher_logits,
            student_logits,
            token_mask,
        )
        log_student = torch.nn.functional.log_softmax(student_logits / temperature, dim=-1)
        teacher_probs = torch.nn.functional.softmax(teacher_logits / temperature, dim=-1)
        per_token = torch.nn.functional.kl_div(log_student, teacher_probs, reduction="none").sum(dim=-1)
        if token_mask is not None:
            denominator = token_mask.sum().clamp_min(1)
            loss = (per_token * token_mask).sum() / denominator
        else:
            loss = per_token.mean()
        loss = loss * (temperature**2)
        loss.backward()
        optimizer.step()
        loss_final = float(loss.detach().cpu().item())
        loss_curve.append(loss_final)
        if loss_initial is None:
            loss_initial = loss_final
        teacher_memory_peak = max(teacher_memory_peak, _cuda_peak_memory_allocated(torch, teacher_device))
        student_memory_peak = max(student_memory_peak, _cuda_peak_memory_allocated(torch, student_device))
    student.eval()
    student.save_pretrained(candidate_dir)
    transfer_p50 = _percentile(transfer_latencies, 50) if transfer_latencies else 0.0
    transfer_p95 = _percentile(transfer_latencies, 95) if transfer_latencies else 0.0
    transfer_max = max(transfer_latencies) if transfer_latencies else 0.0
    loss_initial_value = float(loss_initial if loss_initial is not None else loss_final)
    loss_delta = loss_final - loss_initial_value
    kd_completed = float(len(loss_curve))
    finished_at = time.time()
    kd_stage_duration = round(time.monotonic() - start, 6)
    kd_epoch_total = float(config.kd_epochs)
    kd_progress_percent = round(kd_completed / kd_epoch_total * 100.0, 6) if kd_epoch_total > 0 else 0.0
    kd_stage_duration_p95 = float(kd_stage_duration)
    final_student_memory_mb = float(student_memory_peak) / 1024.0 / 1024.0
    payload = {
        "schema_version": "qwen-kd-metadata-v1",
        "candidate_id": result.candidate_id,
        "mode": config.kd_mode,
        "epochs": config.kd_epochs,
        "device_strategy": config.kd_device_strategy,
        "teacher_device": teacher_device,
        "student_device": student_device,
        "teacher_student_same_device": same_device,
        "optimizer": config.kd_optimizer,
        "torch_dtype": config.kd_torch_dtype,
        "cuda_peer_access_available": peer_access,
        "teacher_logits_transfer_latency_p50_seconds": round(float(transfer_p50), 6),
        "teacher_logits_transfer_latency_p95_seconds": round(float(transfer_p95), 6),
        "teacher_logits_transfer_latency_max_seconds": round(float(transfer_max), 6),
        "teacher_logits_transfer_count": len(transfer_latencies),
        "teacher_logits_transfer_bytes": transfer_bytes,
        "teacher_cuda_memory_peak_bytes": teacher_memory_peak,
        "student_cuda_memory_peak_bytes": student_memory_peak,
        "teacher_model_id": config.model_id,
        "student_candidate_dir": str(candidate_dir),
        "loss_initial": loss_initial,
        "loss_final": loss_final,
        "loss_curve": loss_curve,
        "started_at": datetime.fromtimestamp(started_at, timezone.utc).isoformat(),
        "finished_at": datetime.fromtimestamp(finished_at, timezone.utc).isoformat(),
        "wall_clock_seconds": kd_stage_duration,
        "kd.wall_clock_seconds": kd_stage_duration,
        "kd.started_at": round(started_at, 6),
        "kd.finished_at": round(finished_at, 6),
        "kd.progress.percent": kd_progress_percent,
        "kd.epoch.total": kd_epoch_total,
        "kd.epoch.completed": kd_completed,
        "kd.epoch.duration_seconds_p95": kd_stage_duration_p95,
        "kd.stage.duration_seconds_p95": kd_stage_duration_p95,
        "kd.iteration.total": kd_epoch_total,
        "kd.iteration.completed": kd_completed,
        "kd.iteration.duration_seconds_p95": kd_stage_duration_p95,
        "kd.tokens.processed": 0.0,
        "kd.loss.initial": loss_initial_value,
        "kd.loss.final": float(loss_final),
        "kd.loss.delta": float(loss_delta),
        "kd.quality.final": 0.0,
        "kd.quality.target": 0.0,
        "kd.quality.gap": 0.0,
        "kd.cuda.memory_allocated_mb.final": final_student_memory_mb,
        "kd_proxy_loss_initial": loss_initial_value,
        "kd_proxy_loss_final": float(loss_final),
        "kd_proxy_loss": float(loss_delta),
        "benchmark_score": 0.0,
        "accuracy_delta": 0.0,
    }
    (candidate_dir / "kd_metadata.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    metrics = {
        "kd.enabled": 1.0,
        "kd.mode.qwen_teacher_student": 1.0,
        "kd.mode.primitive": 0.0,
        "kd.epochs": float(config.kd_epochs),
        "kd.loss_initial": float(loss_initial if loss_initial is not None else loss_final),
        "kd.loss_final": float(loss_final),
        "kd.loss_delta": float((loss_initial if loss_initial is not None else loss_final) - loss_final),
        "kd.loss_curve.point_count": float(len(loss_curve)),
        "kd.loss_curve.mlflow_log_interval": float(config.kd_mlflow_log_interval),
        "kd.wall_clock_seconds": float(payload["wall_clock_seconds"]),
        "kd.started_at": float(payload["kd.started_at"]),
        "kd.finished_at": float(payload["kd.finished_at"]),
        "kd.device_strategy.auto": 1.0 if config.kd_device_strategy == KD_DEVICE_STRATEGY_AUTO else 0.0,
        "kd.device_strategy.split": 1.0 if not same_device else 0.0,
        "kd.teacher_student_same_device": 1.0 if same_device else 0.0,
        "kd.teacher_student_cuda_peer_access_available": 1.0 if peer_access else 0.0,
        "kd.optimizer.sgd": 1.0 if config.kd_optimizer == KD_OPTIMIZER_SGD else 0.0,
        "kd.optimizer.adamw": 1.0 if config.kd_optimizer == KD_OPTIMIZER_ADAMW else 0.0,
        "kd.teacher_logits_transfer_latency_p50_seconds": float(payload["teacher_logits_transfer_latency_p50_seconds"]),
        "kd.teacher_logits_transfer_latency_p95_seconds": float(payload["teacher_logits_transfer_latency_p95_seconds"]),
        "kd.teacher_logits_transfer_latency_max_seconds": float(payload["teacher_logits_transfer_latency_max_seconds"]),
        "kd.teacher_logits_transfer_count": float(payload["teacher_logits_transfer_count"]),
        "kd.teacher_logits_transfer_bytes": float(payload["teacher_logits_transfer_bytes"]),
        "kd.teacher_cuda_memory_peak_bytes": float(teacher_memory_peak),
        "kd.student_cuda_memory_peak_bytes": float(student_memory_peak),
    }
    teacher = None
    student = None
    optimizer = None
    parameters = None
    encoded = None
    teacher_encoded = None
    student_encoded = None
    teacher_logits = None
    student_logits = None
    teacher_probs = None
    log_student = None
    per_token = None
    loss = None
    token_mask = None
    mask = None
    _release_kd_cuda_memory(torch, teacher_device, student_device)
    _emit_kd_telemetry(config, result, payload)
    return metrics


def _align_qwen_kd_logits_and_mask(
    teacher_logits: object,
    student_logits: object,
    token_mask: object | None,
) -> tuple[object, object, object | None]:
    """Align teacher/student causal-LM logits by token length before KD loss."""

    if len(teacher_logits.shape) != 3 or len(student_logits.shape) != 3:
        raise RuntimeError(
            "qwen_kd_logits_rank_mismatch:"
            f"teacher={tuple(teacher_logits.shape)} student={tuple(student_logits.shape)}"
        )
    if teacher_logits.shape[0] != student_logits.shape[0]:
        raise RuntimeError(
            "qwen_kd_batch_size_mismatch:"
            f"teacher={teacher_logits.shape[0]} student={student_logits.shape[0]}"
        )
    if teacher_logits.shape[-1] != student_logits.shape[-1]:
        raise RuntimeError(
            "qwen_kd_vocab_size_mismatch:"
            f"teacher={teacher_logits.shape[-1]} student={student_logits.shape[-1]}"
        )
    common_length = min(int(teacher_logits.shape[1]), int(student_logits.shape[1]))
    if common_length <= 0:
        raise RuntimeError(
            "qwen_kd_empty_sequence_after_alignment:"
            f"teacher={teacher_logits.shape[1]} student={student_logits.shape[1]}"
        )
    teacher_logits = teacher_logits[:, :common_length, :]
    student_logits = student_logits[:, :common_length, :]
    if token_mask is not None:
        if len(token_mask.shape) != 2:
            raise RuntimeError(f"qwen_kd_token_mask_rank_mismatch:mask={tuple(token_mask.shape)}")
        if token_mask.shape[0] != teacher_logits.shape[0]:
            raise RuntimeError(
                "qwen_kd_token_mask_batch_mismatch:"
                f"mask={token_mask.shape[0]} logits={teacher_logits.shape[0]}"
            )
        token_mask = token_mask[:, :common_length]
    return teacher_logits, student_logits, token_mask


def _release_kd_cuda_memory(torch: object, *devices: str) -> None:
    """Release parent-process CUDA cache after KD before benchmark workers launch."""

    gc.collect()
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return
    try:
        if not cuda.is_available():
            return
    except Exception:
        return
    seen: set[str] = set()
    for device in devices:
        if not str(device).startswith("cuda") or device in seen:
            continue
        seen.add(device)
        try:
            with cuda.device(device):
                cuda.empty_cache()
                if hasattr(cuda, "ipc_collect"):
                    cuda.ipc_collect()
        except Exception:
            continue


def _benchmark_isolation_metrics(
    config: QwenMultiObjectiveConfig,
    *,
    trial_number: int,
) -> dict[str, float]:
    mode = _parse_benchmark_isolation_mode(config.benchmark_isolation_mode)
    applied = _should_apply_benchmark_isolation(config, trial_number=trial_number)
    metrics = {
        "benchmark.isolation.mode.none": 1.0 if mode == BENCHMARK_ISOLATION_NONE else 0.0,
        "benchmark.isolation.mode.cache_clear": 1.0 if mode == BENCHMARK_ISOLATION_CACHE_CLEAR else 0.0,
        "benchmark.isolation.mode.full_unload": 1.0 if mode == BENCHMARK_ISOLATION_FULL_UNLOAD else 0.0,
        "benchmark.isolation.applied": 1.0 if applied else 0.0,
        "benchmark.isolation.interval_trials": float(config.benchmark_isolation_interval_trials),
        "benchmark.isolation.sample_rate": float(config.benchmark_isolation_sample_rate),
        "benchmark.isolation.cache_clear": 0.0,
        "benchmark.isolation.full_unload": 0.0,
        "benchmark.isolation.cuda_available": 0.0,
        "benchmark.isolation.warmup_ran": 0.0,
        "benchmark.isolation.skipped_cpu_device": 0.0,
        "benchmark.isolation.skipped_cuda_unavailable": 0.0,
        "benchmark.isolation.cleanup_failed": 0.0,
        "benchmark.isolation.wall_clock_seconds": 0.0,
    }
    if not applied:
        return metrics
    if _benchmark_isolation_cuda_device(config) is None:
        requested_device = str(config.device or "").strip().lower()
        metrics["benchmark.isolation.applied"] = 0.0
        if requested_device == "cpu":
            metrics["benchmark.isolation.skipped_cpu_device"] = 1.0
        else:
            metrics["benchmark.isolation.skipped_cuda_unavailable"] = 1.0
        return metrics

    started = time.monotonic()
    if mode == BENCHMARK_ISOLATION_FULL_UNLOAD:
        gc.collect()
        metrics["benchmark.isolation.full_unload"] = 1.0
    cuda_available, warmup_ran = _clear_cuda_cache_for_benchmark(config, warm_context=True)
    metrics["benchmark.isolation.cuda_available"] = 1.0 if cuda_available else 0.0
    if not cuda_available:
        metrics["benchmark.isolation.applied"] = 0.0
        metrics["benchmark.isolation.full_unload"] = 0.0
        metrics["benchmark.isolation.cleanup_failed"] = 1.0
        metrics["benchmark.isolation.skipped_cuda_unavailable"] = 1.0
        metrics["benchmark.isolation.wall_clock_seconds"] = round(time.monotonic() - started, 6)
        return metrics
    metrics["benchmark.isolation.cache_clear"] = 1.0
    metrics["benchmark.isolation.warmup_ran"] = 1.0 if warmup_ran else 0.0
    metrics["benchmark.isolation.wall_clock_seconds"] = round(time.monotonic() - started, 6)
    return metrics


def _should_apply_benchmark_isolation(config: QwenMultiObjectiveConfig, *, trial_number: int) -> bool:
    mode = _parse_benchmark_isolation_mode(config.benchmark_isolation_mode)
    if mode == BENCHMARK_ISOLATION_NONE:
        return False
    if config.benchmark_isolation_sample_rate <= 0.0:
        return False
    interval = int(config.benchmark_isolation_interval_trials)
    interval_applies = interval <= 1 or trial_number % interval == 0
    if config.benchmark_isolation_sample_rate >= 1.0:
        return interval_applies
    return interval_applies and _benchmark_isolation_sampled_by_rate(
        config.run_id,
        trial_number=trial_number,
        sample_rate=config.benchmark_isolation_sample_rate,
    )


def _benchmark_isolation_sampled_by_rate(run_id: str, *, trial_number: int, sample_rate: float) -> bool:
    if sample_rate <= 0.0:
        return False
    if sample_rate >= 1.0:
        return True
    digest = hashlib.sha256(f"{run_id}:{trial_number}:benchmark-isolation".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return value < sample_rate


def _benchmark_isolation_cuda_device(config: QwenMultiObjectiveConfig) -> str | None:
    device = str(config.device or "").strip().lower()
    if device == "cpu":
        return None
    if device == "auto":
        return "cuda" if _benchmark_isolation_cuda_available() else None
    if device == "cuda" or device.startswith("cuda:"):
        return device if _benchmark_isolation_cuda_available() else None
    return None


def _benchmark_isolation_cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False


def _clear_cuda_cache_for_benchmark(
    config: QwenMultiObjectiveConfig,
    *,
    warm_context: bool,
) -> tuple[bool, bool]:
    device = _benchmark_isolation_cuda_device(config)
    if device is None:
        return False, False
    try:
        import torch
    except ImportError:
        return False, False
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return False, False
    try:
        if not cuda.is_available():
            return False, False
    except Exception:
        return False, False
    warmup_ran = False
    try:
        with cuda.device(device):
            cuda.empty_cache()
            if hasattr(cuda, "ipc_collect"):
                cuda.ipc_collect()
            if warm_context:
                try:
                    probe = torch.empty(1, device=device)
                    if hasattr(cuda, "synchronize"):
                        cuda.synchronize()
                    del probe
                    warmup_ran = True
                except Exception:
                    warmup_ran = False
            cuda.empty_cache()
    except Exception:
        return False, warmup_ran
    return True, warmup_ran


def _run_primitive_kd(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
) -> dict[str, float]:
    started_at = time.time()
    start = time.monotonic()
    pruning = PruningMetadata(
        regime="joint" if result.params.get("width_keep_ratio", 1.0) != 1.0 and _depth_layers_from_params(result.params) else "width-only",
        calibration_dataset="synthetic",
        precision="fp32",
        fp8_excluded=False,
        depth_pruned_layers=tuple(str(index) for index in _depth_layers_from_params(result.params)),
        width_pruning_target=",".join(str(target) for target in result.params.get("width_targets", ())),
        width_pruning_ratio=max(0.0, 1.0 - float(result.params.get("width_keep_ratio", 1.0))),
        parameter_count_before=2,
        parameter_count_after=2,
        sparsity=0.0,
        checkpoint_size_bytes=0,
        pre_kd_metrics={},
        artifact_uri=result.artifact_uri or "",
    )
    kd_result = run_distillation(
        FrozenTeacher(((2.0, -1.0), (-1.0, 2.0))),
        LinearStudent.zeros(feature_count=2, class_count=2),
        (
            DistillationExample((1.0, 0.0), 0),
            DistillationExample((0.0, 1.0), 1),
        ),
        KDConfig(kd_temperature=2.0, kd_alpha=1.0, learning_rate=0.4, epochs=config.kd_epochs, run_id=config.run_id),
        pruning,
    )
    finished_at = time.time()
    return {
        "kd.enabled": 1.0,
        "kd.mode.qwen_teacher_student": 0.0,
        "kd.mode.primitive": 1.0,
        "kd.epochs": float(config.kd_epochs),
        "kd.loss_initial": float(kd_result.metadata.metrics["kd_loss_initial"]),
        "kd.loss_final": float(kd_result.metadata.metrics["kd_loss_final"]),
        "kd.loss_delta": float(kd_result.metadata.metrics["kd_loss_initial"] - kd_result.metadata.metrics["kd_loss_final"]),
        "kd.loss_curve.point_count": float(len(kd_result.loss_curve)),
        "kd.loss_curve.mlflow_log_interval": float(config.kd_mlflow_log_interval),
        "kd.wall_clock_seconds": round(time.monotonic() - start, 6),
        "kd.started_at": round(started_at, 6),
        "kd.finished_at": round(finished_at, 6),
        "kd.synthetic_benchmark_score": float(kd_result.metadata.final_quality),
    }


def _read_candidate_kd_loss_curve(candidate_dir: Path) -> tuple[float, ...]:
    metadata_path = candidate_dir / "kd_metadata.json"
    if not metadata_path.exists():
        return ()
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    return tuple(float(value) for value in payload.get("loss_curve", ()) if isinstance(value, (int, float)))


def _resolve_kd_device(torch: object, requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _move_batch_to_device(batch: object, device: str) -> object:
    try:
        items = dict(batch).items()
    except (TypeError, ValueError):
        if hasattr(batch, "to"):
            return batch.to(device)
        raise
    moved = {}
    for key, value in items:
        moved[key] = value.to(device) if hasattr(value, "to") else value
    return moved


def _resolve_kd_devices(torch: object, config: QwenMultiObjectiveConfig) -> tuple[str, str]:
    if config.kd_teacher_device or config.kd_student_device:
        teacher_device = config.kd_teacher_device or config.kd_student_device or _resolve_kd_device(torch, config.device)
        student_device = config.kd_student_device or config.kd_teacher_device or _resolve_kd_device(torch, config.device)
        return teacher_device, student_device
    default_device = _resolve_kd_device(torch, config.device)
    if config.kd_device_strategy == KD_DEVICE_STRATEGY_SINGLE:
        return default_device, default_device
    if (
        default_device.startswith("cuda")
        and _cuda_device_count(torch) >= 2
        and config.kd_device_strategy in {KD_DEVICE_STRATEGY_AUTO, KD_DEVICE_STRATEGY_SPLIT}
    ):
        return "cuda:0", "cuda:1"
    if config.kd_device_strategy == KD_DEVICE_STRATEGY_SPLIT:
        raise RuntimeError("qwen_kd_split_device_strategy_requires_two_cuda_devices")
    return default_device, default_device


def _cuda_device_count(torch: object) -> int:
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        return 0
    return int(cuda.device_count())


def _resolve_kd_torch_dtype(torch: object, requested: str, device: str) -> object | None:
    if requested in {"", "auto"}:
        return getattr(torch, "float16", None) if device.startswith("cuda") else None
    if requested in {"none", "default"}:
        return None
    dtype = getattr(torch, requested, None)
    if dtype is None:
        raise ValueError(f"unknown kd_torch_dtype: {requested}")
    return dtype


def _build_kd_optimizer(torch: object, parameters: Sequence[object], optimizer_name: str) -> object:
    if optimizer_name == KD_OPTIMIZER_SGD:
        return torch.optim.SGD(parameters, lr=1e-5)
    if optimizer_name == KD_OPTIMIZER_ADAMW:
        return torch.optim.AdamW(parameters, lr=1e-5)
    raise ValueError(f"kd_optimizer must be one of {', '.join(KD_OPTIMIZERS)}")


def _validate_kd_memory_mode(torch: object, config: QwenMultiObjectiveConfig, teacher_device: str, student_device: str) -> None:
    if (
        config.kd_optimizer == KD_OPTIMIZER_ADAMW
        and teacher_device == student_device
        and teacher_device.startswith("cuda")
        and not config.kd_allow_high_memory
    ):
        raise RuntimeError("qwen_kd_single_gpu_adamw_requires_slm_qwen_kd_allow_high_memory")


def _move_teacher_logits_to_student_device(
    torch: object,
    teacher_logits: object,
    teacher_device: str,
    student_device: str,
) -> tuple[object, float | None]:
    if teacher_device == student_device:
        return teacher_logits, None
    _synchronize_cuda_device(torch, teacher_device)
    _synchronize_cuda_device(torch, student_device)
    start = time.perf_counter()
    moved = teacher_logits.to(student_device, non_blocking=student_device.startswith("cuda"))
    _synchronize_cuda_device(torch, teacher_device)
    _synchronize_cuda_device(torch, student_device)
    return moved, time.perf_counter() - start


def _cuda_device_index(device: str) -> int | None:
    if not device.startswith("cuda"):
        return None
    if ":" not in device:
        return 0
    return int(device.split(":", 1)[1])


def _synchronize_cuda_device(torch: object, device: str) -> None:
    index = _cuda_device_index(device)
    cuda = getattr(torch, "cuda", None)
    if cuda is None or index is None or not cuda.is_available():
        return
    cuda.synchronize(index)


def _cuda_peer_access_available(torch: object, teacher_device: str, student_device: str) -> bool:
    teacher_index = _cuda_device_index(teacher_device)
    student_index = _cuda_device_index(student_device)
    cuda = getattr(torch, "cuda", None)
    if cuda is None or teacher_index is None or student_index is None or teacher_index == student_index:
        return False
    can_access = getattr(cuda, "can_device_access_peer", None)
    if can_access is None or not cuda.is_available():
        return False
    return bool(can_access(teacher_index, student_index) and can_access(student_index, teacher_index))


def _cuda_peak_memory_allocated(torch: object, device: str) -> int:
    index = _cuda_device_index(device)
    cuda = getattr(torch, "cuda", None)
    if cuda is None or index is None or not cuda.is_available():
        return 0
    return int(cuda.max_memory_allocated(index))


def _emit_kd_telemetry(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
    payload: Mapping[str, object],
) -> None:
    event = {
        "event": "qwen_kd_telemetry",
        "run_id": config.run_id,
        "candidate_id": result.candidate_id,
        "trial_number": result.trial_number,
        **payload,
    }
    print(json.dumps(event, sort_keys=True), file=sys.stderr, flush=True)


def sample_qwen_multi_objective_params(
    trial: object,
    search_space: QwenMultiObjectiveSearchSpace | None = None,
    *,
    adaptive_search_state: _AdaptiveSearchWeightState | None = None,
) -> dict[str, object]:
    """Sample one Qwen candidate from the constrained Epic 8 search space."""

    space = search_space or QwenMultiObjectiveSearchSpace()
    if _structured_width_sampling_enabled(space):
        return _sample_structured_width_params(trial, space, adaptive_search_state=adaptive_search_state)
    candidates = _candidate_param_space(space)
    recipe_id = str(trial.suggest_categorical("recipe_id", tuple(candidate["recipe_id"] for candidate in candidates)))
    return dict(_candidate_by_recipe_id(candidates)[recipe_id])


def _run_baseline_evaluation(
    config: QwenMultiObjectiveConfig,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
) -> Mapping[str, float]:
    if not config.baseline_enabled:
        return {}
    baseline_dir = config.output_dir / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    prompt_metadata = _multi_objective_heldout_prompt_metadata(config)
    metrics: dict[str, float] = {
        "baseline.heldout_prompt_count": float(prompt_metadata.get("heldout_prompt_count", 0)),
    }

    try:
        quality_report = run_qwen_quality_search(
            QwenQualitySearchConfig(
                run_id=f"{config.run_id}-baseline",
                output_dir=baseline_dir / "quality",
                model_id=config.model_id,
                local_files_only=config.local_files_only,
                device=config.device,
                max_loss_regression=config.max_loss_regression,
                heldout_prompts=config.heldout_prompts,
                heldout_prompt_file=config.heldout_prompt_file,
                heldout_prompt_metadata=config.heldout_prompt_metadata,
                benchmark_iterations=config.benchmark_iterations,
                benchmark_max_new_tokens=config.benchmark_max_new_tokens,
                benchmark_prompts=config.benchmark_prompts,
                benchmark_prompt_batch_size=config.benchmark_prompt_batch_size,
                quality_proxy_batch_size=config.quality_proxy_batch_size,
                candidates=(QwenPruningMaskSpec(candidate_id="baseline-original", depth_layers=(), width_keep_ratio=1.0),),
                mlflow_tracking_uri=config.mlflow_tracking_uri,
                mlflow_experiment_name=config.mlflow_experiment_name,
                mlflow_logging_mode=MLFLOW_LOGGING_CALLER_OWNED,
                artifact_root=config.artifact_root,
                width_group_discovery_enabled=False,
            )
        )
        if quality_report.failure_modes:
            raise RuntimeError(";".join(quality_report.failure_modes))
        if quality_report.accepted_count == 0:
            raise RuntimeError("baseline_quality_gate_rejected")
        accepted = next((candidate for candidate in quality_report.candidates if candidate.accepted), None)
        if accepted is None:
            raise RuntimeError("baseline_accepted_candidate_missing")
        metrics.update(
            {
                "baseline.heldout_loss": float(quality_report.base_heldout_loss),
                "baseline.perplexity": float(quality_report.base_perplexity),
                "baseline.quality.loss_regression": 0.0,
                "baseline.search.latency_p50_seconds": float(getattr(accepted, "search_latency_p50_seconds", 0.0)),
                "baseline.search.latency_p95_seconds": float(getattr(accepted, "search_latency_p95_seconds", 0.0)),
                "baseline.search.tokens_per_second": float(getattr(accepted, "search_tokens_per_second", 0.0)),
            }
        )
    except Exception as exc:
        metrics["baseline.quality.failed"] = 1.0
        metrics["baseline.failure_stage"] = 1.0
        metrics["baseline.failure_reason_hash"] = float(_stable_int_hash(str(exc), modulo=1000000))
        _write_baseline_report(baseline_dir, metrics, config=config)
        _log_baseline_to_mlflow(config, metrics)
        raise RuntimeError(f"baseline_quality_failed: {exc}") from exc

    baseline_materialization_report = baseline_dir / "baseline-materialization-report.json"
    baseline_candidate_dir = config.model_id
    baseline_artifact_saved = False
    if config.save_baseline_artifact:
        baseline_candidate_dir = str(_save_baseline_artifact(config, baseline_dir / "baseline-original-artifact"))
        baseline_artifact_saved = True
    baseline_materialization_report.write_text(
        json.dumps(
            {
                "schema_version": "qwen-baseline-materialization-report-v1",
                "run_id": f"{config.run_id}-baseline",
                "model_id": config.model_id,
                "baseline_artifact_saved": baseline_artifact_saved,
                "source_quality_run_id": f"{config.run_id}-baseline",
                "materialized_count": 1,
                "skipped_count": 0,
                "wall_clock_seconds": 0.0,
                "candidates": [
                    {
                        "candidate_id": "baseline-original",
                        "candidate_dir": baseline_candidate_dir,
                        "artifact_uri": baseline_candidate_dir,
                        "quality": {
                            "heldout_loss": metrics.get("baseline.heldout_loss", 0.0),
                            "perplexity": metrics.get("baseline.perplexity", 0.0),
                            "loss_regression": 0.0,
                        },
                        "validation": {
                            "accepted": True,
                            "required_files_present": True,
                            "latency_claim_ready": True,
                        },
                    }
                ],
                "skipped_candidates": [],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    if _use_parallel_baseline(config, tinybenchmarks_runner):
        metrics.update(_run_parallel_baseline_workers(config, baseline_materialization_report, metrics))
        _write_baseline_report(baseline_dir, metrics, config=config)
        _log_baseline_to_mlflow(config, metrics)
        _raise_for_failed_baseline_metrics(metrics)
        return metrics

    try:
        tinybench_report = tinybenchmarks_runner(
            TinyBenchmarksConfig(
                run_id=f"{config.run_id}-baseline",
                model_path=config.model_id,
                output_dir=baseline_dir / "tinybenchmarks",
                tasks=config.tinybenchmarks_tasks,
                device=config.device,
                batch_size=config.tinybenchmarks_batch_size,
                local_files_only=config.local_files_only,
                limit=config.tinybenchmarks_limit,
                generation_max_tokens=config.tinybenchmarks_generation_max_tokens,
                torch_dtype=config.benchmark_torch_dtype,
            )
        )
        if tinybench_report.failure_modes:
            raise RuntimeError(";".join(tinybench_report.failure_modes))
        metrics.update(_prefix_metrics(tinybench_report.mlflow_metrics(), "baseline."))
    except Exception as exc:
        metrics["baseline.tinybenchmarks.failed"] = 1.0
        metrics["baseline.failure_stage"] = 2.0
        metrics["baseline.failure_reason_hash"] = float(_stable_int_hash(str(exc), modulo=1000000))
    try:
        benchmark_report = benchmark_qwen_candidates(
            QwenCandidateBenchmarkConfig(
                run_id=f"{config.run_id}-baseline",
                materialization_report_path=baseline_materialization_report,
                output_dir=baseline_dir / "benchmark",
                device=config.device,
                benchmark_iterations=config.benchmark_iterations,
                max_new_tokens=config.benchmark_max_new_tokens,
                prompts=config.benchmark_prompts,
                prompt_batch_size=config.benchmark_prompt_batch_size,
                torch_dtype=config.benchmark_torch_dtype,
                benchmark_data_sharding_mode=config.benchmark_data_sharding_mode,
                local_files_only=config.local_files_only,
                mlflow_tracking_uri=config.mlflow_tracking_uri,
                mlflow_experiment_name=config.mlflow_experiment_name,
                mlflow_logging_mode=MLFLOW_LOGGING_CALLER_OWNED,
            )
        )
        if benchmark_report.failed_count:
            raise RuntimeError(";".join(benchmark_report.candidates[0].failure_modes))
        benchmark = benchmark_report.candidates[0]
        contract = dict(getattr(benchmark, "benchmark_contract", {}) or {})
        metrics.update(
            {
                "baseline.latency_p50_seconds": benchmark.latency_p50_seconds,
                "baseline.latency_p95_seconds": benchmark.latency_p95_seconds,
                "baseline.tokens_per_second": benchmark.tokens_per_second,
                "baseline.gpu_memory_peak_mb": benchmark.gpu_memory_peak_mb,
                "baseline.gpu_memory_allocated_mb": benchmark.gpu_memory_allocated_mb,
                "baseline.gpu_memory_model_loaded_mb": benchmark.gpu_memory_model_loaded_mb,
                "baseline.gpu_memory_model_load_delta_mb": benchmark.gpu_memory_model_load_delta_mb,
                "baseline.gpu_memory_generation_peak_delta_mb": benchmark.gpu_memory_generation_peak_delta_mb,
                "baseline.gpu_memory_reserved_mb": benchmark.gpu_memory_reserved_mb,
                "baseline.load_time_seconds": benchmark.load_time_seconds,
                "baseline.benchmark_max_new_tokens": float(contract.get("max_new_tokens", 0.0) or 0.0),
                "baseline.benchmark_iterations": float(contract.get("benchmark_iterations", 0.0) or 0.0),
                "baseline.benchmark_warmup_iterations": float(contract.get("warmup_iterations", 0.0) or 0.0),
                "baseline.benchmark_prompt_count": float(contract.get("prompt_count", 0.0) or 0.0),
                "baseline.benchmark_prompt_batch_size": float(contract.get("prompt_batch_size", 0.0) or 0.0),
                "baseline.benchmark_prompt_batch_count": float(contract.get("prompt_batch_count", 0.0) or 0.0),
                "baseline.benchmark_max_prompt_tokens": float(contract.get("max_prompt_tokens", 0.0) or 0.0),
            }
        )
    except Exception as exc:
        metrics["baseline.benchmark.failed"] = 1.0
        metrics["baseline.failure_stage"] = 3.0
        metrics["baseline.failure_reason_hash"] = float(_stable_int_hash(str(exc), modulo=1000000))

    _write_baseline_report(baseline_dir, metrics, config=config)
    _log_baseline_to_mlflow(config, metrics)
    _raise_for_failed_baseline_metrics(metrics)
    return metrics


def _raise_for_failed_baseline_metrics(metrics: Mapping[str, float]) -> None:
    failed = [
        name
        for name in (
            "baseline.quality.failed",
            "baseline.tinybenchmarks.failed",
            "baseline.benchmark.failed",
            "baseline.parallel_worker_failed_count",
        )
        if float(metrics.get(name, 0.0) or 0.0) > 0.0
    ]
    if failed:
        raise RuntimeError(f"baseline_evaluation_failed: {','.join(failed)}")


def _stable_int_hash(value: str, *, modulo: int) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % modulo


def _save_baseline_artifact(config: QwenMultiObjectiveConfig, artifact_dir: Path) -> Path:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_cls, model_cls, _torch = _require_hf_runtime()
    tokenizer = tokenizer_cls.from_pretrained(
        config.model_id,
        local_files_only=config.local_files_only,
        trust_remote_code=True,
    )
    try:
        model = model_cls.from_pretrained(
            config.model_id,
            local_files_only=config.local_files_only,
            trust_remote_code=True,
        )
    except TypeError:
        model = model_cls.from_pretrained(config.model_id, local_files_only=config.local_files_only)
    tokenizer.save_pretrained(artifact_dir)
    model.save_pretrained(artifact_dir)
    return artifact_dir


def _run_parallel_baseline_workers(
    config: QwenMultiObjectiveConfig,
    baseline_materialization_report: Path,
    quality_metrics: Mapping[str, float],
) -> dict[str, float]:
    worker_count = _effective_baseline_parallelism(config)
    devices = config.baseline_gpu_devices[:worker_count]
    task_batches = _baseline_worker_task_batches(config.tinybenchmarks_tasks, len(devices))
    prompt_shards = _benchmark_prompt_shards(
        config.benchmark_prompts,
        worker_count=len(devices),
        mode=config.benchmark_data_sharding_mode,
    )
    workers = [
        _launch_baseline_worker_subprocess(
            config,
            baseline_materialization_report,
            quality_metrics,
            device,
            tasks,
            prompt_shard,
        )
        for device, tasks, prompt_shard in zip(devices, task_batches, prompt_shards, strict=True)
    ]
    worker_metrics: list[tuple[str, dict[str, float], object | None]] = []
    failures: list[str] = []
    for worker in workers:
        return_code = worker["process"].wait()
        device = str(worker["device"])
        result_path = Path(worker["result_path"])
        stderr_path = Path(worker["stderr_path"])
        if return_code == 0 and result_path.exists():
            try:
                worker_metrics.append(_baseline_worker_metrics_from_payload(json.loads(result_path.read_text(encoding="utf-8"))))
                continue
            except Exception as exc:
                failures.append(f"{device}:{type(exc).__name__}:{exc}")
                continue
        stderr_tail = stderr_path.read_text(encoding="utf-8")[-500:] if stderr_path.exists() else ""
        failures.append(f"{device}:exit_{return_code}:{stderr_tail}")
    if not worker_metrics:
        return {"baseline.tinybenchmarks.failed": 1.0, "baseline.benchmark.failed": 1.0}
    merged = _merge_parallel_baseline_metrics(worker_metrics)
    if failures:
        merged["baseline.parallel_worker_failed_count"] = float(len(failures))
    return merged


def _baseline_worker_task_batches(tasks: Sequence[str], worker_count: int) -> tuple[tuple[str, ...], ...]:
    if worker_count <= 0:
        return ()
    normalized = tuple(task for task in tasks if task)
    if len(normalized) >= worker_count:
        batches: list[list[str]] = [[] for _ in range(worker_count)]
        for index, task in enumerate(normalized):
            batches[index % worker_count].append(task)
        return tuple(tuple(batch) for batch in batches)
    return tuple(normalized for _ in range(worker_count))


def _merge_parallel_baseline_metrics(worker_metrics: Sequence[tuple[object, ...]]) -> dict[str, float]:
    merged: dict[str, float] = {
        "baseline.parallel_worker_count": float(len(worker_metrics)),
        "baseline.parallel_enabled": 1.0,
    }
    tinybench_by_key: dict[str, list[float]] = {}
    weighted_tinybench_by_key: dict[str, list[tuple[float, float]]] = {}
    latencies: list[float] = []
    p50s: list[float] = []
    throughputs: list[float] = []
    load_times: list[float] = []
    allocated_memory: list[float] = []
    peak_memory: list[float] = []
    model_loaded_memory: list[float] = []
    model_load_delta_memory: list[float] = []
    generation_peak_delta_memory: list[float] = []
    reserved_memory: list[float] = []
    benchmark_max_new_tokens: list[float] = []
    benchmark_iterations: list[float] = []
    benchmark_warmup_iterations: list[float] = []
    benchmark_results: list[object] = []

    for item in worker_metrics:
        gpu_device = str(item[0])
        metrics = dict(item[1])
        benchmark_result = item[2] if len(item) > 2 else None
        if benchmark_result is not None:
            benchmark_results.append(benchmark_result)
        token = _safe_metric_key(_safe_evidence_token(gpu_device))
        coverage_weight = _positive_float(metrics.get("baseline_worker.task_coverage_count")) or 1.0
        for key, value in metrics.items():
            merged[f"baseline.gpu.{token}.{key}"] = float(value)
            if key in {"tinybenchmarks.composite_score", "objective.benchmark_score"}:
                weighted_tinybench_by_key.setdefault(key, []).append((float(value), coverage_weight))
            elif key.startswith("tinybenchmarks."):
                tinybench_by_key.setdefault(key, []).append(float(value))
        _append_positive(metrics.get("latency_p95_seconds"), latencies)
        _append_positive(metrics.get("latency_p50_seconds"), p50s)
        _append_positive(metrics.get("tokens_per_second"), throughputs)
        _append_positive(metrics.get("load_time_seconds"), load_times)
        _append_positive(metrics.get("gpu_memory_allocated_mb"), allocated_memory)
        _append_positive(metrics.get("gpu_memory_peak_mb"), peak_memory)
        _append_positive(metrics.get("gpu_memory_model_loaded_mb"), model_loaded_memory)
        _append_positive(metrics.get("gpu_memory_model_load_delta_mb"), model_load_delta_memory)
        _append_positive(metrics.get("gpu_memory_generation_peak_delta_mb"), generation_peak_delta_memory)
        _append_positive(metrics.get("gpu_memory_reserved_mb"), reserved_memory)
        _append_positive(metrics.get("benchmark_max_new_tokens"), benchmark_max_new_tokens)
        _append_positive(metrics.get("benchmark_iterations"), benchmark_iterations)
        _append_positive(metrics.get("benchmark_warmup_iterations"), benchmark_warmup_iterations)

    for key, values in tinybench_by_key.items():
        merged[f"baseline.{key}"] = round(sum(values) / len(values), 6)
    for key, weighted_values in weighted_tinybench_by_key.items():
        total_weight = sum(weight for _, weight in weighted_values)
        if total_weight > 0:
            merged[f"baseline.{key}"] = round(
                sum(value * weight for value, weight in weighted_values) / total_weight,
                6,
            )
    if "baseline.tinybenchmarks.composite_score" in merged:
        merged["baseline.objective.benchmark_score"] = merged["baseline.tinybenchmarks.composite_score"]

    if benchmark_results and all(getattr(result, "benchmark_passed", False) for result in benchmark_results):
        merged_benchmark = merge_sharded_benchmark_results(benchmark_results) if len(benchmark_results) > 1 else benchmark_results[0]
        contract = dict(getattr(merged_benchmark, "benchmark_contract", {}) or {})
        merged.update(
            {
                "baseline.latency_p50_seconds": float(getattr(merged_benchmark, "latency_p50_seconds", 0.0)),
                "baseline.latency_p95_seconds": float(getattr(merged_benchmark, "latency_p95_seconds", 0.0)),
                "baseline.tokens_per_second": float(getattr(merged_benchmark, "tokens_per_second", 0.0)),
                "baseline.gpu_memory_allocated_mb": float(getattr(merged_benchmark, "gpu_memory_allocated_mb", 0.0)),
                "baseline.gpu_memory_peak_mb": float(getattr(merged_benchmark, "gpu_memory_peak_mb", 0.0)),
                "baseline.gpu_memory_model_loaded_mb": float(getattr(merged_benchmark, "gpu_memory_model_loaded_mb", 0.0)),
                "baseline.gpu_memory_model_load_delta_mb": float(
                    getattr(merged_benchmark, "gpu_memory_model_load_delta_mb", 0.0)
                ),
                "baseline.gpu_memory_generation_peak_delta_mb": float(
                    getattr(merged_benchmark, "gpu_memory_generation_peak_delta_mb", 0.0)
                ),
                "baseline.gpu_memory_reserved_mb": float(getattr(merged_benchmark, "gpu_memory_reserved_mb", 0.0)),
                "baseline.load_time_seconds": float(getattr(merged_benchmark, "load_time_seconds", 0.0)),
                "baseline.benchmark_max_new_tokens": float(contract.get("max_new_tokens", 0.0) or 0.0),
                "baseline.benchmark_iterations": float(contract.get("benchmark_iterations", 0.0) or 0.0),
                "baseline.benchmark_warmup_iterations": float(contract.get("warmup_iterations", 0.0) or 0.0),
                "baseline.benchmark_prompt_count": float(contract.get("prompt_count", 0.0) or 0.0),
                "baseline.benchmark_prompt_batch_size": float(contract.get("prompt_batch_size", 0.0) or 0.0),
                "baseline.benchmark_prompt_batch_count": float(contract.get("prompt_batch_count", 0.0) or 0.0),
                "baseline.benchmark_max_prompt_tokens": float(contract.get("max_prompt_tokens", 0.0) or 0.0),
                "baseline.benchmark_data_sharding_effective": 1.0
                if contract.get("benchmark_data_sharding_mode") == BENCHMARK_DATA_SHARDING_SPLIT
                else 0.0,
                "baseline.benchmark_shard_count": float(contract.get("shard_count", len(benchmark_results)) or 0.0),
            }
        )
        if not getattr(merged_benchmark, "benchmark_passed", True):
            merged["baseline.benchmark.failed"] = 1.0
        return merged

    if latencies:
        latency_mean = sum(latencies) / len(latencies)
        spread_ratio = ((max(latencies) - min(latencies)) / latency_mean) if latency_mean else 0.0
        merged["baseline.gpu.latency_p95_spread_ratio"] = round(spread_ratio, 6)
        merged["baseline.gpu.latency_p95_spread_warning"] = 1.0 if spread_ratio > 0.10 else 0.0
        merged["baseline.latency_p95_seconds"] = round(max(latencies) if spread_ratio > 0.10 else latency_mean, 6)
    if p50s:
        merged["baseline.latency_p50_seconds"] = round(sum(p50s) / len(p50s), 6)
    if throughputs:
        merged["baseline.tokens_per_second"] = round(sum(throughputs) / len(throughputs), 6)
    if load_times:
        merged["baseline.load_time_seconds"] = round(sum(load_times) / len(load_times), 6)
    if allocated_memory:
        merged["baseline.gpu_memory_allocated_mb"] = round(max(allocated_memory), 6)
    if peak_memory:
        merged["baseline.gpu_memory_peak_mb"] = round(max(peak_memory), 6)
    if model_loaded_memory:
        merged["baseline.gpu_memory_model_loaded_mb"] = round(max(model_loaded_memory), 6)
    if model_load_delta_memory:
        merged["baseline.gpu_memory_model_load_delta_mb"] = round(max(model_load_delta_memory), 6)
    if generation_peak_delta_memory:
        merged["baseline.gpu_memory_generation_peak_delta_mb"] = round(max(generation_peak_delta_memory), 6)
    if reserved_memory:
        merged["baseline.gpu_memory_reserved_mb"] = round(max(reserved_memory), 6)
    if benchmark_max_new_tokens:
        merged["baseline.benchmark_max_new_tokens"] = round(max(benchmark_max_new_tokens), 6)
    if benchmark_iterations:
        merged["baseline.benchmark_iterations"] = round(max(benchmark_iterations), 6)
    if benchmark_warmup_iterations:
        merged["baseline.benchmark_warmup_iterations"] = round(max(benchmark_warmup_iterations), 6)
    return merged


def _append_positive(value: object, values: list[float]) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return
    numeric = float(value)
    if math.isfinite(numeric) and numeric > 0:
        values.append(numeric)


def _write_baseline_report(
    output_dir: Path,
    metrics: Mapping[str, float],
    *,
    config: QwenMultiObjectiveConfig | None = None,
    baseline_reuse: Mapping[str, object] | None = None,
    baseline_benchmark_contract: Mapping[str, object] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {"schema_version": "qwen-baseline-report-v1", "metrics": dict(metrics)}
    if config is not None:
        payload["model_identity"] = _baseline_model_identity(config)
        payload["benchmark_settings"] = _baseline_reuse_expected_fields(config)
    if baseline_benchmark_contract is not None:
        payload["baseline_benchmark_contract"] = dict(baseline_benchmark_contract)
    if baseline_reuse is not None:
        payload["baseline_reuse"] = dict(baseline_reuse)
    (output_dir / "qwen-baseline-report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _measured_baseline_reuse_summary(config: QwenMultiObjectiveConfig) -> dict[str, object]:
    return {
        "schema_version": "qwen-baseline-reuse-v1",
        "reuse_enabled": False,
        "baseline_skipped": False,
        "verification_result": "measured",
        "mismatch_policy": config.baseline_reuse_mismatch_policy,
        "source_job": "",
        "source_dir": "",
        "source_report_path": "",
        "matched_fields": [],
        "mismatched_fields": [],
        "reasons": [],
    }


def _reuse_baseline_evaluation(config: QwenMultiObjectiveConfig) -> dict[str, object]:
    config = _with_multi_objective_heldout_prompts(config)
    if not config.baseline_enabled:
        return {
            "metrics": {},
            "baseline_benchmark_contract": {},
            "reuse": _measured_baseline_reuse_summary(config) | {
                "reuse_enabled": True,
                "baseline_skipped": True,
                "verification_result": "skipped_baseline_disabled",
            },
        }
    source_dir = Path(config.baseline_reuse_source_dir) if config.baseline_reuse_source_dir else None
    if source_dir is None:
        validation = _baseline_reuse_validation(
            config,
            source_dir=Path(""),
            source_baseline_report_path=Path(""),
            source_report_path=Path(""),
            source_payload={},
            baseline_payload={},
            metrics={},
            baseline_contract={},
            initial_reasons=[
                _baseline_reuse_reason(
                    "source_report_missing",
                    current_value=str(config.output_dir),
                    source_value="",
                    explanation="Baseline reuse was requested, but no source directory was configured.",
                    remediation="Set SLM_QWEN_BASELINE_REUSE_SOURCE_DIR to a previous optimizer job result directory or run without SLM_QWEN_SKIP_BASELINE_BENCHMARK=1.",
                )
            ],
        )
        _write_baseline_reuse_validation(config.output_dir / "baseline", validation)
        raise RuntimeError(_baseline_reuse_failure_message(validation))
    source_baseline_report_path = source_dir / "baseline" / "qwen-baseline-report.json"
    source_report_path = source_dir / "qwen-multi-objective-report.json"
    baseline_payload = _read_json_mapping(source_baseline_report_path)
    source_payload = _read_json_mapping(source_report_path)
    metrics = {
        str(key): float(value)
        for key, value in dict(baseline_payload.get("metrics", {}) or {}).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    baseline_contract = dict(
        source_payload.get("baseline_benchmark_contract", {})
        or baseline_payload.get("baseline_benchmark_contract", {})
        or {}
    )
    validation = _baseline_reuse_validation(
        config,
        source_dir=source_dir,
        source_baseline_report_path=source_baseline_report_path,
        source_report_path=source_report_path,
        source_payload=source_payload,
        baseline_payload=baseline_payload,
        metrics=metrics,
        baseline_contract=baseline_contract,
    )
    _write_baseline_reuse_validation(config.output_dir / "baseline", validation)
    unusable_source_reason_codes = {"source_report_missing", "source_baseline_metrics_missing"}
    if any(dict(reason).get("code") in unusable_source_reason_codes for reason in validation["reasons"]):
        raise RuntimeError(_baseline_reuse_failure_message(validation))
    if validation["verification_result"] == "rejected" and config.baseline_reuse_mismatch_policy == BASELINE_REUSE_POLICY_FAIL:
        raise RuntimeError(_baseline_reuse_failure_message(validation))
    metrics = dict(metrics)
    metrics.update(
        {
            "baseline.reuse.enabled": 1.0,
            "baseline.reuse.skipped": 1.0,
            "baseline.reuse.mismatch_count": float(len(validation["mismatched_fields"])),
            "baseline.reuse.warning": 1.0 if validation["verification_result"] == "warning" else 0.0,
        }
    )
    baseline_dir = config.output_dir / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    _write_baseline_report(
        baseline_dir,
        metrics,
        config=config,
        baseline_reuse=validation,
        baseline_benchmark_contract=baseline_contract,
    )
    _log_baseline_to_mlflow(config, metrics)
    return {"metrics": metrics, "baseline_benchmark_contract": baseline_contract, "reuse": validation}


def _baseline_reuse_validation(
    config: QwenMultiObjectiveConfig,
    *,
    source_dir: Path,
    source_baseline_report_path: Path,
    source_report_path: Path,
    source_payload: Mapping[str, object],
    baseline_payload: Mapping[str, object],
    metrics: Mapping[str, float],
    baseline_contract: Mapping[str, object],
    initial_reasons: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    reasons = [dict(reason) for reason in initial_reasons]
    if not source_baseline_report_path.exists():
        reasons.append(
            _baseline_reuse_reason(
                "source_report_missing",
                current_value=str(config.output_dir / "baseline" / "qwen-baseline-report.json"),
                source_value=str(source_baseline_report_path),
                explanation="The source job does not contain baseline/qwen-baseline-report.json, so baseline metrics cannot be reused safely.",
                remediation="Select a completed optimizer job result directory that contains baseline/qwen-baseline-report.json.",
            )
        )
    if source_baseline_report_path.exists() and not metrics:
        reasons.append(
            _baseline_reuse_reason(
                "source_baseline_metrics_missing",
                current_value="baseline metrics required",
                source_value="empty metrics",
                explanation="The source baseline report does not contain numeric baseline metrics for downstream baseline-relative comparisons.",
                remediation="Select a source job with a completed baseline phase or rerun without baseline skipping.",
            )
        )
    for required_metric in ("baseline.tinybenchmarks.composite_score", "baseline.latency_p95_seconds"):
        if metrics and required_metric not in metrics:
            reasons.append(
                _baseline_reuse_reason(
                    "source_baseline_metrics_missing",
                    current_value=required_metric,
                    source_value="missing",
                    explanation=f"The source baseline metrics do not include {required_metric}, so reused quality or latency deltas may be invalid.",
                    remediation="Select a source job with complete baseline quality and latency metrics.",
                )
            )
    source_reuse = dict(source_payload.get("baseline_reuse", {}) or baseline_payload.get("baseline_reuse", {}) or {})
    if str(source_reuse.get("verification_result", "")) == "warning":
        reasons.append(
            _baseline_reuse_reason(
                "source_baseline_reuse_warning",
                current_value=config.baseline_reuse_mismatch_policy,
                source_value=source_reuse.get("verification_result", "warning"),
                explanation="The source baseline was itself accepted under warning mode, so it cannot be promoted to a verified strict baseline.",
                remediation="Use the original measured baseline source, rerun with a verified baseline, or explicitly set baseline reuse mismatch policy to warn.",
            )
        )
    expected = _baseline_reuse_expected_fields(config)
    actual = _baseline_reuse_source_fields(source_payload, baseline_payload)
    matched_fields: list[str] = []
    mismatched_fields: list[dict[str, object]] = []
    for field_name, expected_value in expected.items():
        actual_value = actual.get(field_name)
        if actual_value == expected_value:
            matched_fields.append(field_name)
            continue
        reason = _baseline_reuse_mismatch_reason(field_name, expected_value, actual_value)
        reasons.append(reason)
        mismatched_fields.append(
            {
                "field": field_name,
                "current_value": expected_value,
                "source_value": actual_value,
                "reason_code": reason["code"],
            }
        )
    contract_expected = {
        "device": config.device,
        "max_new_tokens": config.benchmark_max_new_tokens,
        "benchmark_iterations": config.benchmark_iterations,
        "prompt_batch_size": config.benchmark_prompt_batch_size,
        "requested_torch_dtype": config.benchmark_torch_dtype,
    }
    for field_name, expected_value in contract_expected.items():
        actual_value = baseline_contract.get(field_name)
        if actual_value == expected_value:
            matched_fields.append(f"baseline_benchmark_contract.{field_name}")
            continue
        reason = _baseline_reuse_mismatch_reason(f"baseline_benchmark_contract.{field_name}", expected_value, actual_value)
        reasons.append(reason)
        mismatched_fields.append(
            {
                "field": f"baseline_benchmark_contract.{field_name}",
                "current_value": expected_value,
                "source_value": actual_value,
                "reason_code": reason["code"],
            }
        )
    rejected = bool(reasons)
    verification_result = "matched"
    if rejected and config.baseline_reuse_mismatch_policy == BASELINE_REUSE_POLICY_WARN:
        verification_result = "warning"
    elif rejected:
        verification_result = "rejected"
    return {
        "schema_version": "qwen-baseline-reuse-v1",
        "reuse_enabled": True,
        "baseline_skipped": verification_result != "rejected" or config.baseline_reuse_mismatch_policy == BASELINE_REUSE_POLICY_WARN,
        "verification_result": verification_result,
        "mismatch_policy": config.baseline_reuse_mismatch_policy,
        "source_job": config.baseline_reuse_source_job or "",
        "source_dir": str(source_dir),
        "source_report_path": str(source_baseline_report_path),
        "source_run_report_path": str(source_report_path),
        "matched_fields": matched_fields,
        "mismatched_fields": mismatched_fields,
        "reasons": reasons,
        "baseline_benchmark_contract": dict(baseline_contract),
    }


def _baseline_reuse_expected_fields(config: QwenMultiObjectiveConfig) -> dict[str, object]:
    prompt_metadata = _multi_objective_heldout_prompt_metadata(config)
    return {
        "model_id": config.model_id,
        "local_files_only": config.local_files_only,
        "model_config_hash": _model_config_hash(config.model_id),
        "heldout_prompt_hash": str(prompt_metadata.get("heldout_prompt_hash", "")),
        "heldout_prompt_count": int(prompt_metadata.get("heldout_prompt_count", 0)),
        "benchmark_prompt_hash": str(
            prompt_metadata.get("benchmark_prompt_hash", _heldout_prompt_hash(config.benchmark_prompts))
        ),
        "benchmark_prompt_count": int(prompt_metadata.get("benchmark_prompt_count", len(config.benchmark_prompts))),
        "benchmark_prompt_batch_size": config.benchmark_prompt_batch_size,
        "tinybenchmarks_tasks": list(config.tinybenchmarks_tasks),
        "tinybenchmarks_limit": config.tinybenchmarks_limit,
        "tinybenchmarks_generation_max_tokens": config.tinybenchmarks_generation_max_tokens,
        "benchmark_iterations": config.benchmark_iterations,
        "benchmark_max_new_tokens": config.benchmark_max_new_tokens,
        "benchmark_torch_dtype": config.benchmark_torch_dtype,
        "baseline_gpu_devices": list(config.baseline_gpu_devices),
        "baseline_max_parallelism": config.baseline_max_parallelism,
    }


def _baseline_model_identity(config: QwenMultiObjectiveConfig) -> dict[str, object]:
    return {
        "model_id": config.model_id,
        "local_files_only": config.local_files_only,
        "model_config_hash": _model_config_hash(config.model_id),
        "resolved_source_dir": str(Path(config.model_id).resolve()) if Path(config.model_id).exists() else config.model_id,
    }


def _baseline_reuse_source_fields(
    source_payload: Mapping[str, object],
    baseline_payload: Mapping[str, object],
) -> dict[str, object]:
    run_parameters = dict(source_payload.get("run_parameters", {}) or {})
    model_identity = dict(baseline_payload.get("model_identity", {}) or {})
    benchmark_settings = dict(baseline_payload.get("benchmark_settings", {}) or {})
    return {
        "model_id": source_payload.get("model_id", model_identity.get("model_id")),
        "local_files_only": run_parameters.get("local_files_only", model_identity.get("local_files_only")),
        "model_config_hash": model_identity.get("model_config_hash"),
        "heldout_prompt_hash": run_parameters.get(
            "heldout_prompt_hash",
            benchmark_settings.get("heldout_prompt_hash"),
        ),
        "heldout_prompt_count": run_parameters.get(
            "heldout_prompt_count",
            benchmark_settings.get("heldout_prompt_count"),
        ),
        "benchmark_prompt_hash": run_parameters.get(
            "benchmark_prompt_hash",
            benchmark_settings.get("benchmark_prompt_hash"),
        ),
        "benchmark_prompt_count": run_parameters.get(
            "benchmark_prompt_count",
            benchmark_settings.get("benchmark_prompt_count"),
        ),
        "benchmark_prompt_batch_size": run_parameters.get(
            "benchmark_prompt_batch_size",
            benchmark_settings.get("benchmark_prompt_batch_size"),
        ),
        "tinybenchmarks_tasks": run_parameters.get("tinybenchmarks_tasks", benchmark_settings.get("tinybenchmarks_tasks")),
        "tinybenchmarks_limit": run_parameters.get("tinybenchmarks_limit", benchmark_settings.get("tinybenchmarks_limit")),
        "tinybenchmarks_generation_max_tokens": run_parameters.get(
            "tinybenchmarks_generation_max_tokens",
            benchmark_settings.get("tinybenchmarks_generation_max_tokens"),
        ),
        "benchmark_iterations": run_parameters.get("benchmark_iterations", benchmark_settings.get("benchmark_iterations")),
        "benchmark_max_new_tokens": run_parameters.get(
            "benchmark_max_new_tokens",
            benchmark_settings.get("benchmark_max_new_tokens"),
        ),
        "benchmark_torch_dtype": run_parameters.get("benchmark_torch_dtype", benchmark_settings.get("benchmark_torch_dtype")),
        "baseline_gpu_devices": run_parameters.get("baseline_gpu_devices", benchmark_settings.get("baseline_gpu_devices")),
        "baseline_max_parallelism": run_parameters.get(
            "baseline_max_parallelism",
            benchmark_settings.get("baseline_max_parallelism"),
        ),
    }


def _baseline_reuse_mismatch_reason(field_name: str, current_value: object, source_value: object) -> dict[str, object]:
    code = field_name.replace("baseline_benchmark_contract.", "").replace(".", "_") + "_mismatch"
    if field_name == "model_id":
        code = "model_id_mismatch"
        why = "Baseline quality and latency are model-specific; reusing a different base model invalidates candidate deltas."
    elif field_name == "local_files_only":
        code = "local_files_policy_mismatch"
        why = "Different local/download model resolution policies can load different revisions of the same model identifier."
    elif field_name == "model_config_hash":
        code = "model_config_hash_mismatch"
        why = "The model config hash differs or is unavailable, so architecture/config equivalence cannot be verified."
    elif "tinybenchmarks_tasks" in field_name:
        code = "tinybenchmarks_tasks_mismatch"
        why = "Baseline quality depends on the evaluated tinyBenchmarks task set."
    elif "heldout_prompt_hash" in field_name:
        code = "heldout_prompt_hash_mismatch"
        why = "Baseline heldout loss depends on the exact normalized heldout prompt set."
    elif "heldout_prompt_count" in field_name:
        code = "heldout_prompt_count_mismatch"
        why = "Baseline heldout loss depends on the number of normalized heldout prompts."
    elif "benchmark_prompt_hash" in field_name:
        code = "benchmark_prompt_hash_mismatch"
        why = "Baseline latency and throughput depend on the exact normalized benchmark prompt set."
    elif "benchmark_prompt_count" in field_name:
        code = "benchmark_prompt_count_mismatch"
        why = "Baseline latency and throughput depend on the number of normalized benchmark prompts."
    elif "benchmark_prompt_batch_size" in field_name or "prompt_batch_size" in field_name:
        code = "benchmark_prompt_batch_size_mismatch"
        why = "Baseline latency semantics change when Qwen generation benchmark prompt microbatch size changes."
    elif "tinybenchmarks_limit" in field_name:
        code = "tinybenchmarks_limit_mismatch"
        why = "Baseline quality can change when the tinyBenchmarks sample limit changes."
    elif "tinybenchmarks_generation_max_tokens" in field_name:
        code = "tinybenchmarks_generation_max_tokens_mismatch"
        why = "Generated-answer quality can change when the tinyBenchmarks token budget changes."
    elif "benchmark_iterations" in field_name:
        code = "benchmark_iterations_mismatch"
        why = "Latency stability and p95 estimates depend on the measured iteration count."
    elif "max_new_tokens" in field_name or "benchmark_max_new_tokens" in field_name:
        code = "benchmark_max_tokens_mismatch"
        why = "Baseline latency is generation-complete latency and depends on token budget."
    elif "baseline_gpu" in field_name or "baseline_max_parallelism" in field_name:
        code = "baseline_parallelism_semantics_mismatch"
        why = "Parallel baseline aggregation semantics can differ across GPU assignment and worker-count settings."
    else:
        why = "The source baseline setting does not match the current job setting."
    return _baseline_reuse_reason(
        code,
        current_value=current_value,
        source_value=source_value,
        explanation=f"{field_name} mismatch. {why}",
        remediation="Select a source job with matching baseline model and benchmark settings or rerun without SLM_QWEN_SKIP_BASELINE_BENCHMARK=1.",
    )


def _baseline_reuse_reason(
    code: str,
    *,
    current_value: object,
    source_value: object,
    explanation: str,
    remediation: str,
) -> dict[str, object]:
    return {
        "code": code,
        "current_value": current_value,
        "source_value": source_value,
        "explanation": explanation,
        "remediation": remediation,
    }


def _baseline_reuse_failure_message(validation: Mapping[str, object]) -> str:
    reasons = list(validation.get("reasons", ()) or ())
    if not reasons:
        return "baseline reuse rejected"
    first = dict(reasons[0])
    return (
        f"baseline reuse rejected: {first.get('code', 'unknown')}."
        f" current={first.get('current_value')!r}; source={first.get('source_value')!r}."
        f" {first.get('explanation', '')}"
        f" {first.get('remediation', '')}"
    )


def _write_baseline_reuse_validation(baseline_dir: Path, validation: Mapping[str, object]) -> None:
    baseline_dir.mkdir(parents=True, exist_ok=True)
    (baseline_dir / "qwen-baseline-reuse-validation.json").write_text(
        json.dumps(dict(validation), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _read_json_mapping(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return dict(payload) if isinstance(payload, Mapping) else {}


def _model_config_hash(model_id: str) -> str:
    config_path = Path(model_id) / "config.json"
    if not config_path.exists() or not config_path.is_file():
        return ""
    return hashlib.sha256(config_path.read_bytes()).hexdigest()


BENCHMARK_EQUIVALENCE_FIELDS = (
    "prompt_hash",
    "prompt_count",
    "prompt_batch_size",
    "max_new_tokens",
    "warmup_iterations",
    "benchmark_iterations",
    "requested_torch_dtype",
    "resolved_torch_dtype",
    "device",
    "tokenizer_padding_side",
    "generation_kwargs",
    "latency_semantics",
)


def _read_baseline_benchmark_contract(baseline_dir: Path) -> dict[str, object]:
    report_paths = sorted(baseline_dir.glob("benchmark*/qwen-candidate-benchmark-report.json"))
    contracts: list[dict[str, object]] = []
    for report_path in report_paths:
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            candidates = list(payload.get("candidates", ()))
            if not candidates:
                continue
            contract = dict(candidates[0].get("benchmark_contract", {}) or {})
            if contract:
                contract["source_report_path"] = str(report_path)
                contracts.append(contract)
        except Exception:
            continue
    if not contracts:
        return {}
    baseline = dict(contracts[0])
    mismatched_workers = sum(
        1 for contract in contracts[1:] if _contract_mismatches(baseline, contract, BENCHMARK_EQUIVALENCE_FIELDS)
    )
    baseline["parallel_baseline_contract_count"] = len(contracts)
    baseline["parallel_baseline_contract_mismatch_count"] = mismatched_workers
    baseline["parallel_baseline_contract_sources"] = [str(contract.get("source_report_path", "")) for contract in contracts]
    return baseline


def _contract_mismatches(
    expected: Mapping[str, object],
    actual: Mapping[str, object],
    fields: Sequence[str],
) -> list[dict[str, object]]:
    mismatches: list[dict[str, object]] = []
    for field_name in fields:
        expected_value = expected.get(field_name)
        actual_value = actual.get(field_name)
        if expected_value != actual_value:
            mismatches.append({"field": field_name, "baseline": expected_value, "candidate": actual_value})
    return mismatches


def _trial_requires_benchmark_equivalence(trial: QwenMultiObjectiveTrialResult) -> bool:
    return "deployment.latency_p95_seconds" in trial.metrics or bool(trial.benchmark_contract)


def _benchmark_equivalence_summary(report: QwenMultiObjectiveReport) -> dict[str, object]:
    baseline_contract = dict(getattr(report, "baseline_benchmark_contract", {}) or {})
    baseline_enabled = bool(getattr(report, "baseline_enabled", dict(getattr(report, "run_parameters", {}) or {}).get("baseline_enabled", True)))
    if not baseline_enabled:
        return {
            "schema_version": "qwen-benchmark-equivalence-summary-v1",
            "baseline_contract_available": bool(baseline_contract),
            "baseline_enabled": False,
            "checked_candidate_count": 0,
            "equivalent_candidate_count": 0,
            "mismatch_count": 0,
            "missing_contract_count": 0,
            "baseline_parallel_contract_mismatch_count": 0,
            "equivalent": True,
            "skipped": True,
            "skip_reason": "baseline_disabled",
            "compared_fields": list(BENCHMARK_EQUIVALENCE_FIELDS),
            "fail_policy": "skipped_when_baseline_disabled",
            "candidates": [],
        }
    rows: list[dict[str, object]] = []
    mismatch_count = 0
    missing_contract_count = 0
    for trial in getattr(report, "trials", ()):
        if not _trial_requires_benchmark_equivalence(trial):
            continue
        candidate_contract = dict(trial.benchmark_contract)
        row: dict[str, object] = {
            "trial_number": trial.trial_number,
            "candidate_id": trial.candidate_id,
            "state": trial.state,
            "materialized": trial.materialized,
            "equivalent": True,
            "mismatches": [],
        }
        if not candidate_contract:
            row["equivalent"] = False
            row["reason"] = "missing_candidate_contract"
            missing_contract_count += 1
        elif not baseline_contract:
            row["equivalent"] = False
            row["reason"] = "missing_baseline_contract"
            missing_contract_count += 1
        else:
            mismatches = _contract_mismatches(baseline_contract, candidate_contract, BENCHMARK_EQUIVALENCE_FIELDS)
            if mismatches:
                row["equivalent"] = False
                row["reason"] = "contract_mismatch"
                row["mismatches"] = mismatches
                mismatch_count += 1
        rows.append(row)
    baseline_parallel_mismatch_count = int(baseline_contract.get("parallel_baseline_contract_mismatch_count", 0) or 0)
    equivalent = bool(rows) and mismatch_count == 0 and missing_contract_count == 0 and baseline_parallel_mismatch_count == 0
    if not rows:
        equivalent = True
    return {
        "schema_version": "qwen-benchmark-equivalence-summary-v1",
        "baseline_contract_available": bool(baseline_contract),
        "baseline_enabled": True,
        "checked_candidate_count": len(rows),
        "equivalent_candidate_count": sum(1 for row in rows if row["equivalent"]),
        "mismatch_count": mismatch_count,
        "missing_contract_count": missing_contract_count,
        "baseline_parallel_contract_mismatch_count": baseline_parallel_mismatch_count,
        "equivalent": equivalent,
        "compared_fields": list(BENCHMARK_EQUIVALENCE_FIELDS),
        "fail_policy": "fail_on_mismatch_or_missing_deployment_contract",
        "skipped": False,
        "candidates": rows,
    }


def _emit_benchmark_equivalence_events(config: QwenMultiObjectiveConfig, summary: Mapping[str, object]) -> None:
    payload = {
        "event": "qwen_benchmark_equivalence_summary",
        "run_id": config.run_id,
        "equivalent": bool(summary.get("equivalent", True)),
        "checked_candidate_count": int(summary.get("checked_candidate_count", 0) or 0),
        "mismatch_count": int(summary.get("mismatch_count", 0) or 0),
        "missing_contract_count": int(summary.get("missing_contract_count", 0) or 0),
        "baseline_parallel_contract_mismatch_count": int(
            summary.get("baseline_parallel_contract_mismatch_count", 0) or 0
        ),
    }
    print(json.dumps(payload, sort_keys=True), file=sys.stderr, flush=True)
    if payload["equivalent"]:
        return
    failure_payload = {
        "event": "qwen_benchmark_equivalence_failure",
        "run_id": config.run_id,
        "summary": dict(summary),
    }
    print(json.dumps(failure_payload, sort_keys=True), file=sys.stderr, flush=True)


def _metrics_with_baseline_deltas(
    metrics: Mapping[str, float],
    baseline_metrics: Mapping[str, float],
) -> dict[str, float]:
    enriched = {**dict(baseline_metrics), **dict(metrics)}
    baseline_latency = baseline_metrics.get("baseline.latency_p95_seconds")
    deployment_latency = metrics.get("deployment.latency_p95_seconds") or metrics.get("benchmark.latency_p95_seconds")
    if baseline_latency and deployment_latency:
        delta = float(deployment_latency) - float(baseline_latency)
        enriched["deployment.latency_p95_delta_seconds"] = round(delta, 6)
        enriched["deployment.latency_p95_delta_percent"] = round(delta / float(baseline_latency), 6)

    baseline_score = baseline_metrics.get("baseline.tinybenchmarks.composite_score")
    candidate_score = metrics.get("tinybenchmarks.composite_score")
    if baseline_score is not None and candidate_score is not None:
        enriched["tinybenchmarks.composite_score_delta"] = round(float(candidate_score) - float(baseline_score), 6)

    baseline_loss = baseline_metrics.get("baseline.heldout_loss")
    candidate_loss = metrics.get("quality.heldout_loss")
    if baseline_loss and candidate_loss:
        delta = float(candidate_loss) - float(baseline_loss)
        enriched["quality.heldout_loss_delta"] = round(delta, 6)
        enriched["quality.heldout_loss_delta_percent"] = round(delta / float(baseline_loss), 6)
    return enriched


def _candidate_materialization_metrics(candidate_manifest: object) -> dict[str, float]:
    pruning = _manifest_section(candidate_manifest, "pruning")
    validation = _manifest_section(candidate_manifest, "validation")
    width_materialization = str(pruning.get("width_materialization", ""))
    width_surgery = pruning.get("width_surgery", {})
    if isinstance(width_surgery, Mapping):
        width_surgery_group_count = _optional_float(width_surgery.get("group_count")) or 0.0
    else:
        width_surgery_group_count = 0.0
    return {
        "materialization.width_dense_fallback": 1.0 if width_materialization == "dense_mask_fallback" else 0.0,
        "materialization.width_structural_tensor_surgery": 1.0
        if width_materialization == "structural_tensor_surgery"
        else 0.0,
        "materialization.width_surgery_group_count": width_surgery_group_count,
        "materialization.latency_claim_ready": 1.0 if _truthy(validation.get("latency_claim_ready")) else 0.0,
    }


def _deployment_benchmark_metrics(benchmark: object) -> dict[str, float]:
    contract = dict(getattr(benchmark, "benchmark_contract", {}) or {})
    return {
        "deployment.latency_p50_seconds": float(getattr(benchmark, "latency_p50_seconds", 0.0)),
        "deployment.latency_p95_seconds": float(getattr(benchmark, "latency_p95_seconds")),
        "deployment.tokens_per_second": float(getattr(benchmark, "tokens_per_second", 0.0)),
        "deployment.generated_tokens": float(getattr(benchmark, "generated_tokens", 0.0)),
        "deployment.gpu_memory_allocated_mb": float(getattr(benchmark, "gpu_memory_allocated_mb", 0.0)),
        "deployment.gpu_memory_peak_mb": float(getattr(benchmark, "gpu_memory_peak_mb", 0.0)),
        "deployment.gpu_memory_model_loaded_mb": float(getattr(benchmark, "gpu_memory_model_loaded_mb", 0.0)),
        "deployment.gpu_memory_model_load_delta_mb": float(getattr(benchmark, "gpu_memory_model_load_delta_mb", 0.0)),
        "deployment.gpu_memory_generation_peak_delta_mb": float(
            getattr(benchmark, "gpu_memory_generation_peak_delta_mb", 0.0)
        ),
        "deployment.gpu_memory_reserved_mb": float(getattr(benchmark, "gpu_memory_reserved_mb", 0.0)),
        "deployment.load_time_seconds": float(getattr(benchmark, "load_time_seconds", 0.0)),
        "deployment.max_new_tokens": float(contract.get("max_new_tokens", 0.0) or 0.0),
        "deployment.benchmark_iterations": float(contract.get("benchmark_iterations", 0.0) or 0.0),
        "deployment.benchmark_warmup_iterations": float(contract.get("warmup_iterations", 0.0) or 0.0),
        "deployment.prompt_count": float(contract.get("prompt_count", 0.0) or 0.0),
        "deployment.prompt_batch_size": float(contract.get("prompt_batch_size", 0.0) or 0.0),
        "deployment.prompt_batch_count": float(contract.get("prompt_batch_count", 0.0) or 0.0),
        "deployment.max_prompt_tokens": float(contract.get("max_prompt_tokens", 0.0) or 0.0),
        "deployment.benchmark_data_sharding_effective": 1.0
        if contract.get("benchmark_data_sharding_mode") == BENCHMARK_DATA_SHARDING_SPLIT
        else 0.0,
        "deployment.benchmark_shard_count": float(contract.get("shard_count", 1.0) or 1.0),
        "benchmark.latency_p50_seconds": float(getattr(benchmark, "latency_p50_seconds", 0.0)),
        "benchmark.latency_p95_seconds": float(getattr(benchmark, "latency_p95_seconds")),
        "benchmark.tokens_per_second": float(getattr(benchmark, "tokens_per_second", 0.0)),
        "benchmark.generated_tokens": float(getattr(benchmark, "generated_tokens", 0.0)),
        "benchmark.gpu_memory_allocated_mb": float(getattr(benchmark, "gpu_memory_allocated_mb", 0.0)),
        "benchmark.gpu_memory_peak_mb": float(getattr(benchmark, "gpu_memory_peak_mb", 0.0)),
        "benchmark.gpu_memory_model_loaded_mb": float(getattr(benchmark, "gpu_memory_model_loaded_mb", 0.0)),
        "benchmark.gpu_memory_model_load_delta_mb": float(getattr(benchmark, "gpu_memory_model_load_delta_mb", 0.0)),
        "benchmark.gpu_memory_generation_peak_delta_mb": float(
            getattr(benchmark, "gpu_memory_generation_peak_delta_mb", 0.0)
        ),
        "benchmark.gpu_memory_reserved_mb": float(getattr(benchmark, "gpu_memory_reserved_mb", 0.0)),
        "benchmark.load_time_seconds": float(getattr(benchmark, "load_time_seconds", 0.0)),
        "benchmark.max_new_tokens": float(contract.get("max_new_tokens", 0.0) or 0.0),
        "benchmark.iterations": float(contract.get("benchmark_iterations", 0.0) or 0.0),
        "benchmark.warmup_iterations": float(contract.get("warmup_iterations", 0.0) or 0.0),
        "benchmark.prompt_count": float(contract.get("prompt_count", 0.0) or 0.0),
        "benchmark.prompt_batch_size": float(contract.get("prompt_batch_size", 0.0) or 0.0),
        "benchmark.prompt_batch_count": float(contract.get("prompt_batch_count", 0.0) or 0.0),
        "benchmark.max_prompt_tokens": float(contract.get("max_prompt_tokens", 0.0) or 0.0),
        "benchmark.data_sharding_effective": 1.0
        if contract.get("benchmark_data_sharding_mode") == BENCHMARK_DATA_SHARDING_SPLIT
        else 0.0,
        "benchmark.shard_count": float(contract.get("shard_count", 1.0) or 1.0),
    }


def _materialized_probe_benchmark_metrics(benchmark: object) -> dict[str, float]:
    contract = dict(getattr(benchmark, "benchmark_contract", {}) or {})
    return {
        "materialized_probe.latency_p50_seconds": float(getattr(benchmark, "latency_p50_seconds", 0.0)),
        "materialized_probe.latency_p95_seconds": float(getattr(benchmark, "latency_p95_seconds")),
        "materialized_probe.tokens_per_second": float(getattr(benchmark, "tokens_per_second", 0.0)),
        "materialized_probe.generated_tokens": float(getattr(benchmark, "generated_tokens", 0.0)),
        "materialized_probe.gpu_memory_allocated_mb": float(getattr(benchmark, "gpu_memory_allocated_mb", 0.0)),
        "materialized_probe.gpu_memory_peak_mb": float(getattr(benchmark, "gpu_memory_peak_mb", 0.0)),
        "materialized_probe.gpu_memory_model_loaded_mb": float(
            getattr(benchmark, "gpu_memory_model_loaded_mb", 0.0)
        ),
        "materialized_probe.gpu_memory_generation_peak_delta_mb": float(
            getattr(benchmark, "gpu_memory_generation_peak_delta_mb", 0.0)
        ),
        "materialized_probe.max_new_tokens": float(contract.get("max_new_tokens", 0.0) or 0.0),
        "materialized_probe.benchmark_iterations": float(contract.get("benchmark_iterations", 0.0) or 0.0),
        "materialized_probe.benchmark_warmup_iterations": float(contract.get("warmup_iterations", 0.0) or 0.0),
        "materialized_probe.prompt_count": float(contract.get("prompt_count", 0.0) or 0.0),
        "materialized_probe.prompt_batch_size": float(contract.get("prompt_batch_size", 0.0) or 0.0),
        "materialized_probe.prompt_batch_count": float(contract.get("prompt_batch_count", 0.0) or 0.0),
        "materialized_probe.max_prompt_tokens": float(contract.get("max_prompt_tokens", 0.0) or 0.0),
    }


def _manifest_section(candidate_manifest: object, key: str) -> Mapping[str, object]:
    if isinstance(candidate_manifest, Mapping):
        section = candidate_manifest.get(key, {})
    else:
        section = getattr(candidate_manifest, key, {})
    return section if isinstance(section, Mapping) else {}


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return False


def _is_adaptive_reject_pruned(result: QwenMultiObjectiveTrialResult) -> bool:
    failure_details = result.failure_details if isinstance(result.failure_details, Mapping) else {}
    return (
        failure_details.get("classification") == "adaptive_reject_pruned"
        or result.metrics.get("adaptive.reject_learning.pruned") == 1.0
    )


def _prefix_metrics(metrics: Mapping[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}{key}": float(value) for key, value in metrics.items()}


@dataclass(frozen=True)
class _RecipeRecord:
    duplicate: bool
    exhausted_search_space: bool


@dataclass(frozen=True)
class _AdaptiveRejectDecision:
    action: str
    score_multiplier: float
    highest_risk_dimension: str = ""
    highest_risk_region: str = ""
    highest_risk_reject_rate: float = 0.0
    highest_risk_sample_count: int = 0
    highest_risk_reject_count: int = 0


@dataclass
class _AdaptiveRejectLearningState:
    config: QwenMultiObjectiveConfig
    sample_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    reject_counts: dict[tuple[str, str], int] = field(default_factory=dict)

    def observe(self, result: QwenMultiObjectiveTrialResult) -> None:
        if not self.config.adaptive_reject_learning_enabled:
            return
        if _is_adaptive_reject_pruned(result):
            return
        is_reject = _is_quality_gate_rejection(result)
        for key in _adaptive_reject_region_keys(result.params):
            self.sample_counts[key] = self.sample_counts.get(key, 0) + 1
            if is_reject:
                self.reject_counts[key] = self.reject_counts.get(key, 0) + 1

    def decision(self, params: Mapping[str, object]) -> _AdaptiveRejectDecision:
        if not self.config.adaptive_reject_learning_enabled:
            return _AdaptiveRejectDecision(action="observe", score_multiplier=1.0)
        risky = []
        for key in _adaptive_reject_region_keys(params):
            sample_count = self.sample_counts.get(key, 0)
            reject_count = self.reject_counts.get(key, 0)
            if sample_count < self.config.adaptive_reject_min_samples:
                continue
            reject_rate = reject_count / sample_count if sample_count else 0.0
            if reject_rate >= self.config.adaptive_reject_confidence_threshold:
                risky.append((key, sample_count, reject_count, reject_rate))
        if not risky:
            return _AdaptiveRejectDecision(action="observe", score_multiplier=1.0)
        (dimension, region), sample_count, reject_count, reject_rate = max(
            risky,
            key=lambda item: (item[3], item[1], item[0][0], item[0][1]),
        )
        action = "prune" if self.config.adaptive_reject_pruning_enabled else "bias"
        multiplier = 0.0 if action == "prune" else self.config.adaptive_reject_max_bias_multiplier
        return _AdaptiveRejectDecision(
            action=action,
            score_multiplier=multiplier,
            highest_risk_dimension=dimension,
            highest_risk_region=region,
            highest_risk_reject_rate=reject_rate,
            highest_risk_sample_count=sample_count,
            highest_risk_reject_count=reject_count,
        )


@dataclass
class _AdaptiveSearchRegionStats:
    sample_count: int = 0
    reject_count: int = 0
    pass_count: int = 0
    reward_sum: float = 0.0
    best_reward: float = 0.0
    pareto_count: int = 0
    finalist_count: int = 0


@dataclass
class _AdaptiveSearchWeightState:
    config: QwenMultiObjectiveConfig
    stats: dict[tuple[str, str], _AdaptiveSearchRegionStats] = field(default_factory=dict)
    dimension_counts: dict[str, int] = field(default_factory=dict)

    def enabled_for(self, dimension: str) -> bool:
        return bool(self.config.adaptive_search_weights_enabled and dimension in self.config.adaptive_search_weight_dimensions)

    def observe(self, result: QwenMultiObjectiveTrialResult) -> None:
        if not self.config.adaptive_search_weights_enabled:
            return
        if _is_adaptive_reject_pruned(result):
            return
        is_reject = _is_quality_gate_rejection(result)
        reward = _adaptive_search_reward(result)
        for dimension, region in _adaptive_search_region_keys(result.params):
            key = (dimension, region)
            item = self.stats.setdefault(key, _AdaptiveSearchRegionStats())
            item.sample_count += 1
            self.dimension_counts[dimension] = self.dimension_counts.get(dimension, 0) + 1
            if is_reject:
                item.reject_count += 1
            else:
                item.pass_count += 1
            if reward is not None:
                item.reward_sum += reward
                item.best_reward = max(item.best_reward, reward)
            if result.pareto_candidate:
                item.pareto_count += 1
            if result.finalist_candidate:
                item.finalist_count += 1

    def weight(self, dimension: str, region: str, *, choice_count: int) -> float:
        if not self.enabled_for(dimension):
            return 1.0
        row = self._weight_row(dimension, region, choice_count=choice_count)
        return float(row["current_weight"])

    def _weight_row(self, dimension: str, region: str, *, choice_count: int) -> dict[str, object]:
        stats = self.stats.get((dimension, region), _AdaptiveSearchRegionStats())
        sample_count = stats.sample_count
        total = self.dimension_counts.get(dimension, 0)
        expected_share = 1.0 / max(int(choice_count), 1)
        observed_share = (sample_count / total) if total else 0.0
        reject_rate = (stats.reject_count / sample_count) if sample_count else 0.0
        pass_rate = (stats.pass_count / sample_count) if sample_count else 0.0
        mean_reward = (stats.reward_sum / max(stats.pass_count, 1)) if stats.pass_count else 0.0
        best_reward = stats.best_reward
        reward_signal = max(best_reward, mean_reward)
        uncertainty_signal = 1.0 / math.sqrt(sample_count + 1.0)

        if sample_count and observed_share > 0:
            coverage_term = (expected_share / observed_share) ** self.config.adaptive_search_weight_coverage_weight
        else:
            coverage_term = 1.0 + self.config.adaptive_search_weight_coverage_weight

        if sample_count < self.config.adaptive_search_weight_min_samples:
            reject_signal = 0.0
            action = "explore"
        else:
            reject_signal = reject_rate
            action = "observe"

        if (
            self.config.adaptive_search_weight_hard_pruning_enabled
            and sample_count >= self.config.adaptive_search_weight_hard_prune_min_samples
            and reject_rate >= self.config.adaptive_search_weight_hard_prune_reject_rate
            and reward_signal <= 0.0
        ):
            weight = 0.0
            action = "prune"
        else:
            raw_weight = (
                coverage_term
                * (
                    1.0
                    + self.config.adaptive_search_weight_reward_weight * reward_signal
                    + self.config.adaptive_search_weight_exploration_weight * uncertainty_signal
                )
                * (1.0 - self.config.adaptive_search_weight_reject_weight * reject_signal)
            )
            weight = _clamp(
                raw_weight,
                self.config.adaptive_search_weight_min_weight,
                self.config.adaptive_search_weight_max_weight,
            )
            if sample_count >= self.config.adaptive_search_weight_min_samples:
                if weight < 0.95:
                    action = "damp"
                elif weight > 1.05:
                    action = "boost"
                else:
                    action = "observe"

        return {
            "dimension": dimension,
            "region": region,
            "sample_count": sample_count,
            "reject_count": stats.reject_count,
            "pass_count": stats.pass_count,
            "reject_rate": round(reject_rate, 6),
            "pass_rate": round(pass_rate, 6),
            "best_reward": round(best_reward, 6),
            "mean_reward": round(mean_reward, 6),
            "pareto_count": stats.pareto_count,
            "finalist_count": stats.finalist_count,
            "expected_share": round(expected_share, 6),
            "observed_share": round(observed_share, 6),
            "uncertainty_score": round(uncertainty_signal, 6),
            "current_weight": round(weight, 6),
            "action": action,
        }


def _adaptive_search_reward(result: QwenMultiObjectiveTrialResult) -> float | None:
    if result.state != "COMPLETE":
        return None
    score = _optional_float(result.benchmark_score)
    if score is None or not math.isfinite(score) or score <= 0.0:
        return None
    return score


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(float(lower), min(float(upper), float(value)))


def _record_qwen_recipe(
    params: Mapping[str, object],
    seen_recipe_keys: set[str],
    search_space: QwenMultiObjectiveSearchSpace,
) -> _RecipeRecord:
    recipe_key = _recipe_key_from_params(params)
    duplicate = recipe_key in seen_recipe_keys
    exhausted = duplicate and len(seen_recipe_keys) >= _search_space_size(search_space)
    return _RecipeRecord(duplicate=duplicate, exhausted_search_space=exhausted)


def _structured_width_sampling_enabled(search_space: QwenMultiObjectiveSearchSpace) -> bool:
    return _width_pruning_requested(search_space) and bool(search_space.width_group_choices)


def _suggest_adaptive_categorical(
    trial: object,
    state: _AdaptiveSearchWeightState | None,
    dimension: str,
    name: str,
    choices: Sequence[object],
) -> object:
    normalized = tuple(choices)
    if not normalized:
        raise ValueError(f"{name} choices cannot be empty")
    if state is None or not state.enabled_for(dimension) or not hasattr(trial, "suggest_float"):
        return trial.suggest_categorical(name, normalized)
    weights = [
        state.weight(dimension, _adaptive_search_region_label(dimension, choice), choice_count=len(normalized))
        for choice in normalized
    ]
    if sum(weights) <= 0.0:
        return trial.suggest_categorical(name, normalized)
    unit = float(trial.suggest_float(f"{name}__adaptive_weighted_unit", 0.0, 1.0))
    selected = _weighted_choice(normalized, weights, unit)
    _record_trial_adaptive_choice(trial, name, selected)
    return selected


def _suggest_adaptive_indexed_choice(
    trial: object,
    state: _AdaptiveSearchWeightState | None,
    dimension: str,
    name: str,
    choices: Sequence[object],
) -> object:
    normalized = tuple(choices)
    if not normalized:
        raise ValueError(f"{name} choices cannot be empty")
    if state is not None and state.enabled_for(dimension) and hasattr(trial, "suggest_float"):
        weights = [
            state.weight(dimension, _adaptive_search_region_label(dimension, choice), choice_count=len(normalized))
            for choice in normalized
        ]
        if sum(weights) > 0.0:
            unit = float(trial.suggest_float(f"{name}__adaptive_weighted_unit", 0.0, 1.0))
            selected = _weighted_choice(normalized, weights, unit)
            _record_trial_adaptive_choice(trial, name, selected)
            return selected

    index = int(trial.suggest_int(f"{name}__index", 0, len(normalized) - 1))
    selected = normalized[index]
    _record_trial_adaptive_choice(trial, name, selected)
    return selected


def _suggest_adaptive_depth_layer(
    trial: object,
    state: _AdaptiveSearchWeightState | None,
    layer_min: int,
    layer_max: int,
) -> int:
    if layer_max < layer_min:
        raise ValueError("depth layer max cannot be less than min")
    depth_weighting_enabled = state is not None and (
        state.enabled_for("depth_layer") or state.enabled_for("depth_bucket")
    )
    if not depth_weighting_enabled or not hasattr(trial, "suggest_float"):
        return int(trial.suggest_int("depth_layer", layer_min, layer_max))
    choices = tuple(range(int(layer_min), int(layer_max) + 1))
    if not choices:
        raise ValueError("depth layer choices cannot be empty")
    weights: list[float] = []
    for layer in choices:
        layer_weight = state.weight("depth_layer", str(layer), choice_count=len(choices))
        bucket_weight = state.weight("depth_bucket", _adaptive_depth_bucket(layer), choice_count=3)
        weights.append(layer_weight * bucket_weight)
    if sum(weights) <= 0.0:
        return int(trial.suggest_int("depth_layer", layer_min, layer_max))
    unit = float(trial.suggest_float("depth_layer__adaptive_weighted_unit", 0.0, 1.0))
    selected = int(_weighted_choice(choices, weights, unit))
    _record_trial_adaptive_choice(trial, "depth_layer", selected)
    return selected


def _weighted_choice(choices: Sequence[object], weights: Sequence[float], unit: float) -> object:
    total = sum(max(0.0, float(weight)) for weight in weights)
    if total <= 0.0:
        return choices[0]
    threshold = _clamp(unit, 0.0, 1.0) * total
    cumulative = 0.0
    for choice, weight in zip(choices, weights):
        cumulative += max(0.0, float(weight))
        if threshold <= cumulative:
            return choice
    return choices[-1]


def _record_trial_adaptive_choice(trial: object, name: str, value: object) -> None:
    params = getattr(trial, "params", None)
    if isinstance(params, dict):
        params[name] = value
    set_user_attr = getattr(trial, "set_user_attr", None)
    if callable(set_user_attr):
        try:
            set_user_attr(name, value)
        except Exception:
            pass


def _sample_structured_width_params(
    trial: object,
    search_space: QwenMultiObjectiveSearchSpace,
    *,
    adaptive_search_state: _AdaptiveSearchWeightState | None = None,
) -> dict[str, object]:
    depth_count = int(
        _suggest_adaptive_categorical(
            trial,
            adaptive_search_state,
            "depth_removed_count",
            "depth_removed_layer_count",
            tuple(sorted(set(int(count) for count in search_space.depth_layer_counts))),
        )
    )
    depth_layer_max = search_space.depth_layer_max - depth_count + 1
    if depth_layer_max < search_space.depth_layer_min:
        raise ValueError("depth_removed_layer_count exceeds available depth layer range")
    depth_layer = int(
        _suggest_adaptive_depth_layer(
            trial,
            adaptive_search_state,
            search_space.depth_layer_min,
            depth_layer_max,
        )
    )
    depth_layers = tuple(range(depth_layer, depth_layer + depth_count))
    target_ratio_mode = bool(search_space.width_keep_ratios_by_target)
    sampled_width_target_family: str | None = None
    if target_ratio_mode:
        target_choices = _structured_width_target_choices(search_space)
        if not target_choices:
            raise ValueError("target-specific width keep ratio sampling has no enabled target families")
        sampled_width_target_family = str(
            _suggest_adaptive_categorical(
                trial,
                adaptive_search_state,
                "width_target_family",
                "width_target_family",
                target_choices,
            )
        )
        ratio_choices = _width_keep_ratio_choices_for_target(search_space, sampled_width_target_family)
        width_keep_ratio = float(
            _suggest_adaptive_categorical(
                trial,
                adaptive_search_state,
                "width_keep_ratio",
                _width_keep_ratio_param_name(sampled_width_target_family),
                ratio_choices,
            )
        )
        width_keep_ratio_source = "target"
    else:
        width_keep_ratio = float(
            _suggest_adaptive_categorical(
                trial,
                adaptive_search_state,
                "width_keep_ratio",
                "width_keep_ratio",
                tuple(search_space.width_keep_ratios),
            )
        )
        width_keep_ratio_source = "global"
    active_width_targets = (sampled_width_target_family,) if sampled_width_target_family else tuple(search_space.width_targets)
    params: dict[str, object] = {
        "depth_layer": depth_layer,
        "depth_layers": depth_layers,
        "depth_removed_layer_count": depth_count,
        "width_keep_ratio": width_keep_ratio,
        "width_keep_ratio_source": width_keep_ratio_source,
        "width_keep_ratio_target_family": sampled_width_target_family,
        "width_keep_ratio_by_target": {sampled_width_target_family: width_keep_ratio}
        if sampled_width_target_family
        else {},
        "width_targets": active_width_targets,
    }
    if width_keep_ratio < 1.0:
        try:
            structured = _sample_width_group_variables(
                trial,
                search_space,
                width_keep_ratio,
                target_family=sampled_width_target_family,
                adaptive_search_state=adaptive_search_state,
            )
        except DuplicateStructuredWidthSlotSelection as exc:
            exc.partial_params = _duplicate_slot_pruned_params(params, search_space, exc.group_id)
            raise
        params.update(structured)
    else:
        params.update(
            {
                "width_group_ids": (),
                "width_structured": False,
            }
        )
    params["recipe_id"] = _recipe_id(
        depth_layers,
        width_keep_ratio,
        tuple(str(target) for target in params["width_targets"]),
        tuple(str(group_id) for group_id in params.get("width_group_ids", ())),
        width_keep_ratio_source=str(params.get("width_keep_ratio_source", "global")),
        width_keep_ratio_target_family=_optional_string(params.get("width_keep_ratio_target_family")),
    )
    return params


def _sample_width_group_variables(
    trial: object,
    search_space: QwenMultiObjectiveSearchSpace,
    width_keep_ratio: float,
    *,
    target_family: str | None = None,
    adaptive_search_state: _AdaptiveSearchWeightState | None = None,
) -> dict[str, object]:
    if search_space.width_group_search_mode == WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES:
        return _sample_categorical_width_recipe_bundle(
            trial,
            search_space,
            width_keep_ratio,
            target_family=target_family,
        )
    if search_space.width_group_slots_enabled:
        return _sample_width_group_slots(
            trial,
            search_space,
            width_keep_ratio,
            target_family=target_family,
            adaptive_search_state=adaptive_search_state,
        )
    if target_family is None:
        target_choices = _structured_width_target_choices(search_space)
        if not target_choices:
            raise ValueError("structured width sampling has no enabled target families")
        target = str(
            _suggest_adaptive_categorical(
                trial,
                adaptive_search_state,
                "width_target_family",
                "width_target_family",
                target_choices,
            )
        )
    else:
        target = str(target_family)
    target_layer_choices = _structured_width_layer_choices(search_space, target)
    if not target_layer_choices:
        raise ValueError(f"structured width sampling has no groups for target family {target!r}")
    layer_index = int(
        _suggest_adaptive_categorical(
            trial,
            adaptive_search_state,
            "width_group_layer",
            _structured_width_layer_param_name(target),
            target_layer_choices,
        )
    )
    bucket = _structured_width_bucket(search_space, target, layer_index)
    if not bucket:
        raise ValueError(f"structured width sampling has no groups for target={target!r} layer={layer_index}")
    max_groups = _width_group_max_groups_for_target(search_space, target)
    budget = _structured_width_budget(width_keep_ratio, bucket, max_groups)
    group_count = int(budget["realized_group_count"])
    max_group_count = int(budget["group_count_cap"])
    if group_count <= 0 or group_count > max_group_count:
        raise ValueError("structured width group budget produced an invalid group count")
    combination_total = _combination_count(len(bucket), group_count)
    combination_index = int(
        trial.suggest_int(
            _structured_width_group_combo_index_param_name(search_space, target, layer_index, group_count),
            0,
            combination_total - 1,
        )
    )
    selected = _structured_width_group_combination(bucket, group_count, combination_index)
    canonical_selected = _expanded_structured_width_group_ids(selected)
    realized_affected_channels = sum(_structured_width_choice_channel_count(choice) for choice in selected)
    uniform_attention = _uniform_attention_selection_metadata(selected)
    layer_local_attention = _layer_local_attention_selection_metadata(selected)
    global_mlp = _global_mlp_selection_metadata(selected)
    return {
        "width_structured": True,
        "width_target_family": target,
        "width_layer_index": layer_index,
        "width_group_count": len(canonical_selected),
        "width_group_ids": canonical_selected,
        "width_uniform_attention_pruning": bool(uniform_attention),
        "width_uniform_attention": uniform_attention,
        "width_layer_local_attention_pruning": bool(layer_local_attention),
        "width_layer_local_attention": layer_local_attention,
        "width_global_mlp_pruning": bool(global_mlp),
        "width_global_mlp": global_mlp,
        "width_prune_ratio_requested": budget["prune_ratio_requested"],
        "width_budget_total_affected_channels": budget["total_affected_channels"],
        "width_budget_target_affected_channels": budget["target_affected_channels"],
        "width_budget_target_group_count": budget["target_group_count"],
        "width_budget_realized_group_count": len(canonical_selected),
        "width_budget_realized_affected_channels": realized_affected_channels,
        "width_budget_group_count_cap": budget["group_count_cap"],
        "width_budget_cap_applied": bool(budget["cap_applied"]),
        "width_budget_average_group_channels": budget["average_group_channels"],
        "width_group_scores": tuple(choice.score for choice in selected),
        "width_group_score_ranks": tuple(choice.score_rank for choice in selected),
        "width_group_choice_ids": tuple(choice.group_id for choice in selected),
    }


def _sample_width_group_slots(
    trial: object,
    search_space: QwenMultiObjectiveSearchSpace,
    width_keep_ratio: float,
    *,
    target_family: str | None = None,
    adaptive_search_state: _AdaptiveSearchWeightState | None = None,
) -> dict[str, object]:
    target_choices = (str(target_family),) if target_family else _structured_width_target_choices(search_space)
    if not target_choices:
        raise ValueError("structured width slot sampling has no enabled target families")
    available_choices = _structured_width_available_choices(search_space, target_choices)
    if not available_choices:
        raise ValueError("structured width slot sampling has no eligible groups")
    max_groups = _width_group_max_groups_for_targets(search_space, target_choices)
    budget = _structured_width_budget(width_keep_ratio, available_choices, max_groups)
    group_count = int(budget["realized_group_count"])
    max_group_count = int(budget["group_count_cap"])
    if group_count <= 0 or group_count > max_group_count:
        raise ValueError("structured width slot budget produced an invalid group count")

    selected_by_id: dict[str, QwenStructuredWidthGroupChoice] = {}
    selected_count_by_target: dict[str, int] = {}
    slot_details: list[dict[str, object]] = []
    for slot_index in range(group_count):
        slot = _padded_structured_width_slot(search_space, slot_index + 1)
        remaining_target_choices = _structured_width_remaining_target_choices(
            search_space,
            target_choices,
            selected_count_by_target,
            selected_by_id,
        )
        if not remaining_target_choices:
            if selected_by_id:
                break
            raise ValueError(f"structured width slot {slot} has no target family with remaining capacity")
        if target_family:
            target = str(target_family)
        else:
            target = str(
                _suggest_adaptive_indexed_choice(
                    trial,
                    adaptive_search_state,
                    "width_target_family",
                    _structured_width_slot_target_param_name(slot),
                    remaining_target_choices,
                )
            )
        layer_choices = _structured_width_remaining_layer_choices(search_space, target, selected_by_id)
        if not layer_choices:
            raise ValueError(f"structured width slot {slot} has no remaining layers for target family {target!r}")
        layer_index = int(
            _suggest_adaptive_indexed_choice(
                trial,
                adaptive_search_state,
                "width_group_layer",
                _structured_width_slot_layer_param_name(slot, target),
                layer_choices,
            )
        )
        bucket = _structured_width_remaining_bucket(search_space, target, layer_index, selected_by_id)
        if not bucket:
            raise ValueError(f"structured width slot {slot} has no remaining groups for target={target!r} layer={layer_index}")
        group_id = str(
            _suggest_adaptive_indexed_choice(
                trial,
                None,
                "width_group_id",
                _structured_width_slot_group_param_name(search_space, slot, target, layer_index),
                tuple(choice.group_id for choice in bucket),
            )
        )
        if group_id in selected_by_id:
            raise DuplicateStructuredWidthSlotSelection(group_id)
        selected = next((choice for choice in bucket if choice.group_id == group_id), None)
        if selected is None:
            raise ValueError(f"structured width slot {slot} selected unknown group: {group_id}")
        selected_by_id[group_id] = selected
        selected_count_by_target[target] = selected_count_by_target.get(target, 0) + 1
        slot_details.append(
            {
                "slot": int(slot_index + 1),
                "target_family": target,
                "layer_index": layer_index,
                "group_id": group_id,
            }
        )

    selected_groups = tuple(sorted(selected_by_id.values(), key=lambda choice: choice.ordinal))
    canonical_selected = _expanded_structured_width_group_ids(selected_groups)
    realized_affected_channels = sum(_structured_width_choice_channel_count(choice) for choice in selected_groups)
    selected_targets = tuple(sorted({choice.target for choice in selected_groups}))
    selected_layers = tuple(sorted({choice.layer_index for choice in selected_groups}))
    uniform_attention = _uniform_attention_selection_metadata(selected_groups)
    layer_local_attention = _layer_local_attention_selection_metadata(selected_groups)
    global_mlp = _global_mlp_selection_metadata(selected_groups)
    return {
        "width_structured": True,
        "width_group_slots_enabled": True,
        "width_group_slot_count": len(selected_groups),
        "width_group_slots": tuple(slot_details),
        "width_target_family": selected_targets[0] if len(selected_targets) == 1 else "multiple",
        "width_layer_index": selected_layers[0] if len(selected_layers) == 1 else None,
        "width_group_count": len(canonical_selected),
        "width_group_ids": canonical_selected,
        "width_uniform_attention_pruning": bool(uniform_attention),
        "width_uniform_attention": uniform_attention,
        "width_layer_local_attention_pruning": bool(layer_local_attention),
        "width_layer_local_attention": layer_local_attention,
        "width_global_mlp_pruning": bool(global_mlp),
        "width_global_mlp": global_mlp,
        "width_prune_ratio_requested": budget["prune_ratio_requested"],
        "width_budget_total_affected_channels": budget["total_affected_channels"],
        "width_budget_target_affected_channels": budget["target_affected_channels"],
        "width_budget_target_group_count": budget["target_group_count"],
        "width_budget_realized_group_count": len(canonical_selected),
        "width_budget_realized_affected_channels": realized_affected_channels,
        "width_budget_group_count_cap": budget["group_count_cap"],
        "width_budget_cap_applied": bool(budget["cap_applied"]),
        "width_budget_average_group_channels": budget["average_group_channels"],
        "width_group_scores": tuple(choice.score for choice in selected_groups),
        "width_group_score_ranks": tuple(choice.score_rank for choice in selected_groups),
        "width_group_choice_ids": tuple(choice.group_id for choice in selected_groups),
    }


def _sample_categorical_width_recipe_bundle(
    trial: object,
    search_space: QwenMultiObjectiveSearchSpace,
    width_keep_ratio: float,
    *,
    target_family: str | None = None,
) -> dict[str, object]:
    bundles = search_space.width_recipe_bundles or _categorical_width_recipe_bundle_catalog(search_space)
    target_choices = (str(target_family),) if target_family else _structured_width_target_choices(search_space)
    if not target_choices:
        raise ValueError("categorical width recipe sampling has no enabled target families")
    available_choices = _structured_width_available_choices(search_space, target_choices)
    if not available_choices:
        raise ValueError("categorical width recipe sampling has no eligible groups")
    max_groups = _width_group_max_groups_for_targets(search_space, target_choices)
    budget = _structured_width_budget(width_keep_ratio, available_choices, max_groups)
    group_count = int(budget["realized_group_count"])
    if not bundles:
        raise ValueError("categorical width recipe sampling has no prefiltered bundles")
    choices_by_id = _width_recipe_choice_index(search_space)
    eligible = _eligible_categorical_width_recipe_bundles(
        search_space,
        bundles,
        target_choices,
        group_count,
        choices_by_id=choices_by_id,
    )
    if not eligible:
        raise ValueError(
            "categorical width recipe sampling has no eligible prefiltered bundles for "
            f"targets={','.join(target_choices)} group_count={group_count}"
        )
    by_trait: dict[str, list[QwenCategoricalWidthRecipeBundle]] = {}
    for bundle in eligible:
        by_trait.setdefault(bundle.trait_key, []).append(bundle)
    context_key = _categorical_width_recipe_context_key(target_choices, group_count)
    context_token = _stable_short_token(context_key)
    trait_choices = tuple(sorted(by_trait))
    trait_param = f"width_recipe_trait_key__context_{context_token}"
    trait_key = str(trial.suggest_categorical(trait_param, trait_choices))
    bundle_choices = tuple(sorted((bundle.recipe_id for bundle in by_trait[trait_key])))
    bundle_id_param = f"width_recipe_bundle_id__context_{context_token}__trait_{_stable_short_token(trait_key)}"
    selected_bundle_id = str(trial.suggest_categorical(bundle_id_param, bundle_choices))
    selected = next(bundle for bundle in by_trait[trait_key] if bundle.recipe_id == selected_bundle_id)
    selected_groups = _width_recipe_bundle_choices(search_space, selected, choices_by_id=choices_by_id)
    uniform_attention = _uniform_attention_selection_metadata(selected_groups)
    layer_local_attention = _layer_local_attention_selection_metadata(selected_groups)
    global_mlp = _global_mlp_selection_metadata(selected_groups)
    selected_targets = tuple(sorted({choice.target for choice in selected_groups}))
    selected_layers = tuple(sorted({choice.layer_index for choice in selected_groups}))
    slot_details = tuple(
        {
            "slot": index + 1,
            "target_family": choice.target,
            "layer_index": choice.layer_index,
            "group_id": choice.group_id,
        }
        for index, choice in enumerate(selected_groups)
    )
    return {
        "width_structured": True,
        "width_group_search_mode": WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES,
        "width_recipe_bundle_id": selected.recipe_id,
        "width_recipe_trait_key": selected.trait_key,
        "width_recipe_context": context_key,
        "width_recipe_target_family": selected.target_family,
        "width_recipe_layer_bucket": selected.layer_bucket,
        "width_recipe_attention_mode": selected.attention_mode,
        "width_recipe_score_bucket": selected.score_bucket,
        "width_recipe_affected_channel_bucket": selected.affected_channel_bucket,
        "width_group_slots_enabled": True,
        "width_group_slot_count": len(selected.width_group_choice_ids),
        "width_group_slots": slot_details,
        "width_target_family": selected_targets[0] if len(selected_targets) == 1 else "multiple",
        "width_layer_index": selected_layers[0] if len(selected_layers) == 1 else None,
        "width_group_count": len(selected.width_group_ids),
        "width_group_ids": selected.width_group_ids,
        "width_uniform_attention_pruning": bool(uniform_attention),
        "width_uniform_attention": uniform_attention,
        "width_layer_local_attention_pruning": bool(layer_local_attention),
        "width_layer_local_attention": layer_local_attention,
        "width_global_mlp_pruning": bool(global_mlp),
        "width_global_mlp": global_mlp,
        "width_prune_ratio_requested": budget["prune_ratio_requested"],
        "width_budget_total_affected_channels": budget["total_affected_channels"],
        "width_budget_target_affected_channels": budget["target_affected_channels"],
        "width_budget_target_group_count": budget["target_group_count"],
        "width_budget_realized_group_count": len(selected.width_group_choice_ids),
        "width_budget_realized_affected_channels": selected.affected_channel_count,
        "width_budget_group_count_cap": budget["group_count_cap"],
        "width_budget_cap_applied": bool(budget["cap_applied"]),
        "width_budget_average_group_channels": budget["average_group_channels"],
        "width_group_scores": selected.width_group_scores,
        "width_group_score_ranks": selected.width_group_score_ranks,
        "width_group_choice_ids": selected.width_group_choice_ids,
    }


def _categorical_width_recipe_context_key(target_choices: Sequence[str], group_count: int) -> str:
    targets = ",".join(sorted(str(target) for target in target_choices))
    return f"targets={targets}|groups={int(group_count)}"


def _categorical_width_recipe_contexts(
    search_space: QwenMultiObjectiveSearchSpace,
) -> tuple[tuple[tuple[str, ...], int], ...]:
    if search_space.width_group_search_mode != WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES:
        return ()
    contexts: dict[str, tuple[tuple[str, ...], int]] = {}
    if search_space.width_keep_ratios_by_target:
        target_sets = tuple((target,) for target in _structured_width_target_choices(search_space))
        ratio_sets = {
            target_set: _width_keep_ratio_choices_for_target(search_space, target_set[0])
            for target_set in target_sets
        }
    else:
        target_sets = (_structured_width_target_choices(search_space),)
        ratio_sets = {target_sets[0]: tuple(float(ratio) for ratio in search_space.width_keep_ratios)}
    for target_set, ratios in ratio_sets.items():
        if not target_set:
            continue
        available_choices = _structured_width_available_choices(search_space, target_set)
        if not available_choices:
            continue
        max_groups = _width_group_max_groups_for_targets(search_space, target_set)
        for ratio in ratios:
            if float(ratio) >= 1.0:
                continue
            budget = _structured_width_budget(float(ratio), available_choices, max_groups)
            group_count = int(budget["realized_group_count"])
            if group_count <= 0:
                continue
            key = _categorical_width_recipe_context_key(target_set, group_count)
            contexts[key] = (tuple(str(target) for target in target_set), group_count)
    return tuple(contexts[key] for key in sorted(contexts))


def _eligible_categorical_width_recipe_bundles(
    search_space: QwenMultiObjectiveSearchSpace,
    bundles: Sequence[QwenCategoricalWidthRecipeBundle],
    target_choices: Sequence[str],
    group_count: int,
    *,
    choices_by_id: Mapping[str, QwenStructuredWidthGroupChoice] | None = None,
) -> tuple[QwenCategoricalWidthRecipeBundle, ...]:
    if choices_by_id is None:
        choices_by_id = _width_recipe_choice_index(search_space)
    return tuple(
        bundle
        for bundle in bundles
        if _categorical_bundle_is_eligible(
            bundle,
            target_choices,
            group_count,
            search_space,
            choices_by_id=choices_by_id,
        )
    )


def _validate_categorical_width_recipe_contexts(search_space: QwenMultiObjectiveSearchSpace) -> None:
    if search_space.width_group_search_mode != WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES:
        return
    if not search_space.width_group_choices:
        return
    bundles = search_space.width_recipe_bundles or _categorical_width_recipe_bundle_catalog(search_space)
    if not bundles and any(float(ratio) < 1.0 for ratio in _all_width_keep_ratios(search_space)):
        raise ValueError("categorical width recipe sampling has no prefiltered bundles")
    for target_choices, group_count in _categorical_width_recipe_contexts(search_space):
        eligible = _eligible_categorical_width_recipe_bundles(search_space, bundles, target_choices, group_count)
        if not eligible:
            context = _categorical_width_recipe_context_key(target_choices, group_count)
            raise ValueError(f"categorical width recipe catalog has no valid bundles for {context}")


def _categorical_bundle_is_eligible(
    bundle: QwenCategoricalWidthRecipeBundle,
    target_choices: Sequence[str],
    group_count: int,
    search_space: QwenMultiObjectiveSearchSpace,
    *,
    choices_by_id: Mapping[str, QwenStructuredWidthGroupChoice] | None = None,
) -> bool:
    if len(bundle.width_group_choice_ids) != int(group_count):
        return False
    target_set = set(str(target) for target in target_choices)
    choices = _width_recipe_bundle_choices(search_space, bundle, choices_by_id=choices_by_id)
    bundle_targets = {choice.target for choice in choices}
    if not bundle_targets or not bundle_targets.issubset(target_set):
        return False
    return _width_recipe_bundle_respects_target_caps(search_space, choices)


def _categorical_width_recipe_bundle_catalog(
    search_space: QwenMultiObjectiveSearchSpace,
) -> tuple[QwenCategoricalWidthRecipeBundle, ...]:
    target_choices = _structured_width_target_choices(search_space)
    choices = _structured_width_available_choices(search_space, target_choices)
    if not choices:
        return ()
    layer_buckets = _width_recipe_layer_bucket_map(choices)
    candidates = _ranked_width_recipe_catalog_candidates(search_space, choices)
    max_groups = min(
        max(1, _width_group_max_groups_for_targets(search_space, target_choices)),
        len(candidates),
    )
    hard_cap = max(1, int(search_space.width_recipe_bundle_catalog_hard_cap))
    target_count = min(max(1, int(search_space.width_recipe_bundle_catalog_target)), hard_cap)
    seen: set[tuple[str, ...]] = set()
    bundles: list[QwenCategoricalWidthRecipeBundle] = []
    for group_count in range(1, max_groups + 1):
        for selected in itertools.combinations(candidates, group_count):
            if len(bundles) >= target_count:
                break
            if not _width_recipe_bundle_respects_target_caps(search_space, selected):
                continue
            if not _width_recipe_bundle_is_non_overlapping(selected):
                continue
            key = tuple(sorted(choice.group_id for choice in selected))
            if key in seen:
                continue
            seen.add(key)
            bundles.append(_width_recipe_bundle_from_choices(search_space, selected, layer_buckets=layer_buckets))
        if len(bundles) >= target_count:
            break
    return tuple(bundles)


def _ranked_width_recipe_catalog_candidates(
    search_space: QwenMultiObjectiveSearchSpace,
    choices: Sequence[QwenStructuredWidthGroupChoice],
) -> tuple[QwenStructuredWidthGroupChoice, ...]:
    strata: dict[str, list[QwenStructuredWidthGroupChoice]] = {}
    layer_buckets = _width_recipe_layer_bucket_map(choices)
    trait_keys = {
        choice.group_id: _width_recipe_choice_trait_key(choice, choices, layer_buckets=layer_buckets)
        for choice in choices
    }
    for choice in choices:
        strata.setdefault(trait_keys[choice.group_id], []).append(choice)
    selected: list[QwenStructuredWidthGroupChoice] = []
    per_stratum = max(1, int(search_space.width_recipe_bundle_per_stratum_limit))
    for trait_key in sorted(strata):
        bucket = strata[trait_key]
        bucket = sorted(
            bucket,
            key=lambda choice: _width_recipe_catalog_rank_key(search_space, trait_key, choice),
        )
        selected.extend(bucket[:per_stratum])
    return tuple(
        sorted(
            selected,
            key=lambda choice: _width_recipe_catalog_rank_key(
                search_space,
                trait_keys[choice.group_id],
                choice,
            ),
        )
    )


def _width_recipe_catalog_rank_key(
    search_space: QwenMultiObjectiveSearchSpace,
    trait_key: str,
    choice: QwenStructuredWidthGroupChoice,
) -> tuple[object, ...]:
    if search_space.width_recipe_bundle_ranked_selection_enabled and (
        choice.score_rank is not None or choice.score is not None
    ):
        score_rank = int(choice.score_rank) if choice.score_rank is not None else 10**9
        score = -float(choice.score) if choice.score is not None else 0.0
        return (score_rank, score, choice.ordinal, choice.group_id)
    return (_stable_hash_int(f"{search_space.width_recipe_bundle_catalog_seed}:{trait_key}:{choice.group_id}"), choice.group_id)


def _width_recipe_bundle_from_choices(
    search_space: QwenMultiObjectiveSearchSpace,
    selected: Sequence[QwenStructuredWidthGroupChoice],
    *,
    layer_buckets: Mapping[int, str] | None = None,
) -> QwenCategoricalWidthRecipeBundle:
    ordered = tuple(sorted(selected, key=lambda choice: choice.ordinal))
    target_family = _width_recipe_bundle_target_family(ordered)
    layer_indices = tuple(sorted({int(choice.layer_index) for choice in ordered}))
    trait_parts = {
        "target": target_family,
        "layer": _width_recipe_bundle_layer_bucket(search_space, ordered, layer_buckets=layer_buckets),
        "attention": _width_recipe_bundle_attention_mode(ordered),
        "score": _width_recipe_bundle_score_bucket(ordered),
        "channels": _width_recipe_bundle_affected_channel_bucket(ordered),
    }
    trait_key = "|".join(f"{key}={value}" for key, value in trait_parts.items())
    choice_ids = tuple(choice.group_id for choice in ordered)
    width_group_ids = _expanded_structured_width_group_ids(ordered)
    recipe_id = f"width_bundle:{_stable_short_token('|'.join(choice_ids))}"
    return QwenCategoricalWidthRecipeBundle(
        recipe_id=recipe_id,
        trait_key=trait_key,
        target_family=target_family,
        layer_bucket=trait_parts["layer"],
        layer_indices=layer_indices,
        attention_mode=trait_parts["attention"],
        score_bucket=trait_parts["score"],
        affected_channel_bucket=trait_parts["channels"],
        width_group_choice_ids=choice_ids,
        width_group_ids=width_group_ids,
        affected_channel_count=sum(_structured_width_choice_channel_count(choice) for choice in ordered),
        width_group_scores=tuple(choice.score for choice in ordered),
        width_group_score_ranks=tuple(choice.score_rank for choice in ordered),
    )


def _width_recipe_choice_trait_key(
    choice: QwenStructuredWidthGroupChoice,
    all_choices: Sequence[QwenStructuredWidthGroupChoice],
    *,
    layer_buckets: Mapping[int, str] | None = None,
) -> str:
    metadata = dict(choice.metadata)
    if layer_buckets is None:
        layer_bucket = _width_recipe_layer_bucket(choice.layer_index, all_choices)
    else:
        layer_bucket = _width_recipe_layer_bucket_from_map(choice.layer_index, layer_buckets)
    return "|".join(
        (
            f"target={choice.target}",
            f"layer={layer_bucket}",
            f"attention={_width_recipe_choice_attention_mode(choice)}",
            f"score={_width_recipe_choice_score_bucket(choice)}",
            f"channels={_width_recipe_affected_channel_bucket(_structured_width_choice_channel_count(choice))}",
            f"mode={metadata.get('attention_choice_mode', '')}",
        )
    )


def _width_recipe_bundle_choices(
    search_space: QwenMultiObjectiveSearchSpace,
    bundle: QwenCategoricalWidthRecipeBundle,
    *,
    choices_by_id: Mapping[str, QwenStructuredWidthGroupChoice] | None = None,
) -> tuple[QwenStructuredWidthGroupChoice, ...]:
    by_id = choices_by_id if choices_by_id is not None else _width_recipe_choice_index(search_space)
    return tuple(by_id[group_id] for group_id in bundle.width_group_choice_ids if group_id in by_id)


def _width_recipe_choice_index(
    search_space: QwenMultiObjectiveSearchSpace,
) -> dict[str, QwenStructuredWidthGroupChoice]:
    return {choice.group_id: choice for choice in search_space.width_group_choices}


def _width_recipe_bundle_target_family(choices: Sequence[QwenStructuredWidthGroupChoice]) -> str:
    targets = sorted({choice.target for choice in choices})
    return targets[0] if len(targets) == 1 else "multiple"


def _width_recipe_bundle_layer_bucket(
    search_space: QwenMultiObjectiveSearchSpace,
    choices: Sequence[QwenStructuredWidthGroupChoice],
    *,
    layer_buckets: Mapping[int, str] | None = None,
) -> str:
    if layer_buckets is None:
        layer_buckets = _width_recipe_layer_bucket_map(search_space.width_group_choices)
    buckets = sorted({_width_recipe_layer_bucket_from_map(choice.layer_index, layer_buckets) for choice in choices})
    return buckets[0] if len(buckets) == 1 else "mixed"


def _width_recipe_layer_bucket_map(
    all_choices: Sequence[QwenStructuredWidthGroupChoice],
) -> dict[int, str]:
    layers = sorted({int(choice.layer_index) for choice in all_choices if int(choice.layer_index) >= 0})
    if not layers:
        return {}
    last_position = max(1, len(layers) - 1)
    buckets: dict[int, str] = {}
    for position, layer in enumerate(layers):
        ratio = position / last_position
        if ratio < 1 / 3:
            buckets[layer] = "early"
        elif ratio < 2 / 3:
            buckets[layer] = "middle"
        else:
            buckets[layer] = "late"
    return buckets


def _width_recipe_layer_bucket_from_map(
    layer_index: int,
    layer_buckets: Mapping[int, str],
) -> str:
    layer = int(layer_index)
    if layer < 0:
        return "global"
    return str(layer_buckets.get(layer, "unknown"))


def _width_recipe_layer_bucket(
    layer_index: int,
    all_choices: Sequence[QwenStructuredWidthGroupChoice],
) -> str:
    if int(layer_index) < 0:
        return "global"
    layers = sorted({int(choice.layer_index) for choice in all_choices if int(choice.layer_index) >= 0})
    if not layers:
        return "unknown"
    position = layers.index(int(layer_index)) if int(layer_index) in layers else 0
    ratio = position / max(1, len(layers) - 1)
    if ratio < 1 / 3:
        return "early"
    if ratio < 2 / 3:
        return "middle"
    return "late"


def _width_recipe_bundle_attention_mode(choices: Sequence[QwenStructuredWidthGroupChoice]) -> str:
    modes = sorted({_width_recipe_choice_attention_mode(choice) for choice in choices})
    return modes[0] if len(modes) == 1 else "mixed"


def _width_recipe_choice_attention_mode(choice: QwenStructuredWidthGroupChoice) -> str:
    metadata = dict(choice.metadata)
    if bool(metadata.get("uniform_attention")):
        return "uniform_all_layer_attention"
    if bool(metadata.get("layer_local_attention")):
        return "gqa_layer_local_attention"
    if bool(metadata.get("global_mlp")):
        return "global_mlp"
    if choice.target == "self_attn":
        return "raw_attention"
    return "none"


def _width_recipe_bundle_score_bucket(choices: Sequence[QwenStructuredWidthGroupChoice]) -> str:
    buckets = sorted({_width_recipe_choice_score_bucket(choice) for choice in choices})
    return buckets[0] if len(buckets) == 1 else "mixed"


def _width_recipe_choice_score_bucket(choice: QwenStructuredWidthGroupChoice) -> str:
    if choice.score_rank is None:
        return "unranked"
    rank = int(choice.score_rank)
    if rank <= 8:
        return "top"
    if rank <= 32:
        return "middle"
    return "tail"


def _width_recipe_bundle_affected_channel_bucket(choices: Sequence[QwenStructuredWidthGroupChoice]) -> str:
    return _width_recipe_affected_channel_bucket(sum(_structured_width_choice_channel_count(choice) for choice in choices))


def _width_recipe_affected_channel_bucket(channel_count: int) -> str:
    count = int(channel_count)
    if count <= 1:
        return "single"
    if count <= 8:
        return "small"
    if count <= 64:
        return "medium"
    return "large"


def _width_recipe_bundle_respects_target_caps(
    search_space: QwenMultiObjectiveSearchSpace,
    choices: Sequence[QwenStructuredWidthGroupChoice],
) -> bool:
    counts: dict[str, int] = {}
    for choice in choices:
        counts[choice.target] = counts.get(choice.target, 0) + 1
    return all(count <= _width_group_max_groups_for_target(search_space, target) for target, count in counts.items())


def _width_recipe_bundle_is_non_overlapping(choices: Sequence[QwenStructuredWidthGroupChoice]) -> bool:
    selected: set[str] = set()
    for choice in choices:
        group_ids = set(_structured_width_choice_group_ids(choice))
        if selected & group_ids:
            return False
        selected.update(group_ids)
    return True


def _width_recipe_bundle_catalog_summary(search_space: QwenMultiObjectiveSearchSpace) -> dict[str, object]:
    enabled = search_space.width_group_search_mode == WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES
    bundles = search_space.width_recipe_bundles or (
        _categorical_width_recipe_bundle_catalog(search_space)
        if enabled
        else ()
    )
    target_choices = _structured_width_target_choices(search_space) if enabled else ()
    raw_choices = _structured_width_available_choices(search_space, target_choices) if target_choices else ()
    candidates = _ranked_width_recipe_catalog_candidates(search_space, raw_choices) if raw_choices else ()
    contexts = _categorical_width_recipe_contexts(search_space) if enabled else ()
    by_trait: dict[str, int] = {}
    by_target: dict[str, int] = {}
    raw_strata: dict[str, int] = {}
    raw_layer_buckets = _width_recipe_layer_bucket_map(raw_choices)
    for bundle in bundles:
        by_trait[bundle.trait_key] = by_trait.get(bundle.trait_key, 0) + 1
        by_target[bundle.target_family] = by_target.get(bundle.target_family, 0) + 1
    for choice in raw_choices:
        trait_key = _width_recipe_choice_trait_key(choice, raw_choices, layer_buckets=raw_layer_buckets)
        raw_strata[trait_key] = raw_strata.get(trait_key, 0) + 1
    choices_by_id = _width_recipe_choice_index(search_space) if enabled else {}
    context_counts = {
        _categorical_width_recipe_context_key(targets, group_count): len(
            _eligible_categorical_width_recipe_bundles(
                search_space,
                bundles,
                targets,
                group_count,
                choices_by_id=choices_by_id,
            )
        )
        for targets, group_count in contexts
    }
    target_count = min(
        max(1, int(search_space.width_recipe_bundle_catalog_target)),
        max(1, int(search_space.width_recipe_bundle_catalog_hard_cap)),
    )
    target_reached = bool(enabled and len(bundles) >= target_count)
    if target_reached:
        warnings.warn(
            "categorical width recipe bundle catalog reached its configured target; "
            "NSGA-II may undersample the bounded nominal space unless the target/per-stratum limits are tuned",
            RuntimeWarning,
            stacklevel=2,
        )
    return {
        "enabled": enabled,
        "mode": search_space.width_group_search_mode,
        "seed": int(search_space.width_recipe_bundle_catalog_seed),
        "target": int(search_space.width_recipe_bundle_catalog_target),
        "hard_cap": int(search_space.width_recipe_bundle_catalog_hard_cap),
        "per_stratum_limit": int(search_space.width_recipe_bundle_per_stratum_limit),
        "ranked_selection_enabled": bool(search_space.width_recipe_bundle_ranked_selection_enabled),
        "discovered_choice_count": len(raw_choices),
        "post_stratum_candidate_count": len(candidates),
        "bundle_count": len(bundles),
        "trait_count": len(by_trait),
        "context_count": len(contexts),
        "catalog_target_reached": target_reached,
        "catalog_hard_cap_reached": bool(
            enabled and len(bundles) >= int(search_space.width_recipe_bundle_catalog_hard_cap)
        ),
        "bundle_count_by_target": by_target,
        "bundle_count_by_context": context_counts,
        "largest_strata": [
            {"trait_key": trait_key, "choice_count": count}
            for trait_key, count in sorted(raw_strata.items(), key=lambda item: (-item[1], item[0]))[:20]
        ],
        "top_traits": [
            {"trait_key": trait_key, "bundle_count": count}
            for trait_key, count in sorted(by_trait.items(), key=lambda item: (-item[1], item[0]))[:20]
        ],
    }


def _width_recipe_bundle_catalog_payload(
    search_space: QwenMultiObjectiveSearchSpace,
) -> tuple[Mapping[str, object], ...]:
    if search_space.width_group_search_mode != WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES:
        return ()
    bundles = search_space.width_recipe_bundles or _categorical_width_recipe_bundle_catalog(search_space)
    return tuple(bundle.to_dict() for bundle in bundles)


def _stable_short_token(value: str, length: int = 12) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _stable_hash_int(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)


def _duplicate_slot_pruned_params(
    params: Mapping[str, object],
    search_space: QwenMultiObjectiveSearchSpace,
    duplicate_group_id: str,
) -> dict[str, object]:
    pruned = dict(params)
    max_groups = _width_group_max_groups_for_targets(search_space, _structured_width_target_choices(search_space))
    pruned.update(
        {
            "width_structured": True,
            "width_group_slots_enabled": True,
            "width_group_ids": (),
            "width_group_count": 0,
            "width_group_slot_count": int(max_groups),
            "width_group_slots": (),
            "width_target_family": "duplicate_slot_sample",
            "width_layer_index": None,
            "width_duplicate_slot_group_id": str(duplicate_group_id),
            "width_budget_realized_group_count": 0,
            "width_budget_realized_affected_channels": 0,
            "width_budget_group_count_cap": int(max_groups),
            "width_budget_cap_applied": False,
        }
    )
    pruned["recipe_id"] = (
        f"{_recipe_id(_depth_layers_from_params(pruned), float(pruned['width_keep_ratio']), tuple(str(target) for target in pruned['width_targets']))}"
        f"|duplicate_slot={duplicate_group_id}"
    )
    return pruned


def _structured_width_available_choices(
    search_space: QwenMultiObjectiveSearchSpace,
    target_choices: Sequence[str],
) -> tuple[QwenStructuredWidthGroupChoice, ...]:
    target_set = {target for target in target_choices if _width_group_max_groups_for_target(search_space, target) > 0}
    lower = search_space.width_group_layer_min
    upper = search_space.width_group_layer_max
    return tuple(
        sorted(
            (
                choice
                for choice in search_space.width_group_choices
                if choice.target in target_set
                and (
                    choice.layer_index < 0
                    or ((lower is None or choice.layer_index >= lower) and (upper is None or choice.layer_index <= upper))
                )
            ),
            key=lambda item: item.ordinal,
        )
    )


def _structured_width_budget(
    width_keep_ratio: float,
    bucket: Sequence[QwenStructuredWidthGroupChoice],
    max_groups_per_trial: int,
) -> dict[str, object]:
    if not bucket:
        raise ValueError("structured width budget requires a non-empty bucket")
    if max_groups_per_trial <= 0:
        raise ValueError("structured width budget cap must be positive")
    prune_ratio = max(0.0, min(1.0, 1.0 - float(width_keep_ratio)))
    total_affected_channels = sum(_structured_width_choice_channel_count(choice) for choice in bucket)
    target_affected_channels = (
        max(1, _ceil_width_budget_channels(prune_ratio * total_affected_channels)) if prune_ratio > 0 else 0
    )
    average_group_channels = total_affected_channels / len(bucket)
    target_group_count = 0
    if target_affected_channels > 0:
        target_group_count = max(1, math.ceil(target_affected_channels / average_group_channels))
    group_count_cap = min(int(max_groups_per_trial), len(bucket))
    realized_group_count = min(max(1, target_group_count), group_count_cap) if target_group_count > 0 else 0
    return {
        "prune_ratio_requested": prune_ratio,
        "total_affected_channels": total_affected_channels,
        "target_affected_channels": target_affected_channels,
        "target_group_count": target_group_count,
        "realized_group_count": realized_group_count,
        "group_count_cap": group_count_cap,
        "cap_applied": target_group_count > group_count_cap,
        "average_group_channels": average_group_channels,
    }


def _ceil_width_budget_channels(value: float) -> int:
    rounded = round(float(value), 9)
    return math.ceil(rounded)


def _structured_width_choice_channel_count(choice: QwenStructuredWidthGroupChoice) -> int:
    return max(1, int(getattr(choice, "affected_channel_count", 1) or 1))


def _structured_width_choice_group_ids(choice: QwenStructuredWidthGroupChoice) -> tuple[str, ...]:
    expanded = tuple(str(group_id) for group_id in getattr(choice, "expanded_group_ids", ()) or () if str(group_id))
    return expanded or (str(choice.group_id),)


def _expanded_structured_width_group_ids(choices: Sequence[QwenStructuredWidthGroupChoice]) -> tuple[str, ...]:
    expanded: list[str] = []
    for choice in sorted(choices, key=lambda item: item.ordinal):
        expanded.extend(_structured_width_choice_group_ids(choice))
    return tuple(dict.fromkeys(expanded))


def _uniform_attention_selection_metadata(choices: Sequence[QwenStructuredWidthGroupChoice]) -> dict[str, object]:
    uniform_choices = [choice for choice in choices if bool(dict(choice.metadata).get("uniform_attention"))]
    if not uniform_choices:
        return {}
    heads_removed = sorted(
        {
            int(dict(choice.metadata).get("heads_removed_per_layer", 0))
            for choice in uniform_choices
            if int(dict(choice.metadata).get("heads_removed_per_layer", 0)) > 0
        }
    )
    expanded_ids = _expanded_structured_width_group_ids(uniform_choices)
    return {
        "mode": "uniform_all_layer_attention_heads",
        "heads_removed_per_layer": heads_removed[0] if len(heads_removed) == 1 else heads_removed,
        "pattern_ids": tuple(choice.group_id for choice in uniform_choices),
        "expanded_group_count": len(expanded_ids),
        "expanded_group_ids": expanded_ids,
        "selection_strategy": ",".join(
            sorted({str(dict(choice.metadata).get("selection_strategy", "")) for choice in uniform_choices})
        ),
        "kv_handling": ",".join(sorted({str(dict(choice.metadata).get("kv_handling", "")) for choice in uniform_choices})),
    }


def _layer_local_attention_selection_metadata(choices: Sequence[QwenStructuredWidthGroupChoice]) -> dict[str, object]:
    layer_local_choices = [choice for choice in choices if bool(dict(choice.metadata).get("layer_local_attention"))]
    if not layer_local_choices:
        return {}
    expanded_ids = _expanded_structured_width_group_ids(layer_local_choices)
    return {
        "mode": "layer_local_structural_attention",
        "choice_modes": tuple(
            sorted({str(dict(choice.metadata).get("attention_choice_mode", "")) for choice in layer_local_choices})
        ),
        "pattern_ids": tuple(choice.group_id for choice in layer_local_choices),
        "layers": tuple(sorted({int(choice.layer_index) for choice in layer_local_choices})),
        "heads_removed": tuple(
            int(dict(choice.metadata).get("heads_removed", 0))
            for choice in layer_local_choices
            if int(dict(choice.metadata).get("heads_removed", 0)) > 0
        ),
        "expanded_group_count": len(expanded_ids),
        "expanded_group_ids": expanded_ids,
        "selection_strategy": ",".join(
            sorted({str(dict(choice.metadata).get("selection_strategy", "")) for choice in layer_local_choices})
        ),
        "kv_handling": ",".join(
            sorted({str(dict(choice.metadata).get("kv_handling", "")) for choice in layer_local_choices})
        ),
    }


def _global_mlp_selection_metadata(choices: Sequence[QwenStructuredWidthGroupChoice]) -> dict[str, object]:
    global_mlp_choices = [choice for choice in choices if bool(dict(choice.metadata).get("global_mlp"))]
    if not global_mlp_choices:
        return {}
    expanded_ids = _expanded_structured_width_group_ids(global_mlp_choices)
    channels_per_layer = tuple(
        int(dict(choice.metadata).get("channels_removed_per_layer", 0))
        for choice in global_mlp_choices
        if int(dict(choice.metadata).get("channels_removed_per_layer", 0)) > 0
    )
    layer_counts = tuple(
        int(dict(choice.metadata).get("layer_count", 0))
        for choice in global_mlp_choices
        if int(dict(choice.metadata).get("layer_count", 0)) > 0
    )
    return {
        "mode": "global_uniform_intermediate_size",
        "pattern_ids": tuple(choice.group_id for choice in global_mlp_choices),
        "expanded_group_count": len(expanded_ids),
        "expanded_group_ids": expanded_ids,
        "channels_removed_per_layer": sum(channels_per_layer),
        "pattern_channels_removed_per_layer": channels_per_layer,
        "layer_count": layer_counts[0] if len(set(layer_counts)) == 1 else layer_counts,
        "selection_strategy": ",".join(
            sorted({str(dict(choice.metadata).get("selection_strategy", "")) for choice in global_mlp_choices})
        ),
    }


def _structured_width_remaining_target_choices(
    search_space: QwenMultiObjectiveSearchSpace,
    target_choices: Sequence[str],
    selected_count_by_target: Mapping[str, int],
    selected_by_id: Mapping[str, QwenStructuredWidthGroupChoice],
) -> tuple[str, ...]:
    return tuple(
        target
        for target in target_choices
        if int(selected_count_by_target.get(str(target), 0)) < _width_group_max_groups_for_target(search_space, str(target))
        and bool(_structured_width_remaining_layer_choices(search_space, str(target), selected_by_id))
    )


def _structured_width_remaining_layer_choices(
    search_space: QwenMultiObjectiveSearchSpace,
    target: str,
    selected_by_id: Mapping[str, QwenStructuredWidthGroupChoice],
) -> tuple[int, ...]:
    return tuple(
        layer
        for layer in _structured_width_layer_choices(search_space, target)
        if _structured_width_remaining_bucket(search_space, target, layer, selected_by_id)
    )


def _structured_width_remaining_bucket(
    search_space: QwenMultiObjectiveSearchSpace,
    target: str,
    layer_index: int,
    selected_by_id: Mapping[str, QwenStructuredWidthGroupChoice],
) -> tuple[QwenStructuredWidthGroupChoice, ...]:
    selected = set(selected_by_id)
    selected_raw_ids = _structured_width_selected_raw_group_ids(selected_by_id.values())
    return tuple(
        choice
        for choice in _structured_width_bucket(search_space, target, layer_index)
        if choice.group_id not in selected
        and selected_raw_ids.isdisjoint(_structured_width_choice_group_ids(choice))
    )


def _structured_width_selected_raw_group_ids(
    choices: Iterable[QwenStructuredWidthGroupChoice],
) -> set[str]:
    selected: set[str] = set()
    for choice in choices:
        selected.update(_structured_width_choice_group_ids(choice))
    return selected


def _width_group_max_groups_for_target(search_space: QwenMultiObjectiveSearchSpace, target: str) -> int:
    return int(
        search_space.width_group_max_groups_per_trial_by_target.get(
            str(target),
            search_space.width_group_max_groups_per_trial,
        )
    )


def _width_group_max_groups_for_targets(search_space: QwenMultiObjectiveSearchSpace, targets: Sequence[str]) -> int:
    caps = [_width_group_max_groups_for_target(search_space, str(target)) for target in targets]
    return max(caps, default=int(search_space.width_group_max_groups_per_trial))


def _structured_width_target_choices(search_space: QwenMultiObjectiveSearchSpace) -> tuple[str, ...]:
    allowed = set(search_space.width_group_targets or search_space.width_targets)
    discovered = {choice.target for choice in search_space.width_group_choices}
    return tuple(
        sorted(
            target
            for target in allowed & discovered
            if _width_group_max_groups_for_target(search_space, target) > 0
        )
    )


def _width_keep_ratio_choices_for_target(search_space: QwenMultiObjectiveSearchSpace, target: str) -> tuple[float, ...]:
    ratios = tuple(float(ratio) for ratio in search_space.width_keep_ratios_by_target.get(target, ()))
    if ratios:
        return ratios
    return tuple(float(ratio) for ratio in search_space.width_keep_ratios)


def _structured_width_layer_choices(search_space: QwenMultiObjectiveSearchSpace, target: str) -> tuple[int, ...]:
    if _width_group_max_groups_for_target(search_space, target) <= 0:
        return ()
    lower = search_space.width_group_layer_min
    upper = search_space.width_group_layer_max
    layers = {
        choice.layer_index
        for choice in search_space.width_group_choices
        if choice.target == target
        and (
            choice.layer_index < 0
            or ((lower is None or choice.layer_index >= lower) and (upper is None or choice.layer_index <= upper))
        )
    }
    return tuple(sorted(layers))


def _structured_width_bucket(
    search_space: QwenMultiObjectiveSearchSpace,
    target: str,
    layer_index: int,
) -> tuple[QwenStructuredWidthGroupChoice, ...]:
    if _width_group_max_groups_for_target(search_space, target) <= 0:
        return ()
    return tuple(
        sorted(
            (
                choice
                for choice in search_space.width_group_choices
                if choice.target == target and choice.layer_index == layer_index
            ),
            key=lambda item: item.ordinal,
        )
    )


def _structured_width_layer_param_name(target: str) -> str:
    return f"width_layer_index__target_{target}"


def _width_keep_ratio_param_name(target: str) -> str:
    return f"width_keep_ratio__target_{target}"


def _padded_structured_width_slot(search_space: QwenMultiObjectiveSearchSpace, slot_index: int) -> str:
    width = _structured_width_group_count_pad_width(search_space)
    return f"{slot_index:0{width}d}"


def _structured_width_slot_target_param_name(slot: str) -> str:
    return f"width_group_slot_{slot}_target_family"


def _structured_width_slot_layer_param_name(slot: str, target: str) -> str:
    return f"width_group_slot_{slot}_layer_index__target_{target}"


def _structured_width_slot_group_param_name(
    search_space: QwenMultiObjectiveSearchSpace,
    slot: str,
    target: str,
    layer_index: int,
) -> str:
    layer = _padded_structured_width_layer(search_space, layer_index)
    return f"width_group_slot_{slot}_group_id__target_{target}__layer_{layer}"


def _structured_width_group_combo_index_param_name(
    search_space: QwenMultiObjectiveSearchSpace,
    target: str,
    layer_index: int,
    group_count: int,
) -> str:
    layer = _padded_structured_width_layer(search_space, layer_index)
    count = _padded_structured_width_group_count(search_space, group_count)
    return f"width_group_combo_index__target_{target}__layer_{layer}__count_{count}"


def _padded_structured_width_layer(search_space: QwenMultiObjectiveSearchSpace, layer_index: int) -> str:
    width = _structured_width_layer_pad_width(search_space)
    return f"{layer_index:0{width}d}"


def _structured_width_layer_pad_width(search_space: QwenMultiObjectiveSearchSpace) -> int:
    max_layer = max(
        (
            abs(layer_index)
            for target in _structured_width_target_choices(search_space)
            for layer_index in _structured_width_layer_choices(search_space, target)
        ),
        default=0,
    )
    return max(1, len(str(max_layer)))


def _padded_structured_width_group_count(search_space: QwenMultiObjectiveSearchSpace, group_count: int) -> str:
    width = _structured_width_group_count_pad_width(search_space)
    return f"{group_count:0{width}d}"


def _structured_width_group_count_pad_width(search_space: QwenMultiObjectiveSearchSpace) -> int:
    caps = [int(search_space.width_group_max_groups_per_trial)]
    caps.extend(int(value) for value in search_space.width_group_max_groups_per_trial_by_target.values())
    return max(1, len(str(max(1, max(caps)))))


def _structured_width_group_combination(
    bucket: Sequence[QwenStructuredWidthGroupChoice],
    group_count: int,
    combination_index: int,
) -> tuple[QwenStructuredWidthGroupChoice, ...]:
    if group_count <= 0 or group_count > len(bucket):
        raise ValueError("structured width group_count is outside the selected bucket")
    total = _combination_count(len(bucket), group_count)
    if combination_index < 0 or combination_index >= total:
        raise ValueError("structured width group combination_index is outside the selected bucket")

    selected: list[QwenStructuredWidthGroupChoice] = []
    start = 0
    remaining = group_count
    index = combination_index
    while remaining:
        for item_index in range(start, len(bucket)):
            combinations_with_item = _combination_count(len(bucket) - item_index - 1, remaining - 1)
            if index < combinations_with_item:
                selected.append(bucket[item_index])
                start = item_index + 1
                remaining -= 1
                break
            index -= combinations_with_item
    return tuple(selected)


def _search_space_size(search_space: QwenMultiObjectiveSearchSpace) -> int:
    if not _structured_width_sampling_enabled(search_space):
        return len(_candidate_param_space(search_space))
    depth_layer_count = search_space.depth_layer_max - search_space.depth_layer_min + 1
    depth_choice_count = sum(_contiguous_depth_window_count(depth_layer_count, int(count)) for count in set(search_space.depth_layer_counts))
    if search_space.width_group_search_mode == WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES:
        bundles = search_space.width_recipe_bundles or _categorical_width_recipe_bundle_catalog(search_space)
        choices_by_id = _width_recipe_choice_index(search_space)
        width_choice_count = 0
        if search_space.width_keep_ratios_by_target:
            for target in _structured_width_target_choices(search_space):
                target_choices = (target,)
                choices = _structured_width_available_choices(search_space, target_choices)
                for ratio in _width_keep_ratio_choices_for_target(search_space, target):
                    if float(ratio) >= 1.0:
                        width_choice_count += 1
                        continue
                    budget = _structured_width_budget(
                        float(ratio),
                        choices,
                        _width_group_max_groups_for_target(search_space, target),
                    )
                    width_choice_count += sum(
                        1
                        for bundle in bundles
                        if _categorical_bundle_is_eligible(
                            bundle,
                            target_choices,
                            int(budget["realized_group_count"]),
                            search_space,
                            choices_by_id=choices_by_id,
                        )
                    )
            return depth_choice_count * width_choice_count
        targets = _structured_width_target_choices(search_space)
        choices = _structured_width_available_choices(search_space, targets)
        for ratio in search_space.width_keep_ratios:
            if float(ratio) >= 1.0:
                width_choice_count += 1
                continue
            budget = _structured_width_budget(
                float(ratio),
                choices,
                _width_group_max_groups_for_targets(search_space, targets),
            )
            width_choice_count += sum(
                1
                for bundle in bundles
                if _categorical_bundle_is_eligible(
                    bundle,
                    targets,
                    int(budget["realized_group_count"]),
                    search_space,
                    choices_by_id=choices_by_id,
                )
            )
        return depth_choice_count * width_choice_count
    width_choice_count = 0
    if search_space.width_keep_ratios_by_target:
        for target in _structured_width_target_choices(search_space):
            for ratio in _width_keep_ratio_choices_for_target(search_space, target):
                if float(ratio) >= 1.0:
                    width_choice_count += 1
                    continue
                if search_space.width_group_slots_enabled:
                    choices = _structured_width_available_choices(search_space, (target,))
                    budget = _structured_width_budget(
                        float(ratio),
                        choices,
                        _width_group_max_groups_for_target(search_space, target),
                    )
                    width_choice_count += _combination_count(len(choices), int(budget["realized_group_count"]))
                    continue
                for layer_index in _structured_width_layer_choices(search_space, target):
                    bucket = _structured_width_bucket(search_space, target, layer_index)
                    budget = _structured_width_budget(
                        float(ratio),
                        bucket,
                        _width_group_max_groups_for_target(search_space, target),
                    )
                    width_choice_count += _combination_count(len(bucket), int(budget["realized_group_count"]))
        return depth_choice_count * width_choice_count
    for ratio in search_space.width_keep_ratios:
        if float(ratio) >= 1.0:
            width_choice_count += 1
            continue
        if search_space.width_group_slots_enabled:
            targets = _structured_width_target_choices(search_space)
            choices = _structured_width_available_choices(search_space, targets)
            budget = _structured_width_budget(
                float(ratio),
                choices,
                _width_group_max_groups_for_targets(search_space, targets),
            )
            width_choice_count += _combination_count(len(choices), int(budget["realized_group_count"]))
            continue
        for target in _structured_width_target_choices(search_space):
            for layer_index in _structured_width_layer_choices(search_space, target):
                bucket = _structured_width_bucket(search_space, target, layer_index)
                budget = _structured_width_budget(
                    float(ratio),
                    bucket,
                    _width_group_max_groups_for_target(search_space, target),
                )
                width_choice_count += _combination_count(len(bucket), int(budget["realized_group_count"]))
    return depth_choice_count * width_choice_count


def _contiguous_depth_window_count(total: int, count: int) -> int:
    if count <= 0 or count > total:
        return 0
    return total - count + 1


def _combination_count(total: int, count: int) -> int:
    if count < 0 or count > total:
        return 0
    return math.comb(total, count)


def _candidate_param_space(search_space: QwenMultiObjectiveSearchSpace) -> tuple[dict[str, object], ...]:
    layers = tuple(range(search_space.depth_layer_min, search_space.depth_layer_max + 1))
    candidates: list[dict[str, object]] = []
    for count in sorted(set(search_space.depth_layer_counts)):
        for depth_layers in itertools.combinations(layers, count):
            for width_keep_ratio in search_space.width_keep_ratios:
                width_group_choices: tuple[str | None, ...] = (None,)
                if float(width_keep_ratio) < 1.0 and search_space.width_group_ids:
                    width_group_choices = tuple(str(group_id) for group_id in search_space.width_group_ids)
                for width_group_id in width_group_choices:
                    width_group_ids = () if width_group_id is None else (width_group_id,)
                    candidates.append(
                        {
                            "recipe_id": _recipe_id(
                                depth_layers,
                                float(width_keep_ratio),
                                search_space.width_targets,
                                width_group_ids,
                            ),
                            "depth_layer": depth_layers[0],
                            "depth_layers": tuple(depth_layers),
                            "depth_removed_layer_count": len(depth_layers),
                            "width_keep_ratio": float(width_keep_ratio),
                            "width_targets": tuple(search_space.width_targets),
                            "width_group_ids": width_group_ids,
                        }
                    )
    return tuple(candidates)


def _candidate_by_recipe_id(candidates: Sequence[Mapping[str, object]]) -> dict[str, Mapping[str, object]]:
    return {str(candidate["recipe_id"]): candidate for candidate in candidates}


def _recipe_id(
    depth_layers: Sequence[int],
    width_keep_ratio: float,
    width_targets: Sequence[str],
    width_group_ids: Sequence[str] = (),
    *,
    width_keep_ratio_source: str = "global",
    width_keep_ratio_target_family: str | None = None,
) -> str:
    depth = ",".join(str(index) for index in depth_layers)
    targets = ",".join(str(target) for target in width_targets)
    groups = ",".join(str(group_id) for group_id in width_group_ids)
    recipe_id = f"depth={depth}|width={float(width_keep_ratio)}|targets={targets}"
    if width_keep_ratio_source == "target":
        recipe_id = f"{recipe_id}|width_source=target|width_target={width_keep_ratio_target_family or 'unknown'}"
    if groups:
        recipe_id = f"{recipe_id}|groups={groups}"
    return recipe_id


def _recipe_key_from_params(params: Mapping[str, object]) -> str:
    recipe_id = params.get("recipe_id")
    if recipe_id is not None:
        return str(recipe_id)
    return _recipe_id(
        _depth_layers_from_params(params),
        float(params["width_keep_ratio"]),
        tuple(str(target) for target in params["width_targets"]),
        tuple(str(group_id) for group_id in params.get("width_group_ids", ())),
        width_keep_ratio_source=str(params.get("width_keep_ratio_source", "global")),
        width_keep_ratio_target_family=_optional_string(params.get("width_keep_ratio_target_family")),
    )


def _trial_architecture_identity(params: Mapping[str, object], config: QwenMultiObjectiveConfig) -> dict[str, object]:
    width_mask_seed = _architecture_width_mask_seed(params, config)
    descriptor = _architecture_descriptor(params, config, width_mask_seed)
    architecture_hash = _stable_architecture_hash(descriptor)
    return {
        "descriptor": descriptor,
        "hash": architecture_hash,
        "hash_suffix": architecture_hash[-7:],
        "width_mask_seed": width_mask_seed,
    }


def _architecture_width_mask_seed(params: Mapping[str, object], config: QwenMultiObjectiveConfig) -> int:
    seed_hash = _stable_architecture_hash(_width_mask_seed_descriptor(params, config))
    return int(seed_hash[:16], 16)


def _architecture_descriptor(
    params: Mapping[str, object],
    config: QwenMultiObjectiveConfig,
    width_mask_seed: int,
) -> dict[str, object]:
    return {
        "schema_version": ARCHITECTURE_DESCRIPTOR_VERSION,
        "model_id": config.model_id,
        "depth_layers": list(_depth_layers_from_params(params)),
        "width_keep_ratio": float(params["width_keep_ratio"]),
        "width_keep_ratio_source": str(params.get("width_keep_ratio_source", "global")),
        "width_keep_ratio_target_family": _optional_string(params.get("width_keep_ratio_target_family")),
        "width_keep_ratio_by_target": dict(params.get("width_keep_ratio_by_target", {})),
        "width_targets": sorted(str(target) for target in params["width_targets"]),
        "width_selection_strategy": _width_selection_strategy(params),
        "width_mask_seed": int(width_mask_seed),
        "width_structured": bool(params.get("width_structured", False)),
        "width_group_search_mode": str(params.get("width_group_search_mode", "")),
        "width_recipe_bundle_id": _optional_string(params.get("width_recipe_bundle_id")),
        "width_recipe_trait_key": _optional_string(params.get("width_recipe_trait_key")),
        "width_recipe_context": _optional_string(params.get("width_recipe_context")),
        "width_recipe_target_family": _optional_string(params.get("width_recipe_target_family")),
        "width_recipe_layer_bucket": _optional_string(params.get("width_recipe_layer_bucket")),
        "width_recipe_attention_mode": _optional_string(params.get("width_recipe_attention_mode")),
        "width_recipe_score_bucket": _optional_string(params.get("width_recipe_score_bucket")),
        "width_recipe_affected_channel_bucket": _optional_string(params.get("width_recipe_affected_channel_bucket")),
        "width_group_slots_enabled": bool(params.get("width_group_slots_enabled", False)),
        "width_group_slot_count": _optional_int(params.get("width_group_slot_count")),
        "width_group_slots": _width_group_slots_payload(params.get("width_group_slots", ())),
        "width_target_family": _optional_string(params.get("width_target_family")),
        "width_layer_index": _optional_int(params.get("width_layer_index")),
        "width_group_count": int(params.get("width_group_count", len(tuple(params.get("width_group_ids", ()))))),
        "width_group_ids": sorted(str(group_id) for group_id in params.get("width_group_ids", ())),
        "width_prune_ratio_requested": _optional_float(params.get("width_prune_ratio_requested")),
        "width_budget_total_affected_channels": _optional_int(params.get("width_budget_total_affected_channels")),
        "width_budget_target_affected_channels": _optional_int(params.get("width_budget_target_affected_channels")),
        "width_budget_target_group_count": _optional_int(params.get("width_budget_target_group_count")),
        "width_budget_realized_group_count": _optional_int(params.get("width_budget_realized_group_count")),
        "width_budget_realized_affected_channels": _optional_int(params.get("width_budget_realized_affected_channels")),
        "width_budget_group_count_cap": _optional_int(params.get("width_budget_group_count_cap")),
        "width_budget_cap_applied": bool(params.get("width_budget_cap_applied", False)),
        "width_budget_average_group_channels": _optional_float(params.get("width_budget_average_group_channels")),
        "width_group_scores": list(params.get("width_group_scores", ())),
        "width_group_score_ranks": list(params.get("width_group_score_ranks", ())),
        "width_pruning_group_map_hash": config.width_pruning_group_map_hash or "",
    }


def _width_mask_seed_descriptor(params: Mapping[str, object], config: QwenMultiObjectiveConfig) -> dict[str, object]:
    descriptor = _architecture_descriptor(params, config, width_mask_seed=0)
    descriptor["schema_version"] = WIDTH_MASK_SEED_DESCRIPTOR_VERSION
    descriptor.pop("width_mask_seed")
    return descriptor


def _width_selection_strategy(params: Mapping[str, object]) -> str:
    if params.get("width_group_ids"):
        if params.get("width_group_search_mode") == WIDTH_GROUP_SEARCH_MODE_PREFILTERED_CATEGORICAL_BUNDLES:
            return "prefiltered_categorical_bundles"
        if params.get("width_group_slots_enabled"):
            return "structured_group_slots"
        return "structured_groups" if params.get("width_structured") else "explicit_groups"
    if float(params["width_keep_ratio"]) < 1.0:
        return "ratio_random"
    return "none"


def _width_group_slots_payload(value: object) -> list[dict[str, object]]:
    slots: list[dict[str, object]] = []
    if isinstance(value, str) or not isinstance(value, Sequence):
        return slots
    for slot in value:
        if not isinstance(slot, Mapping):
            continue
        slots.append(
            {
                "slot": _optional_int(slot.get("slot")),
                "target_family": str(slot.get("target_family", "")),
                "layer_index": _optional_int(slot.get("layer_index")),
                "group_id": str(slot.get("group_id", "")),
            }
        )
    return slots


def _adaptive_reject_region_keys(params: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    keys: list[tuple[str, str]] = []
    try:
        depth_layers = _depth_layers_from_params(params)
    except (KeyError, TypeError, ValueError):
        depth_layers = ()
    if depth_layers:
        for layer in depth_layers:
            keys.append(("depth_layer", str(layer)))
        for bucket in sorted({_adaptive_depth_bucket(layer) for layer in depth_layers}):
            keys.append(("depth_bucket", bucket))
    else:
        keys.append(("depth_bucket", "none"))
    keys.append(("depth_removed_count", str(len(depth_layers))))

    try:
        width_keep_ratio = float(params.get("width_keep_ratio", 1.0))
    except (TypeError, ValueError):
        width_keep_ratio = 1.0
    keys.append(("width_keep_ratio", _adaptive_ratio_label(width_keep_ratio)))
    keys.append(("width_target_family", _adaptive_width_target_family(params)))

    slots = _width_group_slots_payload(params.get("width_group_slots", ()))
    for slot in slots:
        layer = slot.get("layer_index")
        target = str(slot.get("target_family", "") or "unknown")
        group_id = str(slot.get("group_id", "") or "")
        slot_id = slot.get("slot")
        if layer is not None:
            keys.append(("width_group_layer", str(layer)))
        if group_id:
            keys.append(("width_group_id", group_id))
        if slot_id is not None:
            keys.append(("width_group_slot", f"{slot_id}:{target}:{layer if layer is not None else 'unknown'}"))

    if not slots:
        layer_index = params.get("width_layer_index")
        if layer_index is not None:
            keys.append(("width_group_layer", str(layer_index)))
        for group_id in params.get("width_group_ids", ()):
            if str(group_id):
                keys.append(("width_group_id", str(group_id)))
    return tuple(dict.fromkeys(keys))


def _adaptive_search_region_keys(params: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (dimension, region)
        for dimension, region in _adaptive_reject_region_keys(params)
        if dimension in ADAPTIVE_SEARCH_WEIGHT_DEFAULT_DIMENSIONS
    )


def _adaptive_search_region_label(dimension: str, value: object) -> str:
    if dimension == "width_keep_ratio":
        try:
            return _adaptive_ratio_label(float(value))
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def _adaptive_depth_bucket(layer: int) -> str:
    if int(layer) <= 22:
        return "early"
    if int(layer) <= 24:
        return "mid"
    return "late"


def _adaptive_ratio_label(value: float) -> str:
    return f"{float(value):.6g}"


def _adaptive_width_target_family(params: Mapping[str, object]) -> str:
    try:
        width_keep_ratio = float(params.get("width_keep_ratio", 1.0))
    except (TypeError, ValueError):
        width_keep_ratio = 1.0
    if width_keep_ratio >= 1.0:
        return "none"
    explicit = params.get("width_target_family") or params.get("width_keep_ratio_target_family")
    if explicit:
        return str(explicit)
    targets = tuple(str(target) for target in params.get("width_targets", ()) if str(target))
    if not targets:
        return "none"
    return targets[0] if len(targets) == 1 else "multiple"


def _is_quality_gate_rejection(result: QwenMultiObjectiveTrialResult) -> bool:
    return str(result.failure_details.get("classification", "")) == "quality_gate_rejection"


def _result_with_adaptive_reject_decision(
    result: QwenMultiObjectiveTrialResult,
    decision: _AdaptiveRejectDecision,
) -> QwenMultiObjectiveTrialResult:
    if decision.action == "observe":
        return result
    benchmark_score, metrics = _metrics_with_adaptive_reject_decision(
        result.metrics,
        result.benchmark_score,
        result.state,
        decision,
    )
    return replace(result, benchmark_score=benchmark_score, metrics=metrics)


def _metrics_with_adaptive_reject_decision(
    metrics: Mapping[str, float],
    benchmark_score: float,
    state: str,
    decision: _AdaptiveRejectDecision | None,
) -> tuple[float, dict[str, float]]:
    if decision is None or decision.action == "observe":
        return float(benchmark_score), dict(metrics)
    updated = dict(metrics)
    updated["adaptive.reject_learning.applied"] = 1.0
    updated["adaptive.reject_learning.score_multiplier"] = float(decision.score_multiplier)
    updated["adaptive.reject_learning.highest_risk_reject_rate"] = float(decision.highest_risk_reject_rate)
    updated["adaptive.reject_learning.highest_risk_sample_count"] = float(decision.highest_risk_sample_count)
    updated["adaptive.reject_learning.highest_risk_reject_count"] = float(decision.highest_risk_reject_count)
    updated["adaptive.reject_learning.pruned"] = 1.0 if decision.action == "prune" else 0.0
    adjusted_score = float(benchmark_score)
    if state == "COMPLETE" and decision.action == "bias":
        adjusted_score = float(benchmark_score) * float(decision.score_multiplier)
        updated["objective.benchmark_score"] = float(adjusted_score)
        updated["adaptive.reject_learning.original_benchmark_score"] = float(benchmark_score)
    return adjusted_score, updated


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)


def _stable_architecture_hash(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _architecture_from_result(result: QwenMultiObjectiveTrialResult) -> dict[str, object]:
    return {
        "descriptor": dict(result.architecture_descriptor),
        "hash": result.architecture_hash,
        "hash_suffix": result.architecture_hash_suffix,
        "width_mask_seed": int(dict(result.architecture_descriptor).get("width_mask_seed", 0) or 0),
    }


def _depth_layers_from_params(params: Mapping[str, object]) -> tuple[int, ...]:
    raw_depth_layers = params.get("depth_layers")
    if raw_depth_layers is None:
        return (int(params["depth_layer"]),)
    return tuple(sorted(int(index) for index in raw_depth_layers))


def _run_optuna_trials(
    config: QwenMultiObjectiveConfig,
    trial_results: list[QwenMultiObjectiveTrialResult],
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
    seen_recipe_keys: set[str],
    start_monotonic: float,
    deadline_gate: _DeadlineGate | None,
    resident_quality_evaluator: QwenResidentQualityEvaluator | _ResidentQualityEvaluatorInitFailure | None,
    checkpoint_state: _CheckpointState,
    baseline_metrics: Mapping[str, float],
    adaptive_reject_state: _AdaptiveRejectLearningState,
    adaptive_search_state: "_AdaptiveSearchWeightState",
) -> tuple[int, bool]:
    try:
        import optuna
    except ModuleNotFoundError as exc:
        raise RuntimeError("install the nas optional dependencies to run Optuna multi-objective search") from exc

    sampler = optuna.samplers.NSGAIISampler(population_size=max(2, min(8, config.trial_count)), seed=1347)
    study = optuna.create_study(
        study_name=config.study_name,
        directions=["maximize", "minimize"],
        sampler=sampler,
        storage=config.optuna_storage_url,
        load_if_exists=bool(config.optuna_storage_url),
    )
    _validate_or_set_optuna_objective_config(study, config, baseline_metrics)
    duplicate_candidate_count = 0
    exhausted_search_space = False

    if _use_parallel_search(config, tinybenchmarks_runner):
        return _run_optuna_trials_parallel(
            config,
            trial_results,
            seen_recipe_keys,
            start_monotonic,
            deadline_gate,
            checkpoint_state,
            baseline_metrics,
            study,
            optuna,
            adaptive_reject_state,
            adaptive_search_state,
        )

    def objective(trial: object) -> tuple[float, float]:
        nonlocal duplicate_candidate_count
        nonlocal exhausted_search_space
        try:
            params = sample_qwen_multi_objective_params(
                trial,
                config.search_space,
                adaptive_search_state=adaptive_search_state,
            )
        except DuplicateStructuredWidthSlotSelection as exc:
            result = _duplicate_slot_pruned_trial_result(
                int(getattr(trial, "number")),
                exc.partial_params,
                config,
                exc,
            )
            result = _with_objective_scores_and_tracking(config, result, baseline_metrics)
            trial_results.append(result)
            raise optuna.TrialPruned(f"duplicate_width_group_slot:{exc.group_id}") from exc
        deduped = _record_qwen_recipe(params, seen_recipe_keys, config.search_space)
        duplicate_candidate_count += int(deduped.duplicate)
        exhausted_search_space = exhausted_search_space or deduped.exhausted_search_space
        seen_recipe_keys.add(_recipe_key_from_params(params))
        if deduped.duplicate:
            result = _duplicate_pruned_trial_result(
                int(getattr(trial, "number")),
                params,
                config,
                deduped,
            )
            result = _with_objective_scores_and_tracking(config, result, baseline_metrics)
            trial_results.append(result)
            raise optuna.TrialPruned(f"duplicate_qwen_recipe:{_recipe_key_from_params(params)}")
        decision = adaptive_reject_state.decision(params)
        if decision.action == "prune":
            result = _adaptive_reject_pruned_trial_result(int(getattr(trial, "number")), params, config, decision)
            result = _annotate_search_space_metrics(result, deduped)
            result = _with_objective_scores_and_tracking(config, result, baseline_metrics)
            trial_results.append(result)
            raise optuna.TrialPruned(f"adaptive_reject_pruned:{decision.highest_risk_dimension}:{decision.highest_risk_region}")
        result = _run_trial_with_resident_quality_evaluator(
            int(getattr(trial, "number")),
            params,
            config,
            tinybenchmarks_runner=tinybenchmarks_runner,
            resident_quality_evaluator=resident_quality_evaluator,
            baseline_metrics=baseline_metrics,
            adaptive_reject_decision=decision if decision.action == "bias" else None,
        )
        result = _annotate_search_space_metrics(result, deduped)
        result = _with_objective_scores_and_tracking(config, result, baseline_metrics)
        trial_results.append(result)
        adaptive_reject_state.observe(result)
        adaptive_search_state.observe(result)
        return _trial_objective_quality_score(result), _trial_objective_latency_score(result)

    while _should_start_next_trial(config, start_monotonic, deadline_gate, len(trial_results), exhausted_search_space):
        study.optimize(objective, n_trials=1)
        _maybe_materialize_checkpoint(
            config,
            trial_results,
            checkpoint_state,
            tinybenchmarks_runner,
            start_monotonic,
            baseline_metrics,
        )
    return duplicate_candidate_count, exhausted_search_space


def _run_optuna_trials_parallel(
    config: QwenMultiObjectiveConfig,
    trial_results: list[QwenMultiObjectiveTrialResult],
    seen_recipe_keys: set[str],
    start_monotonic: float,
    deadline_gate: _DeadlineGate | None,
    checkpoint_state: _CheckpointState,
    baseline_metrics: Mapping[str, float],
    study: object,
    optuna: object,
    adaptive_reject_state: _AdaptiveRejectLearningState,
    adaptive_search_state: "_AdaptiveSearchWeightState",
) -> tuple[int, bool]:
    devices = _search_worker_gpu_assignments(config, config.trial_count)
    worker_count = len(devices)
    worker_density = _search_worker_gpu_density(devices)
    worker_slots = _search_worker_slot_indexes(devices)
    ctx = multiprocessing.get_context("spawn")
    task_queues = [ctx.Queue() for _ in devices]
    result_queue = ctx.Queue()
    workers = [
        ctx.Process(
            target=_qwen_search_worker_main,
            args=(config, index, device, task_queue, result_queue),
        )
        for index, (device, task_queue) in enumerate(zip(devices, task_queues))
    ]
    for worker in workers:
        worker.start()

    duplicate_candidate_count = 0
    exhausted_search_space = False
    idle_workers = list(range(len(workers)))
    in_flight: dict[int, tuple[object, _RecipeRecord, int, float, Mapping[str, object], _AdaptiveRejectDecision]] = {}

    def schedule_available() -> None:
        nonlocal duplicate_candidate_count
        nonlocal exhausted_search_space
        while idle_workers and _should_start_next_trial(
            config,
            start_monotonic,
            deadline_gate,
            len(trial_results) + len(in_flight),
            exhausted_search_space,
        ):
            worker_index = idle_workers.pop(0)
            trial = study.ask()
            try:
                params = sample_qwen_multi_objective_params(
                    trial,
                    config.search_space,
                    adaptive_search_state=adaptive_search_state,
                )
            except DuplicateStructuredWidthSlotSelection as exc:
                trial_number = int(getattr(trial, "number"))
                result = _duplicate_slot_pruned_trial_result(trial_number, exc.partial_params, config, exc)
                result = _with_objective_scores_and_tracking(config, result, baseline_metrics)
                trial_results.append(result)
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                _maybe_materialize_checkpoint(
                    config,
                    trial_results,
                    checkpoint_state,
                    run_tinybenchmarks,
                    start_monotonic,
                    baseline_metrics,
                )
                idle_workers.insert(0, worker_index)
                continue
            deduped = _record_qwen_recipe(params, seen_recipe_keys, config.search_space)
            duplicate_candidate_count += int(deduped.duplicate)
            exhausted_search_space = exhausted_search_space or deduped.exhausted_search_space
            seen_recipe_keys.add(_recipe_key_from_params(params))
            trial_number = int(getattr(trial, "number"))
            if deduped.duplicate:
                result = _duplicate_pruned_trial_result(trial_number, params, config, deduped)
                result = _with_objective_scores_and_tracking(config, result, baseline_metrics)
                trial_results.append(result)
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                _maybe_materialize_checkpoint(
                    config,
                    trial_results,
                    checkpoint_state,
                    run_tinybenchmarks,
                    start_monotonic,
                    baseline_metrics,
                )
                idle_workers.insert(0, worker_index)
                continue
            decision = adaptive_reject_state.decision(params)
            if decision.action == "prune":
                result = _adaptive_reject_pruned_trial_result(trial_number, params, config, decision)
                result = _annotate_search_space_metrics(result, deduped)
                result = _with_objective_scores_and_tracking(config, result, baseline_metrics)
                trial_results.append(result)
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                _maybe_materialize_checkpoint(
                    config,
                    trial_results,
                    checkpoint_state,
                    run_tinybenchmarks,
                    start_monotonic,
                    baseline_metrics,
                )
                idle_workers.insert(0, worker_index)
                continue
            started_at = time.time()
            in_flight[trial_number] = (trial, deduped, worker_index, started_at, params, decision)
            task_queues[worker_index].put(
                {
                    "trial_number": trial_number,
                    "params": dict(params),
                    "baseline_metrics": dict(baseline_metrics),
                    "adaptive_reject_decision": decision if decision.action == "bias" else None,
                    "started_at": started_at,
                }
            )

    try:
        schedule_available()
        while in_flight:
            try:
                message = result_queue.get(timeout=5)
            except queue.Empty:
                _mark_dead_search_workers(
                    config,
                    devices,
                    worker_density,
                    worker_slots,
                    workers,
                    in_flight,
                    trial_results,
                    study,
                    start_monotonic,
                    checkpoint_state,
                    baseline_metrics,
                    idle_workers,
                )
                schedule_available()
                continue
            trial_number = int(message["trial_number"])
            trial, deduped, worker_index, started_at, params, decision = in_flight.pop(trial_number)
            finished_at = float(message.get("finished_at", time.time()))
            result = message.get("result")
            if not isinstance(result, QwenMultiObjectiveTrialResult):
                result = _search_worker_failure_result(
                    config,
                    trial_number,
                    params,
                    RuntimeError(str(message.get("error", "search_worker_failed"))),
                    adaptive_reject_decision=decision,
                )
            result = _annotate_search_worker_metrics(
                result,
                worker_index=worker_index,
                gpu_device=str(message.get("gpu_device", devices[worker_index])),
                started_at=started_at,
                finished_at=finished_at,
                gpu_worker_count=worker_density.get(devices[worker_index], 1),
                gpu_worker_slot_index=worker_slots[worker_index],
            )
            result = _annotate_search_space_metrics(result, deduped)
            result = _with_objective_scores_and_tracking(config, result, baseline_metrics)
            _log_search_worker_assignment_to_mlflow(config, result)
            trial_results.append(result)
            adaptive_reject_state.observe(result)
            adaptive_search_state.observe(result)
            study.tell(trial, values=(_trial_objective_quality_score(result), _trial_objective_latency_score(result)))
            _maybe_materialize_checkpoint(
                config,
                trial_results,
                checkpoint_state,
                run_tinybenchmarks,
                start_monotonic,
                baseline_metrics,
            )
            idle_workers.append(worker_index)
            schedule_available()
    finally:
        for task_queue in task_queues:
            task_queue.put(None)
        for worker in workers:
            worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
    return duplicate_candidate_count, exhausted_search_space


def _qwen_search_worker_main(
    config: QwenMultiObjectiveConfig,
    worker_index: int,
    gpu_device: str,
    task_queue: object,
    result_queue: object,
) -> None:
    previous_cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_device)
    os.environ.update(BENCHMARK_WORKER_THREAD_ENV)
    resident_quality_evaluator: QwenResidentQualityEvaluator | _ResidentQualityEvaluatorInitFailure | None = None
    if config.materialization_policy == MATERIALIZATION_POLICY_LEAN:
        try:
            resident_quality_evaluator = _resident_quality_evaluator_for_lean(config)
        except Exception as exc:
            resident_quality_evaluator = _ResidentQualityEvaluatorInitFailure(exc)
    try:
        while True:
            task = task_queue.get()
            if task is None:
                return
            trial_number = int(task["trial_number"])
            params = dict(task["params"])
            baseline_metrics = dict(task.get("baseline_metrics", {}))
            decision = task.get("adaptive_reject_decision")
            try:
                result = _run_trial_with_resident_quality_evaluator(
                    trial_number,
                    params,
                    config,
                    tinybenchmarks_runner=run_tinybenchmarks,
                    resident_quality_evaluator=resident_quality_evaluator,
                    baseline_metrics=baseline_metrics,
                    adaptive_reject_decision=decision
                    if isinstance(decision, _AdaptiveRejectDecision)
                    else None,
                )
            except Exception as exc:
                result = _search_worker_failure_result(config, trial_number, params, exc)
            result_queue.put(
                {
                    "worker_index": worker_index,
                    "gpu_device": str(gpu_device),
                    "trial_number": trial_number,
                    "result": result,
                    "finished_at": time.time(),
                }
            )
    finally:
        if previous_cuda_visible_devices is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous_cuda_visible_devices


def _mark_dead_search_workers(
    config: QwenMultiObjectiveConfig,
    devices: Sequence[str],
    worker_density: Mapping[str, int],
    worker_slots: Sequence[int],
    workers: Sequence[object],
    in_flight: dict[int, tuple[object, _RecipeRecord, int, float, Mapping[str, object], _AdaptiveRejectDecision]],
    trial_results: list[QwenMultiObjectiveTrialResult],
    study: object,
    start_monotonic: float,
    checkpoint_state: _CheckpointState,
    baseline_metrics: Mapping[str, float],
    idle_workers: list[int],
) -> None:
    dead_worker_indexes = {
        index
        for index, worker in enumerate(workers)
        if getattr(worker, "exitcode", None) is not None and index not in idle_workers
    }
    for trial_number, (trial, deduped, worker_index, started_at, params, decision) in list(in_flight.items()):
        if worker_index not in dead_worker_indexes:
            continue
        result = _search_worker_failure_result(
            config,
            trial_number,
            params,
            RuntimeError(
                "search_worker_exit_code:"
                f"{getattr(workers[worker_index], 'exitcode', 'unknown')}:"
                f"worker_index={worker_index}:gpu_device={devices[worker_index]}:"
                f"gpu_worker_density={worker_density.get(devices[worker_index], 1)}"
            ),
            adaptive_reject_decision=decision,
        )
        finished_at = time.time()
        result = _annotate_search_worker_metrics(
            result,
            worker_index=worker_index,
            gpu_device=devices[worker_index],
            started_at=started_at,
            finished_at=finished_at,
            gpu_worker_count=worker_density.get(devices[worker_index], 1),
            gpu_worker_slot_index=worker_slots[worker_index],
        )
        result = _annotate_search_space_metrics(result, deduped)
        result = _with_objective_scores_and_tracking(config, result, baseline_metrics)
        _log_search_worker_assignment_to_mlflow(config, result)
        trial_results.append(result)
        study.tell(trial, values=(_trial_objective_quality_score(result), _trial_objective_latency_score(result)))
        in_flight.pop(trial_number, None)
        _maybe_materialize_checkpoint(
            config,
            trial_results,
            checkpoint_state,
            run_tinybenchmarks,
            start_monotonic,
            baseline_metrics,
        )


def _search_worker_failure_result(
    config: QwenMultiObjectiveConfig,
    trial_number: int,
    params: Mapping[str, object],
    exc: Exception,
    *,
    adaptive_reject_decision: _AdaptiveRejectDecision | None = None,
) -> QwenMultiObjectiveTrialResult:
    architecture = _trial_architecture_identity(params, config)
    candidate_id = f"trial-{trial_number:04d}-{architecture['hash_suffix']}"
    recipe = _candidate_recipe(candidate_id, params, config, architecture=architecture)
    failure_details = {
        "schema_version": "qwen-search-worker-failure-v1",
        "classification": "search_worker_exception",
        "category": "search_worker",
        "stage": "optuna_search",
        "run_id": config.run_id,
        "trial_number": trial_number,
        "candidate_id": candidate_id,
        "error_type": type(exc).__name__,
        "message": str(exc),
    }
    metrics = {
        "objective.benchmark_score": 0.0,
        "objective.latency_p95_seconds": FAILED_TRIAL_LATENCY_P95_SECONDS,
        "search.worker_failed": 1.0,
        "search.worker_failure_exception": 1.0,
        "materialization.skipped_per_trial": 1.0,
        "materialization.retained_artifact": 0.0,
        **_trial_failure_metrics(failure_details),
    }
    benchmark_score, metrics = _metrics_with_adaptive_reject_decision(
        metrics,
        0.0,
        "FAIL",
        adaptive_reject_decision,
    )
    mlflow_run_id = _log_trial_to_mlflow(
        config,
        candidate_id,
        params,
        metrics,
        artifact_uri=None,
        failure_modes=(str(exc),),
        architecture=architecture,
        trial_number=trial_number,
        failure_details=failure_details,
    )
    return QwenMultiObjectiveTrialResult(
        trial_number=trial_number,
        candidate_id=candidate_id,
        params=dict(params),
        benchmark_score=benchmark_score,
        latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
        state="FAIL",
        pareto_candidate=False,
        materialization_policy=config.materialization_policy,
        materialized=False,
        artifact_uri=None,
        mlflow_run_id=mlflow_run_id,
        recipe=recipe,
        metrics=metrics,
        failure_modes=(str(exc),),
        failure_details=failure_details,
        architecture_hash=str(architecture["hash"]),
        architecture_hash_suffix=str(architecture["hash_suffix"]),
        architecture_descriptor=dict(architecture["descriptor"]),
    )


def _annotate_search_worker_metrics(
    result: QwenMultiObjectiveTrialResult,
    *,
    worker_index: int,
    gpu_device: str,
    started_at: float,
    finished_at: float,
    gpu_worker_count: int = 1,
    gpu_worker_slot_index: int = 0,
) -> QwenMultiObjectiveTrialResult:
    metrics = dict(result.metrics)
    metrics["search.worker_index"] = float(worker_index)
    metrics["search.worker_gpu_density"] = float(gpu_worker_count)
    metrics["search.worker_gpu_slot_index"] = float(gpu_worker_slot_index)
    metrics["search.started_at"] = float(started_at)
    metrics["search.finished_at"] = float(finished_at)
    metrics["search.worker_wall_clock_seconds"] = max(0.0, float(finished_at) - float(started_at))
    return replace(
        result,
        metrics=metrics,
        search_gpu_device=gpu_device,
        search_worker_index=worker_index,
        search_started_at=started_at,
        search_finished_at=finished_at,
    )


def _log_search_worker_assignment_to_mlflow(
    config: QwenMultiObjectiveConfig,
    result: QwenMultiObjectiveTrialResult,
) -> None:
    if not config.mlflow_tracking_uri or not result.mlflow_run_id:
        return
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install tracking optional dependencies to log Qwen search worker metadata") from exc
    metrics = {
        key: float(value)
        for key, value in result.metrics.items()
        if key.startswith("search.worker") or key in {"search.started_at", "search.finished_at"}
    }
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    with mlflow.start_run(run_id=result.mlflow_run_id):
        mlflow.log_params(
            {
                "search.gpu_device": result.search_gpu_device or "",
                "search.worker_index": ""
                if result.search_worker_index is None
                else str(result.search_worker_index),
                "search.worker_gpu_density": str(int(result.metrics.get("search.worker_gpu_density", 1.0))),
                "search.worker_gpu_slot_index": str(int(result.metrics.get("search.worker_gpu_slot_index", 0.0))),
            }
        )
        if metrics:
            mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "slm.search.gpu_device": result.search_gpu_device or "",
                "slm.search.worker_index": ""
                if result.search_worker_index is None
                else str(result.search_worker_index),
                "slm.search.worker_gpu_density": str(int(result.metrics.get("search.worker_gpu_density", 1.0))),
                "slm.search.worker_gpu_slot_index": str(int(result.metrics.get("search.worker_gpu_slot_index", 0.0))),
            }
        )


def _duplicate_pruned_trial_result(
    trial_number: int,
    params: Mapping[str, object],
    config: QwenMultiObjectiveConfig,
    deduped: _RecipeRecord,
) -> QwenMultiObjectiveTrialResult:
    architecture = _trial_architecture_identity(params, config)
    candidate_id = f"trial-{trial_number:04d}-{architecture['hash_suffix']}"
    recipe = _candidate_recipe(candidate_id, params, config, architecture=architecture)
    metrics = {
        "objective.benchmark_score": 0.0,
        "objective.latency_p95_seconds": FAILED_TRIAL_LATENCY_P95_SECONDS,
        "search_space.duplicate_sampled": 1.0,
        "search_space.duplicate_resampled": 0.0,
        "search_space.duplicate_pruned": 1.0,
        "search_space.exhausted": 1.0 if deduped.exhausted_search_space else 0.0,
        "materialization.skipped_per_trial": 1.0,
        "materialization.retained_artifact": 0.0,
    }
    mlflow_run_id = _log_trial_to_mlflow(
        config,
        candidate_id,
        params,
        metrics,
        artifact_uri=None,
        failure_modes=(),
        architecture=architecture,
        trial_number=trial_number,
        trial_state="PRUNED",
    )
    return QwenMultiObjectiveTrialResult(
        trial_number=trial_number,
        candidate_id=candidate_id,
        params=dict(params),
        benchmark_score=0.0,
        latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
        state="PRUNED",
        pareto_candidate=False,
        materialization_policy=config.materialization_policy,
        materialized=False,
        artifact_uri=None,
        mlflow_run_id=mlflow_run_id,
        recipe=recipe,
        metrics=metrics,
        architecture_hash=str(architecture["hash"]),
        architecture_hash_suffix=str(architecture["hash_suffix"]),
        architecture_descriptor=dict(architecture["descriptor"]),
    )


def _adaptive_reject_pruned_trial_result(
    trial_number: int,
    params: Mapping[str, object],
    config: QwenMultiObjectiveConfig,
    decision: _AdaptiveRejectDecision,
) -> QwenMultiObjectiveTrialResult:
    architecture = _trial_architecture_identity(params, config)
    candidate_id = f"trial-{trial_number:04d}-{architecture['hash_suffix']}"
    recipe = _candidate_recipe(candidate_id, params, config, architecture=architecture)
    metrics = {
        "objective.benchmark_score": 0.0,
        "objective.latency_p95_seconds": FAILED_TRIAL_LATENCY_P95_SECONDS,
        "adaptive.reject_learning.applied": 1.0,
        "adaptive.reject_learning.pruned": 1.0,
        "adaptive.reject_learning.score_multiplier": 0.0,
        "adaptive.reject_learning.highest_risk_reject_rate": float(decision.highest_risk_reject_rate),
        "adaptive.reject_learning.highest_risk_sample_count": float(decision.highest_risk_sample_count),
        "adaptive.reject_learning.highest_risk_reject_count": float(decision.highest_risk_reject_count),
        "materialization.skipped_per_trial": 1.0,
        "materialization.retained_artifact": 0.0,
    }
    failure_details = {
        "schema_version": "qwen-adaptive-reject-pruned-v1",
        "classification": "adaptive_reject_pruned",
        "category": "adaptive_reject_learning",
        "stage": "adaptive_reject_learning",
        "run_id": config.run_id,
        "trial_number": trial_number,
        "candidate_id": candidate_id,
        "highest_risk_dimension": decision.highest_risk_dimension,
        "highest_risk_region": decision.highest_risk_region,
        "highest_risk_reject_rate": decision.highest_risk_reject_rate,
        "highest_risk_sample_count": decision.highest_risk_sample_count,
        "highest_risk_reject_count": decision.highest_risk_reject_count,
    }
    mlflow_run_id = _log_trial_to_mlflow(
        config,
        candidate_id,
        params,
        metrics,
        artifact_uri=None,
        failure_modes=("adaptive_reject_pruned",),
        architecture=architecture,
        trial_number=trial_number,
        failure_details=failure_details,
        trial_state="PRUNED",
    )
    return QwenMultiObjectiveTrialResult(
        trial_number=trial_number,
        candidate_id=candidate_id,
        params=dict(params),
        benchmark_score=0.0,
        latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
        state="PRUNED",
        pareto_candidate=False,
        materialization_policy=config.materialization_policy,
        materialized=False,
        artifact_uri=None,
        mlflow_run_id=mlflow_run_id,
        recipe=recipe,
        metrics=metrics,
        failure_modes=("adaptive_reject_pruned",),
        failure_details=failure_details,
        architecture_hash=str(architecture["hash"]),
        architecture_hash_suffix=str(architecture["hash_suffix"]),
        architecture_descriptor=dict(architecture["descriptor"]),
    )


def _duplicate_slot_pruned_trial_result(
    trial_number: int,
    params: Mapping[str, object],
    config: QwenMultiObjectiveConfig,
    exc: DuplicateStructuredWidthSlotSelection,
) -> QwenMultiObjectiveTrialResult:
    architecture = _trial_architecture_identity(params, config)
    candidate_id = f"trial-{trial_number:04d}-{architecture['hash_suffix']}"
    recipe = _candidate_recipe(candidate_id, params, config, architecture=architecture)
    metrics = {
        "objective.benchmark_score": 0.0,
        "objective.latency_p95_seconds": FAILED_TRIAL_LATENCY_P95_SECONDS,
        "search_space.duplicate_sampled": 1.0,
        "search_space.duplicate_resampled": 0.0,
        "search_space.duplicate_pruned": 1.0,
        "search_space.duplicate_slot_sampled": 1.0,
        "search_space.duplicate_slot_pruned": 1.0,
        "search_space.exhausted": 0.0,
        "materialization.skipped_per_trial": 1.0,
        "materialization.retained_artifact": 0.0,
    }
    failure_details = {"classification": "duplicate_width_group_slot", "group_id": exc.group_id}
    mlflow_run_id = _log_trial_to_mlflow(
        config,
        candidate_id,
        params,
        metrics,
        artifact_uri=None,
        failure_modes=(),
        failure_details=failure_details,
        architecture=architecture,
        trial_number=trial_number,
        trial_state="PRUNED",
    )
    return QwenMultiObjectiveTrialResult(
        trial_number=trial_number,
        candidate_id=candidate_id,
        params=dict(params),
        benchmark_score=0.0,
        latency_p95_seconds=FAILED_TRIAL_LATENCY_P95_SECONDS,
        state="PRUNED",
        pareto_candidate=False,
        materialization_policy=config.materialization_policy,
        materialized=False,
        artifact_uri=None,
        mlflow_run_id=mlflow_run_id,
        recipe=recipe,
        metrics=metrics,
        failure_details=failure_details,
        architecture_hash=str(architecture["hash"]),
        architecture_hash_suffix=str(architecture["hash_suffix"]),
        architecture_descriptor=dict(architecture["descriptor"]),
    )


def _run_trial_with_resident_quality_evaluator(
    trial_number: int,
    params: Mapping[str, object],
    config: QwenMultiObjectiveConfig,
    *,
    tinybenchmarks_runner: Callable[[TinyBenchmarksConfig], TinyBenchmarksReport],
    resident_quality_evaluator: QwenResidentQualityEvaluator | _ResidentQualityEvaluatorInitFailure | None,
    baseline_metrics: Mapping[str, float],
    adaptive_reject_decision: _AdaptiveRejectDecision | None = None,
) -> QwenMultiObjectiveTrialResult:
    trial_kwargs = {"tinybenchmarks_runner": tinybenchmarks_runner}
    if baseline_metrics:
        trial_kwargs["baseline_metrics"] = baseline_metrics
    if adaptive_reject_decision is not None:
        trial_kwargs["adaptive_reject_decision"] = adaptive_reject_decision
    if resident_quality_evaluator is None:
        return run_qwen_multi_objective_trial(
            trial_number,
            params,
            config,
            **trial_kwargs,
        )
    return run_qwen_multi_objective_trial(
        trial_number,
        params,
        config,
        resident_quality_evaluator=resident_quality_evaluator,
        **trial_kwargs,
    )


def _annotate_search_space_metrics(
    result: QwenMultiObjectiveTrialResult,
    deduped: _RecipeRecord,
) -> QwenMultiObjectiveTrialResult:
    metrics = dict(result.metrics)
    metrics["search_space.duplicate_sampled"] = 1.0 if deduped.duplicate else 0.0
    metrics["search_space.duplicate_resampled"] = 0.0
    metrics["search_space.exhausted"] = 1.0 if deduped.exhausted_search_space else 0.0
    if isinstance(result, QwenMultiObjectiveTrialResult):
        return replace(result, metrics=metrics)
    return QwenMultiObjectiveTrialResult(
        trial_number=result.trial_number,
        candidate_id=result.candidate_id,
        params=dict(result.params),
        benchmark_score=result.benchmark_score,
        latency_p95_seconds=result.latency_p95_seconds,
        state=result.state,
        pareto_candidate=result.pareto_candidate,
        materialization_policy=result.materialization_policy,
        finalist_candidate=result.finalist_candidate,
        materialized=result.materialized,
        artifact_uri=result.artifact_uri,
        mlflow_run_id=getattr(result, "mlflow_run_id", None),
        recipe=result.recipe,
        metrics=metrics,
        failure_modes=result.failure_modes,
        architecture_hash=getattr(result, "architecture_hash", ""),
        architecture_hash_suffix=getattr(result, "architecture_hash_suffix", ""),
        architecture_descriptor=getattr(result, "architecture_descriptor", {}),
    )


def _deadline_mode_enabled(config: QwenMultiObjectiveConfig) -> bool:
    return bool(config.run_until or config.min_duration_seconds is not None)


def _deadline_gate(config: QwenMultiObjectiveConfig, start_monotonic: float) -> _DeadlineGate | None:
    deadlines: list[_DeadlineGate] = []
    if config.run_until:
        now = datetime.now(timezone.utc)
        target = _parse_run_until(config.run_until, now)
        deadlines.append(_DeadlineGate(start_monotonic + max(0.0, (target - now).total_seconds()), "run_until"))
    if config.min_duration_seconds is not None:
        deadlines.append(_DeadlineGate(start_monotonic + config.min_duration_seconds, "min_duration_seconds"))
    return max(deadlines, key=lambda deadline: deadline.monotonic) if deadlines else None


def _parse_run_until(value: str, now: datetime) -> datetime:
    stripped = value.strip()
    if not stripped:
        raise ValueError("run_until cannot be empty")
    if stripped.replace(".", "", 1).isdigit():
        return datetime.fromtimestamp(float(stripped), tz=timezone.utc)
    parsed = datetime.fromisoformat(stripped.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=now.tzinfo)
    return parsed.astimezone(timezone.utc)


def _should_start_next_trial(
    config: QwenMultiObjectiveConfig,
    start_monotonic: float,
    deadline_gate: _DeadlineGate | None,
    completed_trials: int,
    exhausted_search_space: bool,
) -> bool:
    if exhausted_search_space:
        return False
    if _deadline_mode_enabled(config):
        if completed_trials >= config.max_deadline_trials:
            return False
        if completed_trials < config.trial_count:
            return True
        if deadline_gate is not None and time.monotonic() < deadline_gate.monotonic:
            return True
        return False
    return completed_trials < config.trial_count


def _requested_duration_seconds(
    start_monotonic: float,
    deadline_gate: _DeadlineGate | None,
) -> float | None:
    if deadline_gate is None:
        return None
    return max(0.0, round(deadline_gate.monotonic - start_monotonic, 6))


def _stop_reason(
    config: QwenMultiObjectiveConfig,
    start_monotonic: float,
    deadline_gate: _DeadlineGate | None,
    completed_trials: int,
    exhausted_search_space: bool,
) -> str:
    if exhausted_search_space:
        return "search_space_exhausted"
    if _deadline_mode_enabled(config) and completed_trials >= config.max_deadline_trials:
        return "max_deadline_trials_reached"
    if deadline_gate and deadline_gate.source == "run_until" and time.monotonic() >= deadline_gate.monotonic:
        return "deadline_reached"
    if deadline_gate and deadline_gate.source == "min_duration_seconds" and time.monotonic() >= deadline_gate.monotonic:
        return "min_duration_satisfied"
    return "trial_count_reached"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Qwen tinyBenchmarks multi-objective optimization")
    parser.add_argument("--run-id", default="qwen-multi-objective")
    parser.add_argument(
        "--job-name",
        default=os.environ.get("SLM_QWEN_JOB_NAME"),
        help="Kubernetes Job name for MLflow traceability tags. Defaults to run id when unset.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/slm-optimizer-qwen-multi-objective"))
    parser.add_argument("--model-id", default=DEFAULT_QWEN_MODEL_ID)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--allow-downloads", action="store_true")
    parser.add_argument("--trial-count", type=int, default=2)
    parser.add_argument("--study-name", default="qwen-multi-objective")
    parser.add_argument("--optuna-storage-url")
    parser.add_argument("--deterministic-smoke", action="store_true")
    parser.add_argument(
        "--objective-priority-mode",
        choices=OBJECTIVE_PRIORITY_MODES,
        default=os.environ.get("SLM_QWEN_OBJECTIVE_PRIORITY_MODE", OBJECTIVE_PRIORITY_MODE_PARETO),
        help=(
            "Objective transform used before returning values to Optuna/NSGA-II. "
            "Default pareto preserves raw quality and latency."
        ),
    )
    parser.add_argument(
        "--objective-quality-target-retention",
        type=float,
        default=_parse_optional_float_env("SLM_QWEN_OBJECTIVE_QUALITY_TARGET_RETENTION"),
        help=(
            "Baseline-relative quality retention target used by quality_saturated_latency mode, "
            "for example 0.85. Unset preserves raw quality."
        ),
    )
    parser.add_argument(
        "--objective-quality-weight",
        type=float,
        default=float(os.environ.get("SLM_QWEN_OBJECTIVE_QUALITY_WEIGHT", "1.0")),
        help="Positive multiplier applied to the optimizer quality objective. Default: 1.0",
    )
    parser.add_argument(
        "--objective-latency-weight",
        type=float,
        default=float(os.environ.get("SLM_QWEN_OBJECTIVE_LATENCY_WEIGHT", "1.0")),
        help="Positive multiplier applied to the optimizer latency objective. Default: 1.0",
    )
    parser.add_argument(
        "--enable-replay-materialization",
        action="store_true",
        default=os.environ.get("SLM_QWEN_REPLAY_ENABLED", "0") == "1",
        help="Run materialization replay from a completed qwen-multi-objective report instead of search.",
    )
    parser.add_argument(
        "--replay-source-priority",
        choices=REPLAY_SOURCE_PRIORITIES,
        default=os.environ.get("SLM_QWEN_REPLAY_SOURCE_PRIORITY", REPLAY_SOURCE_PRIORITY_MLFLOW_THEN_JOB_DIR),
    )
    parser.add_argument(
        "--replay-source-job-dir",
        type=Path,
        default=Path(os.environ["SLM_QWEN_REPLAY_SOURCE_JOB_DIR"])
        if os.environ.get("SLM_QWEN_REPLAY_SOURCE_JOB_DIR")
        else None,
    )
    parser.add_argument(
        "--replay-source-mlflow-run-id",
        default=os.environ.get("SLM_QWEN_REPLAY_SOURCE_MLFLOW_RUN_ID"),
    )
    parser.add_argument(
        "--replay-selection-mode",
        choices=REPLAY_SELECTION_MODES,
        default=os.environ.get("SLM_QWEN_REPLAY_SELECTION_MODE", ""),
    )
    parser.add_argument(
        "--replay-trial-numbers",
        default=os.environ.get("SLM_QWEN_REPLAY_TRIAL_NUMBERS", ""),
        help="Comma-separated completed trial numbers to materialize in explicit replay mode.",
    )
    parser.add_argument(
        "--replay-strict-source-config",
        action="store_true",
        default=os.environ.get("SLM_QWEN_REPLAY_STRICT_SOURCE_CONFIG", "0") == "1",
    )
    parser.add_argument(
        "--max-loss-regression",
        type=float,
        default=float(os.environ.get("SLM_QWEN_MAX_LOSS_REGRESSION", "0.05")),
        help="Maximum accepted heldout loss/perplexity regression for search-time quality gates. Default: 0.05",
    )
    parser.add_argument(
        "--heldout-prompt-file",
        type=Path,
        default=Path(os.environ["SLM_QWEN_HELDOUT_PROMPT_FILE"])
        if os.environ.get("SLM_QWEN_HELDOUT_PROMPT_FILE")
        else None,
        help="Required .txt or .json held-out prompt file when lean materialization quality search is enabled.",
    )
    parser.add_argument(
        "--prompt-source",
        choices=PROMPT_SOURCES,
        default=os.environ.get("SLM_QWEN_PROMPT_SOURCE", ""),
        help="Prompt source for quality proxy, KD, and benchmark split metadata: prompt_file or tinybenchmarks.",
    )
    parser.add_argument(
        "--kd-prompt-file",
        type=Path,
        default=Path(os.environ["SLM_QWEN_KD_PROMPT_FILE"]) if os.environ.get("SLM_QWEN_KD_PROMPT_FILE") else None,
    )
    parser.add_argument(
        "--benchmark-prompt-file",
        type=Path,
        default=Path(os.environ["SLM_QWEN_BENCHMARK_PROMPT_FILE"])
        if os.environ.get("SLM_QWEN_BENCHMARK_PROMPT_FILE")
        else None,
    )
    parser.add_argument(
        "--tinybenchmarks-split-datasets",
        default=os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_DATASETS", ""),
        help="Comma-separated tinyBenchmarks source datasets used to construct quality_proxy, kd, and benchmark splits.",
    )
    parser.add_argument(
        "--tinybenchmarks-split-dataset-weights",
        default=os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_DATASET_WEIGHTS", ""),
        help="Optional dataset weights, for example mmlu=0.4,winogrande=0.3,gsm8k=0.3.",
    )
    parser.add_argument(
        "--tinybenchmarks-split-ratios",
        default=os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_RATIOS", ""),
        help="Split ratios, for example quality_proxy=0.2,kd=0.3,benchmark=0.5.",
    )
    parser.add_argument(
        "--tinybenchmarks-split-seed",
        type=int,
        default=int(os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_SEED", str(DEFAULT_TINYBENCHMARK_SPLIT_SEED))),
    )
    parser.add_argument(
        "--tinybenchmarks-split-version",
        default=os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_VERSION", DEFAULT_TINYBENCHMARK_SPLIT_VERSION),
    )
    parser.add_argument(
        "--tinybenchmarks-split-source-file",
        type=Path,
        default=Path(os.environ["SLM_QWEN_TINYBENCHMARK_SPLIT_SOURCE_FILE"])
        if os.environ.get("SLM_QWEN_TINYBENCHMARK_SPLIT_SOURCE_FILE")
        else None,
    )
    parser.add_argument("--tinybenchmarks-tasks", default=",".join(DEFAULT_TINYBENCHMARK_TASKS))
    parser.add_argument("--tinybenchmarks-limit", type=int)
    parser.add_argument("--tinybenchmarks-generation-max-tokens", type=int)
    parser.add_argument(
        "--width-keep-ratios",
        default=os.environ.get("SLM_QWEN_WIDTH_KEEP_RATIOS", "1.0"),
        help="Comma-separated width keep ratios for the Qwen search space. Default: 1.0",
    )
    parser.add_argument(
        "--width-keep-ratios-by-target",
        default=os.environ.get("SLM_QWEN_WIDTH_KEEP_RATIOS_BY_TARGET", ""),
        help=(
            "Optional semicolon-separated target-specific width keep ratios, "
            "for example self_attn=0.95,0.99;mlp=0.90,0.95. "
            "Targets not listed fall back to --width-keep-ratios."
        ),
    )
    parser.add_argument(
        "--width-targets",
        default=os.environ.get("SLM_QWEN_WIDTH_TARGETS", "self_attn,mlp"),
        help="Comma-separated width targets for the Qwen search space. Default: self_attn,mlp",
    )
    parser.add_argument("--benchmark-iterations", type=int, default=int(os.environ.get("SLM_QWEN_BENCHMARK_ITERATIONS", "3")))
    parser.add_argument("--benchmark-max-new-tokens", type=int, default=int(os.environ.get("SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS", "16")))
    parser.add_argument(
        "--benchmark-prompt-batch-size",
        type=int,
        default=int(os.environ.get("SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE", "1")),
        help="Prompt microbatch size for Qwen generation latency benchmarks. Default: 1.",
    )
    parser.add_argument(
        "--quality-proxy-batch-size",
        type=int,
        default=int(os.environ.get("SLM_QWEN_QUALITY_PROXY_BATCH_SIZE", "8")),
        help="Prompt microbatch size for quality-proxy heldout loss. Default: 8.",
    )
    parser.add_argument(
        "--benchmark-data-sharding-mode",
        choices=BENCHMARK_DATA_SHARDING_MODES,
        default=os.environ.get("SLM_QWEN_BENCHMARK_DATA_SHARDING_MODE", BENCHMARK_DATA_SHARDING_SPLIT),
        help="How parallel deployment benchmark workers handle prompt data: split or replicate. Default: split.",
    )
    parser.add_argument(
        "--search-benchmark-iterations",
        type=int,
        default=_parse_optional_int_env("SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS"),
        help="Search proxy latency benchmark iterations. Defaults to --benchmark-iterations when unset.",
    )
    parser.add_argument(
        "--search-benchmark-warmup-iterations",
        type=int,
        default=_parse_optional_int_env("SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS"),
        help="Search proxy latency warmup iterations. Defaults to quality-search warmup when unset.",
    )
    parser.add_argument(
        "--search-benchmark-max-new-tokens",
        type=int,
        default=_parse_optional_int_env("SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS"),
        help="Search proxy latency max_new_tokens. Defaults to --benchmark-max-new-tokens when unset.",
    )
    parser.add_argument(
        "--benchmark-torch-dtype",
        choices=BENCHMARK_TORCH_DTYPES,
        default=os.environ.get("SLM_QWEN_BENCHMARK_TORCH_DTYPE", "auto"),
        help="Torch dtype for baseline and deployment benchmark model loading. Default: auto.",
    )
    parser.add_argument(
        "--benchmark-isolation-mode",
        type=_parse_benchmark_isolation_mode,
        choices=BENCHMARK_ISOLATION_MODES,
        default=_parse_benchmark_isolation_mode(
            os.environ.get("SLM_QWEN_BENCHMARK_ISOLATION_MODE", BENCHMARK_ISOLATION_NONE)
        ),
        help="Per-trial deployment benchmark isolation mode. Default: none.",
    )
    parser.add_argument(
        "--benchmark-isolation-interval-trials",
        type=int,
        default=int(os.environ.get("SLM_QWEN_BENCHMARK_ISOLATION_INTERVAL_TRIALS", "1")),
        help="Apply benchmark isolation every N per-trial deployment benchmarks. Default: 1.",
    )
    parser.add_argument(
        "--benchmark-isolation-sample-rate",
        type=float,
        default=float(os.environ.get("SLM_QWEN_BENCHMARK_ISOLATION_SAMPLE_RATE", "1.0")),
        help="Deterministic per-trial benchmark isolation sample rate in [0.0, 1.0]. Default: 1.0.",
    )
    parser.add_argument(
        "--save-baseline-artifact",
        action="store_true",
        default=os.environ.get("SLM_QWEN_SAVE_BASELINE_ARTIFACT", "0") == "1",
        help="Persist a copy of the baseline model artifact before benchmarking. Default: disabled.",
    )
    parser.add_argument(
        "--skip-baseline-benchmark",
        action="store_true",
        default=os.environ.get("SLM_QWEN_SKIP_BASELINE_BENCHMARK", "0") == "1",
        help="Reuse a verified previous baseline report instead of running baseline quality and latency benchmarks.",
    )
    parser.add_argument(
        "--baseline-reuse-source-job",
        default=os.environ.get("SLM_QWEN_BASELINE_REUSE_SOURCE_JOB"),
        help="Optional previous optimizer job name used as baseline reuse provenance.",
    )
    parser.add_argument(
        "--baseline-reuse-source-dir",
        type=Path,
        default=Path(os.environ["SLM_QWEN_BASELINE_REUSE_SOURCE_DIR"])
        if os.environ.get("SLM_QWEN_BASELINE_REUSE_SOURCE_DIR")
        else None,
        help="Previous optimizer job result directory containing baseline/qwen-baseline-report.json.",
    )
    parser.add_argument(
        "--baseline-reuse-mismatch-policy",
        choices=BASELINE_REUSE_MISMATCH_POLICIES,
        default=os.environ.get("SLM_QWEN_BASELINE_REUSE_MISMATCH_POLICY", BASELINE_REUSE_POLICY_FAIL),
        help="Baseline reuse mismatch policy: fail or warn. Default: fail.",
    )
    parser.add_argument(
        "--baseline-gpu-devices",
        default=os.environ.get("SLM_QWEN_BASELINE_GPU_DEVICES", ""),
        help="Optional comma-separated GPU identifiers for parallel baseline accuracy and latency benchmarking.",
    )
    parser.add_argument(
        "--baseline-max-parallelism",
        type=int,
        default=int(os.environ.get("SLM_QWEN_BASELINE_MAX_PARALLELISM", "1")),
        help="Maximum concurrent baseline benchmark workers. Default: 1",
    )
    parser.add_argument(
        "--benchmark-gpu-devices",
        default=os.environ.get("SLM_QWEN_BENCHMARK_GPU_DEVICES", ""),
        help="Optional comma-separated GPU identifiers for parallel finalist benchmarking.",
    )
    parser.add_argument(
        "--benchmark-max-parallelism",
        type=int,
        default=int(os.environ.get("SLM_QWEN_BENCHMARK_MAX_PARALLELISM", "1")),
    )
    parser.add_argument(
        "--finalist-materialization-parallelism",
        type=int,
        default=int(os.environ.get("SLM_QWEN_FINALIST_MATERIALIZATION_PARALLELISM", "1")),
        help="Maximum concurrent finalist materialization/KD workers. Default: 1",
    )
    parser.add_argument(
        "--kd-gpu-devices",
        default=os.environ.get("SLM_QWEN_KD_GPU_DEVICES", ""),
        help=(
            "Optional comma-separated CUDA device identifiers exposed to each finalist materialization/KD worker. "
            "Unset preserves the process CUDA visibility."
        ),
    )
    parser.add_argument(
        "--search-gpu-devices",
        default=os.environ.get("SLM_QWEN_SEARCH_GPU_DEVICES", ""),
        help="Optional comma-separated GPU identifiers for parallel optimization search workers.",
    )
    parser.add_argument(
        "--search-parallelism",
        type=int,
        default=int(os.environ.get("SLM_QWEN_SEARCH_PARALLELISM", "1")),
        help="Maximum concurrent optimization search workers. Default: 1",
    )
    parser.add_argument(
        "--search-workers-per-gpu",
        type=int,
        default=int(os.environ.get("SLM_QWEN_SEARCH_WORKERS_PER_GPU", "1")),
        help="Maximum optimization search workers assigned to each configured search GPU. Default: 1",
    )
    parser.add_argument("--finalist-top-k", type=int, default=int(os.environ.get("SLM_QWEN_FINALIST_TOP_K", "3")))
    parser.add_argument(
        "--finalist-selection-mode",
        choices=FINALIST_SELECTION_MODES,
        default=os.environ.get("SLM_QWEN_FINALIST_SELECTION_MODE", FINALIST_SELECTION_QUALITY_FIRST),
        help="Ranking mode for extra top-k finalists after retained Pareto finalists. Default: quality_first.",
    )
    parser.add_argument(
        "--pareto-finalist-top-k",
        type=int,
        default=_parse_optional_int_env("SLM_QWEN_PARETO_FINALIST_TOP_K"),
        help="Maximum Pareto candidates retained as finalists. Unset or negative keeps all Pareto candidates.",
    )
    parser.add_argument("--disable-latency-calibration", action="store_true")
    parser.add_argument(
        "--latency-calibration-count",
        type=int,
        default=int(os.environ.get("SLM_QWEN_LATENCY_CALIBRATION_COUNT", "3")),
    )
    parser.add_argument(
        "--latency-calibration-pct-gap-threshold",
        type=float,
        default=float(os.environ.get("SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD", "2.0")),
        help="Relative pair-gap tolerance in percentage points for practical latency calibration alignment. Default: 2.0",
    )
    parser.add_argument(
        "--latency-calibration-min-relative-gap-aligned-rate",
        type=float,
        default=float(
            os.environ.get(
                "SLM_QWEN_LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE",
                str(LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE),
            )
        ),
        help="Minimum relative-gap aligned pair rate for healthy latency proxy calibration. Default: 0.5",
    )
    parser.add_argument(
        "--latency-calibration-min-directional-agreement-rate",
        type=float,
        default=float(
            os.environ.get(
                "SLM_QWEN_LATENCY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE",
                str(LATENCY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE),
            )
        ),
        help="Minimum directional agreement rate for healthy latency proxy calibration. Default: 0.6",
    )
    parser.add_argument(
        "--latency-calibration-min-r-squared",
        type=float,
        default=float(
            os.environ.get(
                "SLM_QWEN_LATENCY_CALIBRATION_MIN_R_SQUARED",
                str(LATENCY_CALIBRATION_MIN_R_SQUARED),
            )
        ),
        help="Minimum R-squared for healthy latency proxy calibration. Default: 0.25",
    )
    parser.add_argument(
        "--enable-deployment-confirmed-finalist-ranking",
        action="store_true",
        default=os.environ.get("SLM_QWEN_ENABLE_DEPLOYMENT_CONFIRMED_FINALIST_RANKING", "0") == "1",
        help="Order finalist report rows by deployment-confirmed throughput/latency when calibration is weak.",
    )
    parser.add_argument(
        "--enable-checkpoint-materialization",
        action="store_true",
        default=os.environ.get("SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION", "0") == "1",
    )
    parser.add_argument(
        "--checkpoint-interval-trials",
        type=int,
        default=int(os.environ.get("SLM_QWEN_CHECKPOINT_INTERVAL_TRIALS", "0")),
    )
    parser.add_argument(
        "--checkpoint-interval-seconds",
        type=float,
        default=float(os.environ.get("SLM_QWEN_CHECKPOINT_INTERVAL_SECONDS", "0")),
    )
    parser.add_argument("--checkpoint-top-k", type=int, default=int(os.environ.get("SLM_QWEN_CHECKPOINT_TOP_K", "1")))
    parser.add_argument(
        "--checkpoint-retention-limit",
        type=int,
        default=int(os.environ.get("SLM_QWEN_CHECKPOINT_RETENTION_LIMIT", "1")),
    )
    parser.add_argument(
        "--checkpoint-selection-mode",
        choices=CHECKPOINT_SELECTION_MODES,
        default=os.environ.get("SLM_QWEN_CHECKPOINT_SELECTION_MODE", CHECKPOINT_SELECTION_BEST_SO_FAR),
        help="Checkpoint candidate selection mode. best_so_far ranks current candidates; interval_aligned targets exact trial-number interval boundaries.",
    )
    parser.add_argument(
        "--disable-checkpoint-tinybenchmarks",
        action="store_true",
        default=os.environ.get("SLM_QWEN_CHECKPOINT_TINYBENCHMARKS", "1") == "0",
        help="Skip tinyBenchmarks for periodic checkpoint materializations only.",
    )
    parser.add_argument("--min-free-disk-gb", type=float, default=float(os.environ.get("SLM_QWEN_MIN_FREE_DISK_GB", "50")))
    parser.add_argument(
        "--fail-hard-on-candidate-failures",
        action="store_true",
        default=os.environ.get("SLM_QWEN_FAIL_HARD_ON_CANDIDATE_FAILURES", "0") == "1",
        help=(
            "Exit non-zero when any trial/finalist candidate fails, even if the optimizer reached a normal "
            "success stop condition. Default: disabled."
        ),
    )
    parser.add_argument(
        "--disable-adaptive-reject-learning",
        action="store_true",
        default=os.environ.get("SLM_QWEN_ADAPTIVE_REJECT_LEARNING_ENABLED", "1") == "0",
        help="Disable adaptive learning from quality-gate rejects. Default: enabled.",
    )
    parser.add_argument(
        "--enable-adaptive-reject-pruning",
        action="store_true",
        default=os.environ.get("SLM_QWEN_ADAPTIVE_REJECT_PRUNING_ENABLED", "0") == "1",
        help="Enable hard-pruning for high-confidence quality-gate reject regions. Default: disabled.",
    )
    parser.add_argument(
        "--adaptive-reject-min-samples",
        type=int,
        default=int(os.environ.get("SLM_QWEN_ADAPTIVE_REJECT_MIN_SAMPLES", "50")),
        help="Minimum region samples before adaptive reject biasing or pruning can apply. Default: 50.",
    )
    parser.add_argument(
        "--adaptive-reject-confidence-threshold",
        type=float,
        default=float(os.environ.get("SLM_QWEN_ADAPTIVE_REJECT_CONFIDENCE_THRESHOLD", "0.85")),
        help="Reject-rate confidence threshold before adaptive action can apply. Default: 0.85.",
    )
    parser.add_argument(
        "--adaptive-reject-max-bias-multiplier",
        type=float,
        default=float(os.environ.get("SLM_QWEN_ADAPTIVE_REJECT_MAX_BIAS_MULTIPLIER", "0.5")),
        help="Objective score multiplier applied to high-risk regions in bias-only mode. Default: 0.5.",
    )
    parser.add_argument(
        "--disable-adaptive-search-weights",
        action="store_true",
        default=os.environ.get("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHTS_ENABLED", "1") == "0",
        help="Disable adaptive depth/width search weights. Default: enabled.",
    )
    parser.add_argument(
        "--adaptive-search-weight-min-samples",
        type=int,
        default=int(os.environ.get("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_SAMPLES", "50")),
    )
    parser.add_argument(
        "--adaptive-search-weight-reward-weight",
        type=float,
        default=float(os.environ.get("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REWARD_WEIGHT", "1.0")),
    )
    parser.add_argument(
        "--adaptive-search-weight-reject-weight",
        type=float,
        default=float(os.environ.get("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REJECT_WEIGHT", "0.75")),
    )
    parser.add_argument(
        "--adaptive-search-weight-exploration-weight",
        type=float,
        default=float(os.environ.get("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_EXPLORATION_WEIGHT", "0.5")),
    )
    parser.add_argument(
        "--adaptive-search-weight-coverage-weight",
        type=float,
        default=float(os.environ.get("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_COVERAGE_WEIGHT", "0.75")),
    )
    parser.add_argument(
        "--adaptive-search-weight-min-weight",
        type=float,
        default=float(os.environ.get("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_WEIGHT", "0.20")),
    )
    parser.add_argument(
        "--adaptive-search-weight-max-weight",
        type=float,
        default=float(os.environ.get("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MAX_WEIGHT", "2.50")),
    )
    parser.add_argument(
        "--enable-adaptive-search-weight-hard-pruning",
        action="store_true",
        default=os.environ.get("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNING_ENABLED", "0") == "1",
        help="Enable hard-pruning for adaptive search weight regions. Default: disabled.",
    )
    parser.add_argument(
        "--adaptive-search-weight-hard-prune-min-samples",
        type=int,
        default=int(os.environ.get("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_MIN_SAMPLES", "200")),
    )
    parser.add_argument(
        "--adaptive-search-weight-hard-prune-reject-rate",
        type=float,
        default=float(os.environ.get("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_REJECT_RATE", "0.95")),
    )
    parser.add_argument(
        "--adaptive-search-weight-dimensions",
        default=os.environ.get(
            "SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_DIMENSIONS",
            ",".join(ADAPTIVE_SEARCH_WEIGHT_DEFAULT_DIMENSIONS),
        ),
    )
    parser.add_argument("--mlflow-tracking-uri")
    parser.add_argument("--mlflow-experiment-name", default="qwen-multi-objective")
    parser.add_argument("--disable-width-group-discovery", action="store_true")
    parser.add_argument("--width-group-discovery-max-workers", type=int)
    parser.add_argument("--width-group-include-weight-magnitude", action="store_true")
    parser.add_argument(
        "--width-group-score-strategy",
        choices=("none", "weight_magnitude"),
        default=os.environ.get("SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY", "none"),
    )
    parser.add_argument(
        "--width-group-score-top-k-per-bucket",
        type=int,
        default=_parse_optional_int_env("SLM_QWEN_WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET"),
    )
    parser.add_argument(
        "--width-group-discovery-cache-mode",
        choices=DISCOVERY_CACHE_MODES,
        default=os.environ.get("SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_MODE", "auto"),
        help="Persistent width-group discovery cache mode. Default: auto.",
    )
    parser.add_argument(
        "--width-group-discovery-order",
        default=os.environ.get("SLM_QWEN_WIDTH_GROUP_DISCOVERY_ORDER", ",".join(DISCOVERY_CACHE_DEFAULT_ORDER)),
        help="Comma-separated discovery priority order using cache,cuda,cpu. Default: cache,cuda,cpu.",
    )
    parser.add_argument(
        "--width-group-discovery-cache-dir",
        default=os.environ.get("SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_DIR"),
        help="Optional persistent width-group discovery cache directory override.",
    )
    parser.add_argument("--width-group-layer-min", type=int)
    parser.add_argument("--width-group-layer-max", type=int)
    parser.add_argument(
        "--width-group-targets",
        default=os.environ.get("SLM_QWEN_WIDTH_GROUP_TARGETS", ""),
        help="Optional comma-separated target-family constraint for structured width-group sampling.",
    )
    parser.add_argument(
        "--width-group-max-groups-per-trial",
        type=int,
        default=int(os.environ.get("SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL", "1")),
    )
    parser.add_argument(
        "--width-group-max-groups-per-trial-by-target",
        default=os.environ.get("SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET", ""),
        help=(
            "Optional semicolon-separated target-specific max group caps, "
            "for example mlp=2;self_attn=0. Targets not listed fall back to --width-group-max-groups-per-trial."
        ),
    )
    parser.add_argument(
        "--width-materialization-policy",
        choices=WIDTH_MATERIALIZATION_POLICIES,
        default=os.environ.get("SLM_QWEN_WIDTH_MATERIALIZATION_POLICY", WIDTH_MATERIALIZATION_POLICY_HF_STRUCTURAL),
        help="Width search materialization compatibility policy. Default: hf_structural.",
    )
    parser.add_argument(
        "--enable-uniform-attention-width-pruning",
        action="store_true",
        default=os.environ.get("SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED", "0") == "1",
        help="Enable uniform all-layer attention-head width pruning choices under hf_structural.",
    )
    parser.add_argument(
        "--uniform-attention-heads-removed-per-layer",
        default=os.environ.get("SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER", "1"),
        help="Comma-separated uniform attention head removal counts per layer to expose when uniform attention pruning is enabled.",
    )
    parser.add_argument(
        "--enable-layer-local-attention-width-pruning",
        action="store_true",
        default=os.environ.get("SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED", "0") == "1",
        help="Enable layer-local complete-KV-unit attention width choices under hf_structural.",
    )
    parser.add_argument(
        "--enable-width-group-slots",
        action="store_true",
        default=os.environ.get("SLM_QWEN_WIDTH_GROUP_SLOTS_ENABLED", "0") == "1",
        help="Enable multi-slot structured width-group selection across target families and layers.",
    )
    parser.add_argument(
        "--width-group-search-mode",
        choices=WIDTH_GROUP_SEARCH_MODES,
        default=os.environ.get("SLM_QWEN_WIDTH_GROUP_SEARCH_MODE", WIDTH_GROUP_SEARCH_MODE_STRUCTURED),
        help=(
            "Structured width search mode. Use prefiltered_categorical_bundles to expose bounded, "
            "materializable width bundles as native Optuna categoricals. Default: structured."
        ),
    )
    parser.add_argument(
        "--width-recipe-bundle-catalog-seed",
        type=int,
        default=int(os.environ.get("SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_SEED", "1347")),
        help="Deterministic seed for prefiltered categorical width bundle catalog generation. Default: 1347.",
    )
    parser.add_argument(
        "--width-recipe-bundle-catalog-target",
        type=int,
        default=int(os.environ.get("SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_TARGET", "5000")),
        help="Target number of prefiltered categorical width bundles. Default: 5000.",
    )
    parser.add_argument(
        "--width-recipe-bundle-catalog-hard-cap",
        type=int,
        default=int(os.environ.get("SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP", "50000")),
        help="Hard maximum number of prefiltered categorical width bundles. Default: 50000.",
    )
    parser.add_argument(
        "--width-recipe-bundle-per-stratum-limit",
        type=int,
        default=int(os.environ.get("SLM_QWEN_WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT", "32")),
        help="Maximum width choices retained per recipe-catalog stratum before bundling. Default: 32.",
    )
    parser.add_argument(
        "--disable-width-recipe-bundle-ranked-selection",
        action="store_true",
        default=os.environ.get("SLM_QWEN_WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED", "1") == "0",
        help="Disable score-rank ordering inside recipe-bundle strata and use seeded catalog ordering only.",
    )
    parser.add_argument(
        "--strict-search-space-efficiency",
        action="store_true",
        default=os.environ.get("SLM_QWEN_STRICT_SEARCH_SPACE_EFFICIENCY", "0") == "1",
        help="Fail during preflight when search-space efficiency warnings are present. Default: warn only.",
    )
    parser.add_argument(
        "--search-space-efficiency-duplicate-pruned-rate-warning",
        type=float,
        default=float(
            os.environ.get(
                "SLM_QWEN_SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING",
                str(SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING),
            )
        ),
        help="Duplicate-pruned rate that marks search-space efficiency as warning. Default: 0.20.",
    )
    parser.add_argument(
        "--search-space-efficiency-min-capacity-multiplier",
        type=float,
        default=float(
            os.environ.get(
                "SLM_QWEN_SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER",
                str(SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER),
            )
        ),
        help="Minimum estimated recipe capacity multiple versus requested trials before warning. Default: 2.0.",
    )
    parser.add_argument(
        "--depth-layer-min",
        type=int,
        default=_parse_optional_int_env("SLM_QWEN_DEPTH_LAYER_MIN", default=20),
    )
    parser.add_argument(
        "--depth-layer-max",
        type=int,
        default=_parse_optional_int_env("SLM_QWEN_DEPTH_LAYER_MAX", default=26),
    )
    parser.add_argument(
        "--depth-layer-counts",
        default=_parse_str_env("SLM_QWEN_DEPTH_LAYER_COUNTS", default="1,2"),
    )
    parser.add_argument(
        "--allow-width-dense-fallback",
        action="store_true",
        default=os.environ.get("SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK", "0") == "1",
        help="Allow smoke-only dense masked width artifact materialization until structural width compaction lands.",
    )
    parser.add_argument("--run-until", default=os.environ.get("SLM_QWEN_RUN_UNTIL"))
    parser.add_argument(
        "--min-duration-seconds",
        type=float,
        default=float(os.environ["SLM_QWEN_MIN_DURATION_SECONDS"])
        if os.environ.get("SLM_QWEN_MIN_DURATION_SECONDS")
        else None,
    )
    parser.add_argument(
        "--max-deadline-trials",
        type=int,
        default=int(os.environ.get("SLM_QWEN_MAX_DEADLINE_TRIALS", "100000")),
    )
    parser.add_argument(
        "--materialization-policy",
        choices=MATERIALIZATION_POLICIES,
        default=os.environ.get("SLM_QWEN_MATERIALIZATION_POLICY", MATERIALIZATION_POLICY_LEAN),
    )
    parser.add_argument(
        "--per-trial-kd-enabled",
        "--enable-per-trial-kd",
        dest="per_trial_kd_enabled",
        action="store_true",
        default=os.environ.get("SLM_QWEN_PER_TRIAL_KD_ENABLED", "0") == "1",
        help="Run KD for accepted per-trial materialized candidates. Default: disabled.",
    )
    parser.add_argument(
        "--per-trial-tinybenchmarks-enabled",
        "--enable-per-trial-tinybenchmarks",
        dest="per_trial_tinybenchmarks_enabled",
        action="store_true",
        default=os.environ.get("SLM_QWEN_PER_TRIAL_TINYBENCHMARKS_ENABLED", "0") == "1",
        help="Run tinyBenchmarks for accepted per-trial materialized candidates. Default: disabled.",
    )
    parser.add_argument(
        "--per-trial-deployment-benchmark-mode",
        choices=PER_TRIAL_DEPLOYMENT_BENCHMARK_MODES,
        default=os.environ.get(
            "SLM_QWEN_PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE",
            PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED,
        ),
        help="Deployment benchmark mode for accepted per-trial materialized candidates. Default: deferred.",
    )
    parser.add_argument(
        "--per-trial-quality-gate-stage",
        choices=PER_TRIAL_QUALITY_GATE_STAGES,
        default=os.environ.get("SLM_QWEN_PER_TRIAL_QUALITY_GATE_STAGE", ""),
        help=(
            "Quality gate stage for per-trial mode. Empty default resolves to post_kd_materialized for "
            "per-trial mode and masked_proxy for lean mode."
        ),
    )
    parser.add_argument(
        "--deferred-benchmark-objective-latency-source",
        choices=DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCES,
        default=os.environ.get(
            "SLM_QWEN_DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE",
            DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE_SEARCH_PROXY,
        ),
        help="Objective latency source while per-trial deployment benchmarks are deferred. Default: search_proxy.",
    )
    parser.add_argument(
        "--per-trial-optimizer-latency-source",
        choices=PER_TRIAL_OPTIMIZER_LATENCY_SOURCES,
        default=os.environ.get(
            "SLM_QWEN_PER_TRIAL_OPTIMIZER_LATENCY_SOURCE",
            PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_SEARCH_PROXY,
        ),
        help="Latency source returned to Optuna for per-trial deferred candidates. Default: search_proxy.",
    )
    parser.add_argument(
        "--materialized-probe-benchmark-iterations",
        type=int,
        default=_parse_optional_int_env("SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_ITERATIONS", default=None),
        help="Materialized latency-probe iterations. Default: effective search benchmark iterations.",
    )
    parser.add_argument(
        "--materialized-probe-benchmark-warmup-iterations",
        type=int,
        default=_parse_optional_int_env("SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_WARMUP_ITERATIONS", default=None),
        help="Materialized latency-probe warmup iterations. Default: effective search benchmark warmup iterations.",
    )
    parser.add_argument(
        "--materialized-probe-max-new-tokens",
        type=int,
        default=_parse_optional_int_env("SLM_QWEN_MATERIALIZED_PROBE_MAX_NEW_TOKENS", default=None),
        help="Materialized latency-probe max_new_tokens. Default: effective search benchmark max_new_tokens.",
    )
    parser.add_argument(
        "--kd-mode",
        choices=KD_MODES,
        default=os.environ.get("SLM_QWEN_KD_MODE", KD_MODE_QWEN_TEACHER_STUDENT),
        help="KD mode for materialized Qwen finalists. Default: qwen-teacher-student",
    )
    parser.add_argument(
        "--kd-epochs",
        type=int,
        default=int(os.environ.get("SLM_QWEN_KD_EPOCHS", "100")),
        help="KD epochs for materialized Qwen finalists. Default: 100",
    )
    parser.add_argument(
        "--kd-device-strategy",
        choices=KD_DEVICE_STRATEGIES,
        default=os.environ.get("SLM_QWEN_KD_DEVICE_STRATEGY", KD_DEVICE_STRATEGY_AUTO),
        help="KD teacher/student placement strategy. Default: auto",
    )
    parser.add_argument("--kd-teacher-device", default=os.environ.get("SLM_QWEN_KD_TEACHER_DEVICE"))
    parser.add_argument("--kd-student-device", default=os.environ.get("SLM_QWEN_KD_STUDENT_DEVICE"))
    parser.add_argument(
        "--kd-optimizer",
        choices=KD_OPTIMIZERS,
        default=os.environ.get("SLM_QWEN_KD_OPTIMIZER", KD_OPTIMIZER_SGD),
        help="Optimizer for Qwen teacher-student KD. Default: sgd",
    )
    parser.add_argument(
        "--kd-torch-dtype",
        default=os.environ.get("SLM_QWEN_KD_TORCH_DTYPE", "auto"),
        help="Torch dtype for Qwen KD model loading: auto, default, float16, bfloat16, or float32.",
    )
    parser.add_argument(
        "--kd-allow-high-memory",
        action="store_true",
        default=os.environ.get("SLM_QWEN_KD_ALLOW_HIGH_MEMORY", "0") == "1",
        help="Allow high-memory single-GPU KD modes such as AdamW.",
    )
    parser.add_argument(
        "--kd-mlflow-log-interval",
        type=int,
        default=int(os.environ.get("SLM_QWEN_KD_MLFLOW_LOG_INTERVAL", "1")),
        help="Log KD loss to MLflow every N epochs and always on the final epoch. Default: 1",
    )
    args = parser.parse_args(argv)
    run_config = QwenMultiObjectiveConfig(
            run_id=args.run_id,
            job_name=args.job_name,
            output_dir=args.output_dir,
            model_id=args.model_id,
            local_files_only=not args.allow_downloads,
            device=args.device,
            trial_count=args.trial_count,
            study_name=args.study_name,
            optuna_storage_url=args.optuna_storage_url,
            use_optuna=not args.deterministic_smoke,
            objective_priority_mode=args.objective_priority_mode,
            objective_quality_target_retention=args.objective_quality_target_retention,
            objective_quality_weight=args.objective_quality_weight,
            objective_latency_weight=args.objective_latency_weight,
            max_loss_regression=args.max_loss_regression,
            heldout_prompt_file=args.heldout_prompt_file,
            prompt_source=args.prompt_source,
            kd_prompt_file=args.kd_prompt_file,
            benchmark_prompt_file=args.benchmark_prompt_file,
            tinybenchmarks_split_datasets=_parse_optional_csv_values(args.tinybenchmarks_split_datasets),
            tinybenchmarks_split_dataset_weights=_parse_key_float_map(
                args.tinybenchmarks_split_dataset_weights,
                field_name="tinybenchmarks_split_dataset_weights",
            ),
            tinybenchmarks_split_ratios=_parse_key_float_map(
                args.tinybenchmarks_split_ratios,
                field_name="tinybenchmarks_split_ratios",
            ),
            tinybenchmarks_split_seed=args.tinybenchmarks_split_seed,
            tinybenchmarks_split_version=args.tinybenchmarks_split_version,
            tinybenchmarks_split_source_file=args.tinybenchmarks_split_source_file,
            search_space_efficiency_strict=args.strict_search_space_efficiency,
            search_space_efficiency_duplicate_pruned_rate_warning=(
                args.search_space_efficiency_duplicate_pruned_rate_warning
            ),
            search_space_efficiency_min_capacity_multiplier=args.search_space_efficiency_min_capacity_multiplier,
            search_space=QwenMultiObjectiveSearchSpace(
                depth_layer_min=args.depth_layer_min,
                depth_layer_max=args.depth_layer_max,
                depth_layer_counts=_parse_int_csv_values(args.depth_layer_counts, field_name="depth_layer_counts"),
                width_keep_ratios=_parse_width_keep_ratios(args.width_keep_ratios),
                width_keep_ratios_by_target=_parse_width_keep_ratios_by_target(args.width_keep_ratios_by_target),
                width_targets=_parse_csv_values(args.width_targets, field_name="width_targets"),
                width_group_layer_min=args.width_group_layer_min,
                width_group_layer_max=args.width_group_layer_max,
                width_group_targets=_parse_optional_csv_values(args.width_group_targets),
                width_group_max_groups_per_trial=args.width_group_max_groups_per_trial,
                width_group_max_groups_per_trial_by_target=_parse_width_group_caps_by_target(
                    args.width_group_max_groups_per_trial_by_target
                ),
                width_group_slots_enabled=args.enable_width_group_slots,
                width_group_search_mode=args.width_group_search_mode,
                width_recipe_bundle_catalog_seed=args.width_recipe_bundle_catalog_seed,
                width_recipe_bundle_catalog_target=args.width_recipe_bundle_catalog_target,
                width_recipe_bundle_catalog_hard_cap=args.width_recipe_bundle_catalog_hard_cap,
                width_recipe_bundle_per_stratum_limit=args.width_recipe_bundle_per_stratum_limit,
                width_recipe_bundle_ranked_selection_enabled=not args.disable_width_recipe_bundle_ranked_selection,
            ),
            tinybenchmarks_tasks=tuple(task.strip() for task in args.tinybenchmarks_tasks.split(",") if task.strip()),
            tinybenchmarks_limit=args.tinybenchmarks_limit,
            tinybenchmarks_generation_max_tokens=args.tinybenchmarks_generation_max_tokens,
            benchmark_iterations=args.benchmark_iterations,
            benchmark_max_new_tokens=args.benchmark_max_new_tokens,
            benchmark_prompt_batch_size=args.benchmark_prompt_batch_size,
            quality_proxy_batch_size=args.quality_proxy_batch_size,
            benchmark_torch_dtype=args.benchmark_torch_dtype,
            benchmark_data_sharding_mode=args.benchmark_data_sharding_mode,
            benchmark_isolation_mode=args.benchmark_isolation_mode,
            benchmark_isolation_interval_trials=args.benchmark_isolation_interval_trials,
            benchmark_isolation_sample_rate=args.benchmark_isolation_sample_rate,
            save_baseline_artifact=args.save_baseline_artifact,
            skip_baseline_benchmark=args.skip_baseline_benchmark,
            baseline_reuse_source_job=args.baseline_reuse_source_job,
            baseline_reuse_source_dir=args.baseline_reuse_source_dir,
            baseline_reuse_mismatch_policy=args.baseline_reuse_mismatch_policy,
            search_benchmark_iterations=args.search_benchmark_iterations,
            search_benchmark_warmup_iterations=args.search_benchmark_warmup_iterations,
            search_benchmark_max_new_tokens=args.search_benchmark_max_new_tokens,
            baseline_gpu_devices=_parse_baseline_gpu_devices(args.baseline_gpu_devices),
            baseline_max_parallelism=args.baseline_max_parallelism,
            search_gpu_devices=_parse_search_gpu_devices(args.search_gpu_devices),
            search_parallelism=args.search_parallelism,
            search_workers_per_gpu=args.search_workers_per_gpu,
            benchmark_gpu_devices=_parse_benchmark_gpu_devices(args.benchmark_gpu_devices),
            benchmark_max_parallelism=args.benchmark_max_parallelism,
            finalist_materialization_parallelism=args.finalist_materialization_parallelism,
            kd_gpu_devices=_parse_kd_gpu_devices(args.kd_gpu_devices),
            finalist_top_k=args.finalist_top_k,
            finalist_selection_mode=args.finalist_selection_mode,
            pareto_finalist_top_k=args.pareto_finalist_top_k,
            latency_calibration_enabled=not args.disable_latency_calibration,
            latency_calibration_count=args.latency_calibration_count,
            latency_calibration_pct_gap_threshold=args.latency_calibration_pct_gap_threshold,
            latency_calibration_min_relative_gap_aligned_rate=args.latency_calibration_min_relative_gap_aligned_rate,
            latency_calibration_min_directional_agreement_rate=args.latency_calibration_min_directional_agreement_rate,
            latency_calibration_min_r_squared=args.latency_calibration_min_r_squared,
            deployment_confirmed_finalist_ranking_enabled=args.enable_deployment_confirmed_finalist_ranking,
            checkpoint_materialization_enabled=args.enable_checkpoint_materialization,
            checkpoint_interval_trials=args.checkpoint_interval_trials,
            checkpoint_interval_seconds=args.checkpoint_interval_seconds,
            checkpoint_top_k=args.checkpoint_top_k,
            checkpoint_retention_limit=args.checkpoint_retention_limit,
            checkpoint_selection_mode=args.checkpoint_selection_mode,
            checkpoint_tinybenchmarks_enabled=not args.disable_checkpoint_tinybenchmarks,
            min_free_disk_gb=args.min_free_disk_gb,
            fail_hard_on_candidate_failures=args.fail_hard_on_candidate_failures,
            run_until=args.run_until,
            min_duration_seconds=args.min_duration_seconds,
            max_deadline_trials=args.max_deadline_trials,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
            mlflow_experiment_name=args.mlflow_experiment_name,
            materialization_policy=args.materialization_policy,
            per_trial_kd_enabled=args.per_trial_kd_enabled,
            per_trial_tinybenchmarks_enabled=args.per_trial_tinybenchmarks_enabled,
            per_trial_deployment_benchmark_mode=args.per_trial_deployment_benchmark_mode,
            per_trial_quality_gate_stage=args.per_trial_quality_gate_stage,
            deferred_benchmark_objective_latency_source=args.deferred_benchmark_objective_latency_source,
            per_trial_optimizer_latency_source=args.per_trial_optimizer_latency_source,
            materialized_probe_benchmark_iterations=args.materialized_probe_benchmark_iterations,
            materialized_probe_benchmark_warmup_iterations=args.materialized_probe_benchmark_warmup_iterations,
            materialized_probe_max_new_tokens=args.materialized_probe_max_new_tokens,
            kd_mode=args.kd_mode,
            kd_epochs=args.kd_epochs,
            kd_device_strategy=args.kd_device_strategy,
            kd_teacher_device=args.kd_teacher_device,
            kd_student_device=args.kd_student_device,
            kd_optimizer=args.kd_optimizer,
            kd_torch_dtype=args.kd_torch_dtype,
            kd_allow_high_memory=args.kd_allow_high_memory,
            kd_mlflow_log_interval=args.kd_mlflow_log_interval,
            width_group_discovery_enabled=not args.disable_width_group_discovery,
            width_group_discovery_max_workers=args.width_group_discovery_max_workers,
            width_group_include_weight_magnitude=args.width_group_include_weight_magnitude,
            width_group_discovery_cache_mode=args.width_group_discovery_cache_mode,
            width_group_discovery_order=_parse_discovery_order(args.width_group_discovery_order),
            width_group_discovery_cache_dir=args.width_group_discovery_cache_dir,
            width_group_score_strategy=args.width_group_score_strategy,
            width_group_score_top_k_per_bucket=args.width_group_score_top_k_per_bucket,
            width_materialization_policy=args.width_materialization_policy,
            uniform_attention_width_pruning_enabled=args.enable_uniform_attention_width_pruning,
            uniform_attention_heads_removed_per_layer=_parse_positive_int_tuple(
                args.uniform_attention_heads_removed_per_layer,
                field_name="uniform_attention_heads_removed_per_layer",
            ),
            layer_local_attention_width_pruning_enabled=args.enable_layer_local_attention_width_pruning,
            allow_width_dense_fallback=args.allow_width_dense_fallback,
            adaptive_reject_learning_enabled=not args.disable_adaptive_reject_learning,
            adaptive_reject_pruning_enabled=args.enable_adaptive_reject_pruning,
            adaptive_reject_min_samples=args.adaptive_reject_min_samples,
            adaptive_reject_confidence_threshold=args.adaptive_reject_confidence_threshold,
            adaptive_reject_max_bias_multiplier=args.adaptive_reject_max_bias_multiplier,
            adaptive_search_weights_enabled=not args.disable_adaptive_search_weights,
            adaptive_search_weight_min_samples=args.adaptive_search_weight_min_samples,
            adaptive_search_weight_reward_weight=args.adaptive_search_weight_reward_weight,
            adaptive_search_weight_reject_weight=args.adaptive_search_weight_reject_weight,
            adaptive_search_weight_exploration_weight=args.adaptive_search_weight_exploration_weight,
            adaptive_search_weight_coverage_weight=args.adaptive_search_weight_coverage_weight,
            adaptive_search_weight_min_weight=args.adaptive_search_weight_min_weight,
            adaptive_search_weight_max_weight=args.adaptive_search_weight_max_weight,
            adaptive_search_weight_hard_pruning_enabled=args.enable_adaptive_search_weight_hard_pruning,
            adaptive_search_weight_hard_prune_min_samples=args.adaptive_search_weight_hard_prune_min_samples,
            adaptive_search_weight_hard_prune_reject_rate=args.adaptive_search_weight_hard_prune_reject_rate,
            adaptive_search_weight_dimensions=_parse_csv_values(
                args.adaptive_search_weight_dimensions,
                field_name="adaptive_search_weight_dimensions",
            ),
    )
    replay_trial_numbers = (
        _parse_int_csv_values(args.replay_trial_numbers, field_name="replay_trial_numbers")
        if args.replay_trial_numbers.strip()
        else ()
    )
    replay_enabled = bool(
        args.enable_replay_materialization
        or args.replay_source_job_dir is not None
        or args.replay_source_mlflow_run_id
        or replay_trial_numbers
    )
    replay_selection_mode = args.replay_selection_mode or (
        REPLAY_SELECTION_MODE_EXPLICIT if replay_trial_numbers else REPLAY_SELECTION_MODE_HEURISTIC
    )
    if replay_enabled:
        replay_config = QwenReplayConfig(
            enabled=True,
            source_priority=args.replay_source_priority,
            source_job_dir=args.replay_source_job_dir,
            source_mlflow_run_id=args.replay_source_mlflow_run_id,
            selection_mode=replay_selection_mode,
            trial_numbers=replay_trial_numbers,
            strict_source_config=args.replay_strict_source_config,
        )
        report = run_qwen_multi_objective_replay(run_config, replay_config)
    else:
        report = run_qwen_multi_objective_optimization(run_config)
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    decision = _optimizer_exit_decision(report)
    print(
        "qwen optimizer exit decision: "
        f"code={decision.exit_code} reason={decision.reason} "
        f"stop_reason={decision.stop_reason} completed={decision.completed_count} failed={decision.failed_count} "
        f"classified_failures={decision.classified_failure_count} "
        f"unclassified_failures={decision.unclassified_failure_count} "
        f"fail_hard={str(decision.fail_hard_on_candidate_failures).lower()}",
        file=sys.stderr,
    )
    return decision.exit_code


def _optimizer_exit_code(report: QwenMultiObjectiveReport) -> int:
    return _optimizer_exit_decision(report).exit_code


def _optimizer_exit_decision(report: QwenMultiObjectiveReport) -> QwenOptimizerExitDecision:
    failed_count = int(getattr(report, "failed_count", 0))
    completed_count = int(getattr(report, "completed_count", 1 if failed_count == 0 else 0))
    stop_reason = str(getattr(report, "stop_reason", "trial_count_reached"))
    fail_hard = bool(getattr(report, "fail_hard_on_candidate_failures", False))
    failed_trials = tuple(
        trial for trial in getattr(report, "trials", ()) if str(getattr(trial, "state", "")).upper() == "FAIL"
    )
    classified_failures = tuple(trial for trial in failed_trials if _trial_failure_is_classified(trial))
    missing_failure_records = max(0, failed_count - len(failed_trials))
    unclassified_failure_count = len(failed_trials) - len(classified_failures) + missing_failure_records
    success_stop_reason = stop_reason in SUCCESSFUL_OPTIMIZER_STOP_REASONS

    exit_code = 0
    reason = "completed_without_candidate_failures"
    if completed_count <= 0:
        exit_code = 1
        reason = "no_completed_candidates"
    elif not success_stop_reason:
        exit_code = 1
        reason = "non_success_stop_reason"
    elif failed_count > 0 and fail_hard:
        exit_code = 1
        reason = "fail_hard_candidate_failures"
    elif unclassified_failure_count > 0:
        exit_code = 1
        reason = "unclassified_candidate_failures"
    elif not bool(_benchmark_equivalence_summary(report).get("equivalent", True)):
        exit_code = 1
        reason = "benchmark_equivalence_failed"
    elif failed_count > 0:
        reason = "completed_with_classified_candidate_failures"

    return QwenOptimizerExitDecision(
        exit_code=exit_code,
        reason=reason,
        stop_reason=stop_reason,
        success_stop_reason=success_stop_reason,
        completed_count=completed_count,
        failed_count=failed_count,
        classified_failure_count=len(classified_failures),
        unclassified_failure_count=unclassified_failure_count,
        fail_hard_on_candidate_failures=fail_hard,
    )


def _trial_failure_is_classified(trial: QwenMultiObjectiveTrialResult) -> bool:
    details = dict(trial.failure_details)
    if str(details.get("classification", "")).strip():
        return True
    failure_modes = tuple(getattr(trial, "failure_modes", ()) or ())
    if not failure_modes:
        return False
    classification, _category = _classify_trial_failure(str(failure_modes[0]), stage=str(details.get("stage", "unknown")))
    return bool(classification)


def _parse_csv_values(value: str, *, field_name: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(",") if item.strip())
    if not values:
        raise ValueError(f"{field_name} cannot be empty")
    return values


def _parse_optional_csv_values(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _parse_int_csv_values(value: str, *, field_name: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not values:
        raise ValueError(f"{field_name} cannot be empty")
    return values


def _parse_positive_int_tuple(value: str, *, field_name: str) -> tuple[int, ...]:
    values = _parse_int_csv_values(value, field_name=field_name)
    if any(item <= 0 for item in values):
        raise ValueError(f"{field_name} must contain positive integers")
    return values


def _parse_benchmark_gpu_devices(value: str) -> tuple[str, ...]:
    devices = _parse_optional_csv_values(value)
    _validate_benchmark_gpu_devices(devices)
    return devices


def _parse_baseline_gpu_devices(value: str) -> tuple[str, ...]:
    devices = _parse_optional_csv_values(value)
    _validate_benchmark_gpu_devices(devices)
    return devices


def _parse_search_gpu_devices(value: str) -> tuple[str, ...]:
    devices = _parse_optional_csv_values(value)
    _validate_benchmark_gpu_devices(devices)
    return devices


def _parse_kd_gpu_devices(value: str) -> tuple[str, ...]:
    devices = _parse_optional_csv_values(value)
    _validate_benchmark_gpu_devices(devices)
    return devices


def _parse_benchmark_isolation_mode(value: str) -> str:
    mode = str(value or BENCHMARK_ISOLATION_NONE).strip().lower().replace("-", "_")
    if mode not in BENCHMARK_ISOLATION_MODES:
        raise ValueError(f"benchmark_isolation_mode must be one of {', '.join(BENCHMARK_ISOLATION_MODES)}")
    return mode


def _config_with_normalized_benchmark_isolation_mode(config: QwenMultiObjectiveConfig) -> QwenMultiObjectiveConfig:
    mode = _parse_benchmark_isolation_mode(config.benchmark_isolation_mode)
    if mode == config.benchmark_isolation_mode:
        return config
    return replace(config, benchmark_isolation_mode=mode)


def _validate_benchmark_gpu_devices(devices: Sequence[str]) -> None:
    seen: set[str] = set()
    for device in devices:
        if not re.fullmatch(r"[A-Za-z0-9_.:-]+", device):
            raise ValueError(f"invalid benchmark GPU device identifier: {device!r}")
        if device in seen:
            raise ValueError(f"duplicate benchmark GPU device identifier: {device!r}")
        seen.add(device)


def _parse_optional_int_env(name: str, *, default: int | None = None) -> int | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _parse_optional_float_env(name: str, *, default: float | None = None) -> float | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return float(value)


def _parse_str_env(name: str, *, default: str) -> str:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value


def _parse_width_keep_ratios(value: str) -> tuple[float, ...]:
    ratios = tuple(float(item) for item in _parse_csv_values(value, field_name="width_keep_ratios"))
    if any(ratio <= 0.0 or ratio > 1.0 for ratio in ratios):
        raise ValueError("width_keep_ratios must be in (0.0, 1.0]")
    return ratios


def _parse_width_keep_ratios_by_target(value: str) -> dict[str, tuple[float, ...]]:
    if not value.strip():
        return {}
    parsed: dict[str, tuple[float, ...]] = {}
    for raw_entry in value.split(";"):
        entry = raw_entry.strip()
        if not entry:
            continue
        if "=" in entry:
            target, ratios = entry.split("=", 1)
        elif ":" in entry:
            target, ratios = entry.split(":", 1)
        else:
            raise ValueError("width_keep_ratios_by_target entries must use target=ratio[,ratio] syntax")
        target = target.strip()
        if not target:
            raise ValueError("width_keep_ratios_by_target target cannot be empty")
        parsed[target] = _parse_width_keep_ratios(ratios)
    return parsed


def _parse_width_group_caps_by_target(value: str) -> dict[str, int]:
    if not value.strip():
        return {}
    parsed: dict[str, int] = {}
    for raw_entry in value.split(";"):
        entry = raw_entry.strip()
        if not entry:
            continue
        if "=" in entry:
            target, raw_count = entry.split("=", 1)
        elif ":" in entry:
            target, raw_count = entry.split(":", 1)
        else:
            raise ValueError("width_group_max_groups_per_trial_by_target entries must use target=count syntax")
        target = target.strip()
        if not target:
            raise ValueError("width_group_max_groups_per_trial_by_target target cannot be empty")
        try:
            count = int(raw_count.strip())
        except ValueError as exc:
            raise ValueError("width_group_max_groups_per_trial_by_target counts must be integers") from exc
        if count < 0:
            raise ValueError("width_group_max_groups_per_trial_by_target counts cannot be negative")
        parsed[target] = count
    return parsed


def _parse_key_float_map(value: str, *, field_name: str) -> dict[str, float]:
    if not value.strip():
        return {}
    parsed: dict[str, float] = {}
    for raw_entry in re.split(r"[;,]", value):
        entry = raw_entry.strip()
        if not entry:
            continue
        if "=" in entry:
            key, raw_value = entry.split("=", 1)
        elif ":" in entry:
            key, raw_value = entry.split(":", 1)
        else:
            raise ValueError(f"{field_name} entries must use key=value syntax")
        key = key.strip()
        if not key:
            raise ValueError(f"{field_name} key cannot be empty")
        try:
            parsed[key] = float(raw_value.strip())
        except ValueError as exc:
            raise ValueError(f"{field_name} values must be numeric") from exc
    return parsed


def _parse_discovery_order(value: str | Sequence[str]) -> tuple[str, ...]:
    raw_values = value.split(",") if isinstance(value, str) else list(value)
    order: list[str] = []
    for raw_source in raw_values:
        source = str(raw_source).strip().lower()
        if not source:
            continue
        if source == "gpu":
            source = "cuda"
        if source not in DISCOVERY_SOURCES:
            raise ValueError(f"width_group_discovery_order entries must be one of {', '.join(DISCOVERY_SOURCES)}")
        if source not in order:
            order.append(source)
    if not order:
        raise ValueError("width_group_discovery_order cannot be empty")
    return tuple(order)


def _benchmark_report_failure_modes(benchmark_report: object) -> tuple[str, ...]:
    candidates = tuple(getattr(benchmark_report, "candidates", ()) or ())
    if not candidates:
        return ("benchmark_report_failed_without_candidate_results",)
    failure_modes = tuple(getattr(candidates[0], "failure_modes", ()) or ())
    return failure_modes or ("benchmark_report_failed_without_failure_modes",)


def _mlflow_param_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    try:
        return json.dumps(_json_safe_mlflow_param_value(value), sort_keys=True, separators=(",", ":"))
    except TypeError:
        return str(value)


def _json_safe_mlflow_param_value(value: object) -> object:
    if is_dataclass(value):
        return _json_safe_mlflow_param_value({field.name: getattr(value, field.name) for field in fields(value)})
    if isinstance(value, Mapping):
        return {str(key): _json_safe_mlflow_param_value(item) for key, item in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_json_safe_mlflow_param_value(item) for item in value]
    if isinstance(value, set):
        return [_json_safe_mlflow_param_value(item) for item in sorted(value, key=str)]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _mlflow_params_without_immutable_conflicts(
    mlflow: object,
    mlflow_run_id: str | None,
    params: Mapping[str, object],
) -> dict[str, str]:
    normalized = {key: _mlflow_param_value(value) for key, value in params.items()}
    if not mlflow_run_id or not hasattr(mlflow, "get_run"):
        return normalized
    try:
        existing_run = mlflow.get_run(mlflow_run_id)
        existing_params = dict(getattr(getattr(existing_run, "data", None), "params", {}) or {})
    except Exception:
        return normalized
    return {
        key: value
        for key, value in normalized.items()
        if key not in existing_params or str(existing_params[key]) == value
    }


def _log_trial_to_mlflow(
    config: QwenMultiObjectiveConfig,
    candidate_id: str,
    params: Mapping[str, object],
    metrics: Mapping[str, float],
    artifact_uri: str | None,
    failure_modes: Sequence[str],
    *,
    mlflow_run_id: str | None = None,
    artifact_paths: Sequence[Path] = (),
    architecture: Mapping[str, object] | None = None,
    trial_number: int | None = None,
    benchmark_gpu_device: str | None = None,
    failure_details: Mapping[str, object] | None = None,
    kd_loss_curve: Sequence[float] = (),
    trial_state: str | None = None,
) -> str | None:
    if not config.mlflow_tracking_uri:
        return None
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install tracking optional dependencies to log Qwen multi-objective trials") from exc
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    job_name = config.job_name or config.run_id
    benchmark_isolation_mode = _parse_benchmark_isolation_mode(config.benchmark_isolation_mode)
    architecture_hash = str((architecture or {}).get("hash", ""))
    architecture_hash_suffix = str((architecture or {}).get("hash_suffix", ""))
    architecture_descriptor = dict((architecture or {}).get("descriptor", {}))
    with mlflow.start_run(run_id=mlflow_run_id, run_name=candidate_id) as run:
        params_to_log = _mlflow_params_without_immutable_conflicts(
            mlflow,
            mlflow_run_id,
            {
                "schema.version": "qwen-multi-objective-v1",
                "optimizer.run_id": config.run_id,
                "optimizer.job_name": job_name,
                "candidate_id": candidate_id,
                "architecture_hash": architecture_hash,
                "architecture_hash_suffix": architecture_hash_suffix,
                "architecture.descriptor_schema_version": architecture_descriptor.get("schema_version", ""),
                "architecture.trial_number": "" if trial_number is None else str(trial_number),
                "base_model_id": config.model_id,
                "heldout_prompt_count": str(_multi_objective_heldout_prompt_metadata(config).get("heldout_prompt_count", "")),
                "heldout_prompt_hash": str(_multi_objective_heldout_prompt_metadata(config).get("heldout_prompt_hash", "")),
                "heldout_prompt_file": str(_multi_objective_heldout_prompt_metadata(config).get("heldout_prompt_file", "")),
                "tinybenchmarks.tasks": ",".join(config.tinybenchmarks_tasks),
                "materialization_policy": config.materialization_policy,
                "benchmark.isolation_mode": benchmark_isolation_mode,
                "benchmark.isolation_interval_trials": str(config.benchmark_isolation_interval_trials),
                "benchmark.isolation_sample_rate": str(config.benchmark_isolation_sample_rate),
                "kd.mode": config.kd_mode,
                "kd.epochs": str(config.kd_epochs),
                "kd.device_strategy": config.kd_device_strategy,
                "kd.teacher_device": config.kd_teacher_device or "",
                "kd.student_device": config.kd_student_device or "",
                "kd.optimizer": config.kd_optimizer,
                "kd.torch_dtype": config.kd_torch_dtype,
                "kd.allow_high_memory": str(config.kd_allow_high_memory).lower(),
                "kd.mlflow_log_interval": str(config.kd_mlflow_log_interval),
                "benchmark.torch_dtype": config.benchmark_torch_dtype,
                "finalist_top_k": str(config.finalist_top_k),
                "finalist_selection_mode": config.finalist_selection_mode,
                "checkpoint_materialization_enabled": str(config.checkpoint_materialization_enabled).lower(),
                "checkpoint.selection_mode": config.checkpoint_selection_mode,
                "checkpoint_tinybenchmarks_enabled": str(config.checkpoint_tinybenchmarks_enabled).lower(),
                **{f"trial.{key}": _mlflow_param_value(value) for key, value in params.items()},
            },
        )
        if params_to_log:
            mlflow.log_params(params_to_log)
        mlflow.log_metrics(dict(metrics))
        kd_loss_curve_tracking: Mapping[str, object] = {}
        if kd_loss_curve:
            kd_loss_curve_tracking = log_kd_loss_curve_to_mlflow(
                mlflow=mlflow,
                run_id=run.info.run_id,
                mode=config.kd_mode,
                loss_curve=kd_loss_curve,
                log_interval=config.kd_mlflow_log_interval,
            )
            try:
                mlflow.log_metrics(
                    {
                        "kd.loss_curve.metric_history_logged": 1.0
                        if kd_loss_curve_tracking.get("metric_history_logged")
                        else 0.0,
                        "kd.loss_curve.artifact_logged": 1.0
                        if kd_loss_curve_tracking.get("artifact_logged")
                        else 0.0,
                    }
                )
            except Exception:
                pass
        trial_state = trial_state or ("FAIL" if failure_modes or failure_details else "COMPLETE")
        normalized_failure_details = dict(failure_details or {})
        if failure_modes and not normalized_failure_details:
            classification, category = _classify_trial_failure(failure_modes[0], stage="unknown")
            normalized_failure_details = {"classification": classification, "category": category, "stage": "unknown"}
        tags = {
            "slm.schema.version": "qwen-multi-objective-v1",
            "slm.run_id": config.run_id,
            "slm.job_name": job_name,
            "slm.base_model": config.model_id,
            "slm.candidate_id": candidate_id,
            "slm.architecture_hash": architecture_hash,
            "slm.architecture_hash_suffix": architecture_hash_suffix,
            "slm.run_type": "candidate",
            "slm.stage": "qwen_multi_objective",
            "slm.materialization_policy": config.materialization_policy,
            "slm.benchmark.gpu_device": benchmark_gpu_device or "",
            "slm.benchmark.isolation_mode": benchmark_isolation_mode,
            "slm.benchmark.isolation_applied": str(metrics.get("benchmark.isolation.applied", 0.0) == 1.0).lower(),
            "slm.artifact.candidate": artifact_uri or "",
            "slm.failure_modes": "|".join(failure_modes),
            **_trial_status_tags(state=trial_state, failure_details=normalized_failure_details),
        }
        if kd_loss_curve_tracking:
            tags["slm.kd.loss_curve.metric_history_logged"] = str(
                kd_loss_curve_tracking.get("metric_history_logged", "")
            ).lower()
            tags["slm.kd.loss_curve.artifact_logged"] = str(kd_loss_curve_tracking.get("artifact_logged", "")).lower()
        if failure_details:
            tags["slm.failure.classification"] = str(failure_details.get("classification", ""))
            tags["slm.failure.category"] = str(failure_details.get("category", ""))
            tags["slm.failure.stage"] = str(failure_details.get("stage", ""))
        mlflow.set_tags(tags)
        if architecture_descriptor and hasattr(mlflow, "log_dict"):
            mlflow.log_dict(architecture_descriptor, "architecture-descriptor.json")
        if failure_details and hasattr(mlflow, "log_dict"):
            mlflow.log_dict(dict(failure_details), "failure-details.json")
        for artifact_path in artifact_paths:
            if artifact_path.exists():
                mlflow.log_artifacts(str(artifact_path), artifact_path=f"qwen-candidates/{candidate_id}")
        return run.info.run_id


def _log_objective_scores_to_mlflow(config: QwenMultiObjectiveConfig, result: QwenMultiObjectiveTrialResult) -> None:
    if not config.mlflow_tracking_uri or not result.mlflow_run_id:
        return
    objective_metrics = {
        str(key): float(value)
        for key, value in dict(result.metrics).items()
        if str(key).startswith("objective.") and _optional_float(value) is not None
    }
    if not objective_metrics:
        return
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install tracking optional dependencies to log Qwen objective scores") from exc
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    with mlflow.start_run(run_id=result.mlflow_run_id, run_name=result.candidate_id):
        params_to_log = _mlflow_params_without_immutable_conflicts(
            mlflow,
            result.mlflow_run_id,
            {"objective_priority_mode": result.objective_priority_mode},
        )
        if params_to_log:
            mlflow.log_params(params_to_log)
        mlflow.log_metrics(objective_metrics)
        mlflow.set_tags(
            {
                "slm.objective.priority_mode": result.objective_priority_mode,
                "slm.objective.quality_saturated": str(result.objective_quality_saturated).lower(),
            }
        )


def _log_per_trial_retention_to_mlflow(config: QwenMultiObjectiveConfig, result: QwenMultiObjectiveTrialResult) -> None:
    if (
        config.materialization_policy != MATERIALIZATION_POLICY_PER_TRIAL
        or not config.mlflow_tracking_uri
        or not result.mlflow_run_id
    ):
        return
    metrics = {
        str(key): float(value)
        for key, value in dict(result.metrics).items()
        if (
            str(key) == "materialization.retained_artifact"
            or str(key).startswith("materialization.retention.")
        )
        and _optional_float(value) is not None
    }
    if not metrics:
        return
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install tracking optional dependencies to log Qwen retention state") from exc
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    retained = float(metrics.get("materialization.retained_artifact", 0.0) or 0.0) == 1.0
    deleted = float(metrics.get("materialization.retention.deleted", 0.0) or 0.0) == 1.0
    with mlflow.start_run(run_id=result.mlflow_run_id, run_name=result.candidate_id):
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "slm.materialization.retained_artifact": str(retained).lower(),
                "slm.materialization.retention.deleted": str(deleted).lower(),
                "slm.materialization.retention.finalist": str(
                    float(metrics.get("materialization.retention.finalist", 0.0) or 0.0) == 1.0
                ).lower(),
                "slm.materialization.retention.pareto": str(
                    float(metrics.get("materialization.retention.pareto", 0.0) or 0.0) == 1.0
                ).lower(),
                "slm.materialization.retention.non_retained": str(
                    float(metrics.get("materialization.retention.non_retained", 0.0) or 0.0) == 1.0
                ).lower(),
                "slm.materialization.retention.non_complete": str(
                    float(metrics.get("materialization.retention.non_complete", 0.0) or 0.0) == 1.0
                ).lower(),
            }
        )


def _log_baseline_to_mlflow(config: QwenMultiObjectiveConfig, metrics: Mapping[str, float]) -> None:
    if not config.mlflow_tracking_uri:
        return
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install tracking optional dependencies to log Qwen baseline metrics") from exc
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    job_name = config.job_name or config.run_id
    prompt_metadata = _multi_objective_heldout_prompt_metadata(config)
    with mlflow.start_run(run_name="baseline-original"):
        mlflow.log_params(
            {
                "schema.version": "qwen-baseline-original-v1",
                "optimizer.run_id": config.run_id,
                "optimizer.job_name": job_name,
                "candidate_id": "baseline-original",
                "base_model_id": config.model_id,
                "heldout_prompt_count": str(prompt_metadata.get("heldout_prompt_count", "")),
                "heldout_prompt_hash": str(prompt_metadata.get("heldout_prompt_hash", "")),
                "heldout_prompt_file": str(prompt_metadata.get("heldout_prompt_file", "")),
                "tinybenchmarks.tasks": ",".join(config.tinybenchmarks_tasks),
                "benchmark_iterations": str(config.benchmark_iterations),
                "benchmark_max_new_tokens": str(config.benchmark_max_new_tokens),
                "benchmark_torch_dtype": config.benchmark_torch_dtype,
                "benchmark_data_sharding_mode": config.benchmark_data_sharding_mode,
                "save_baseline_artifact": str(config.save_baseline_artifact).lower(),
                "skip_baseline_benchmark": str(config.skip_baseline_benchmark).lower(),
                "baseline_reuse_source_job": config.baseline_reuse_source_job or "",
                "baseline_reuse_source_dir": str(config.baseline_reuse_source_dir or ""),
                "baseline_reuse_mismatch_policy": config.baseline_reuse_mismatch_policy,
            }
        )
        mlflow.log_metrics(dict(metrics))
        mlflow.set_tags(
            {
                "slm.schema.version": "qwen-baseline-original-v1",
                "slm.run_id": config.run_id,
                "slm.job_name": job_name,
                "slm.base_model": config.model_id,
                "slm.candidate_id": "baseline-original",
                "slm.run_type": "baseline",
                "slm.stage": "qwen_baseline",
                "slm.baseline.reuse.enabled": str(config.skip_baseline_benchmark).lower(),
                "slm.baseline.reuse.source_job": config.baseline_reuse_source_job or "",
            }
        )


def _log_report_summary_to_mlflow(config: QwenMultiObjectiveConfig, report: QwenMultiObjectiveReport) -> None:
    if not config.mlflow_tracking_uri:
        return
    if not report.exit_decision:
        report = replace(report, exit_decision=_optimizer_exit_decision(report).to_dict())
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install tracking optional dependencies to log Qwen multi-objective summaries") from exc
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    job_name = config.job_name or config.run_id
    run_type = str(report.replay_metadata.get("run_type", "summary") or "summary")
    with mlflow.start_run(run_name="lean-summary"):
        mlflow.log_params(_mlflow_summary_params(report))
        mlflow.log_metrics(_mlflow_summary_metrics(config.output_dir, report))
        mlflow.set_tags(
            {
                "slm.schema.version": "qwen-multi-objective-summary-v1",
                "slm.run_id": config.run_id,
                "slm.job_name": job_name,
                "slm.run_type": run_type,
                "slm.stage": "qwen_multi_objective_summary",
                "slm.replay.source_job": str(report.replay_metadata.get("source_job_name", "")),
                "slm.replay.source_run_id": str(report.replay_metadata.get("source_run_id", "")),
                "slm.replay.selection_mode": str(report.replay_metadata.get("selection_mode", "")),
                "slm.materialization_policy": report.materialization_policy,
                "slm.run_status": _summary_run_status(report),
                "slm.failed_count": str(report.failed_count),
                "slm.pruned_count": str(report.pruned_count),
                "slm.completed_count": str(report.completed_count),
                "slm.exit.code": str(dict(report.exit_decision).get("exit_code", _optimizer_exit_code(report))),
                "slm.exit.reason": str(dict(report.exit_decision).get("reason", "")),
            }
        )
        report_path = config.output_dir / REPLAY_REPORT_ARTIFACT_NAME
        if report_path.exists():
            if hasattr(mlflow, "log_artifact"):
                mlflow.log_artifact(str(report_path))
            elif hasattr(mlflow, "log_artifacts"):
                mlflow.log_artifacts(str(report_path.parent))
        for artifact_path in _convergence_artifact_paths(config.output_dir):
            if artifact_path.exists():
                if hasattr(mlflow, "log_artifact"):
                    mlflow.log_artifact(str(artifact_path), artifact_path="qwen-convergence")
                elif hasattr(mlflow, "log_artifacts"):
                    mlflow.log_artifacts(str(artifact_path.parent), artifact_path="qwen-convergence")
                    break
        for artifact_path in _latency_calibration_artifact_paths(config.output_dir):
            if artifact_path.exists():
                if hasattr(mlflow, "log_artifact"):
                    mlflow.log_artifact(str(artifact_path), artifact_path="qwen-calibration")
                elif hasattr(mlflow, "log_artifacts"):
                    mlflow.log_artifacts(str(artifact_path.parent), artifact_path="qwen-calibration")
                    break
        for artifact_path in _quality_calibration_artifact_paths(config.output_dir):
            if artifact_path.exists():
                if hasattr(mlflow, "log_artifact"):
                    mlflow.log_artifact(str(artifact_path), artifact_path="qwen-calibration")
                elif hasattr(mlflow, "log_artifacts"):
                    mlflow.log_artifacts(str(artifact_path.parent), artifact_path="qwen-calibration")
                    break
        for artifact_path in _adaptive_reject_artifact_paths(config.output_dir):
            if artifact_path.exists():
                if hasattr(mlflow, "log_artifact"):
                    mlflow.log_artifact(str(artifact_path), artifact_path="qwen-adaptive-reject-learning")
                elif hasattr(mlflow, "log_artifacts"):
                    mlflow.log_artifacts(str(artifact_path.parent), artifact_path="qwen-adaptive-reject-learning")
                    break
        for artifact_path in _adaptive_search_weight_artifact_paths(config.output_dir):
            if artifact_path.exists():
                if hasattr(mlflow, "log_artifact"):
                    mlflow.log_artifact(str(artifact_path), artifact_path="qwen-adaptive-search-weights")
                elif hasattr(mlflow, "log_artifacts"):
                    mlflow.log_artifacts(str(artifact_path.parent), artifact_path="qwen-adaptive-search-weights")
                    break


def _mlflow_summary_params(report: QwenMultiObjectiveReport) -> dict[str, str]:
    benchmark_isolation_mode = _parse_benchmark_isolation_mode(report.benchmark_isolation_mode)
    width_filter_summary = dict(report.width_search_parameters.get("width_materialization_filter_summary", {}) or {})
    uniform_summary = dict(width_filter_summary.get("uniform_attention_summary", {}) or {})
    global_mlp_summary = dict(width_filter_summary.get("global_mlp_summary", {}) or {})
    layer_local_summary = dict(width_filter_summary.get("layer_local_attention_summary", {}) or {})
    attention_viability = _attention_width_viability_summary(report)
    uniform_viability = dict(attention_viability.get("uniform_attention", {}) or {})
    layer_local_viability = dict(attention_viability.get("layer_local_attention", {}) or {})
    bundle_summary = dict(report.width_search_parameters.get("width_recipe_bundle_catalog_summary", {}) or {})
    calibration_summary = dict(_latency_calibration_analysis(report)["summary"])
    quality_calibration_summary = dict(_quality_calibration_analysis(report)["summary"])
    efficiency = _search_space_efficiency_summary(report)
    discovery_metadata = dict(report.width_search_parameters.get("width_group_discovery_metadata", {}) or {})
    search_assignments = _search_worker_gpu_assignments(
        QwenMultiObjectiveConfig(
            search_gpu_devices=report.search_gpu_devices,
            search_parallelism=report.search_parallelism,
            search_workers_per_gpu=report.search_workers_per_gpu,
        ),
        report.trial_count,
    )
    search_density = _search_worker_gpu_density(search_assignments)
    estimated_search_space_size = efficiency.get("estimated_search_space_size")
    params = {
        "schema.version": "qwen-multi-objective-summary-v1",
        "optimizer.run_id": report.run_id,
        "materialization_policy": report.materialization_policy,
        "objective_priority_mode": report.objective_priority_mode,
        "objective_quality_target_retention": (
            "" if report.objective_quality_target_retention is None else str(report.objective_quality_target_retention)
        ),
        "objective_quality_weight": str(report.objective_quality_weight),
        "objective_latency_weight": str(report.objective_latency_weight),
        "replay.run_type": str(report.replay_metadata.get("run_type", "")),
        "replay.source_priority": str(report.replay_metadata.get("source_priority", "")),
        "replay.source_report_path": str(report.replay_metadata.get("source_report_path", "")),
        "replay.source_run_id": str(report.replay_metadata.get("source_run_id", "")),
        "replay.source_mlflow_run_id": str(report.replay_metadata.get("source_mlflow_run_id", "")),
        "replay.selection_mode": str(report.replay_metadata.get("selection_mode", "")),
        "replay.trial_numbers": _mlflow_param_value(report.replay_metadata.get("selected_trial_numbers", ())),
        "replay.strict_source_config": str(report.replay_metadata.get("strict_source_config", "")).lower(),
        "replay.source_config_warnings": _mlflow_param_value(
            report.replay_metadata.get("source_config_warnings", ())
        ),
        "latency_calibration_enabled": str(report.latency_calibration_enabled).lower(),
        "latency_calibration_count": str(report.latency_calibration_count),
        "latency_calibration_pct_gap_threshold": str(report.latency_calibration_pct_gap_threshold),
        "latency_calibration_health_status": str(calibration_summary.get("calibration_health_status", "")),
        "latency_calibration_health_reasons": _mlflow_param_value(
            calibration_summary.get("calibration_health_reasons", ())
        ),
        "quality_calibration_health_status": str(
            quality_calibration_summary.get("calibration_health_status", "")
        ),
        "quality_calibration_health_reasons": _mlflow_param_value(
            quality_calibration_summary.get("calibration_health_reasons", ())
        ),
        "quality_calibration_metric_policy": str(quality_calibration_summary.get("metric_policy", "")),
        "deployment_confirmed_finalist_ranking_enabled": str(
            calibration_summary.get("deployment_confirmed_finalist_ranking_enabled", False)
        ).lower(),
        "per_trial_kd_enabled": str(report.per_trial_kd_enabled).lower(),
        "per_trial_tinybenchmarks_enabled": str(report.per_trial_tinybenchmarks_enabled).lower(),
        "per_trial_deployment_benchmark_mode": report.per_trial_deployment_benchmark_mode,
        "per_trial_quality_gate_stage": report.per_trial_quality_gate_stage,
        "deferred_benchmark_objective_latency_source": report.deferred_benchmark_objective_latency_source,
        "per_trial_optimizer_latency_source": report.per_trial_optimizer_latency_source,
        "materialized_probe_benchmark_iterations": str(
            report.run_parameters.get("materialized_probe_benchmark_iterations", "")
        ),
        "materialized_probe_benchmark_warmup_iterations": str(
            report.run_parameters.get("materialized_probe_benchmark_warmup_iterations", "")
        ),
        "materialized_probe_max_new_tokens": str(report.run_parameters.get("materialized_probe_max_new_tokens", "")),
        "max_loss_regression": str(report.run_parameters.get("max_loss_regression", "")),
        "heldout_prompt_count": str(report.run_parameters.get("heldout_prompt_count", "")),
        "heldout_prompt_hash": str(report.run_parameters.get("heldout_prompt_hash", "")),
        "heldout_prompt_file": str(report.run_parameters.get("heldout_prompt_file", "")),
        "prompt_source": str(report.run_parameters.get("prompt_source", "")),
        "kd_prompt_file": str(report.run_parameters.get("kd_prompt_file", "")),
        "kd_prompt_count": str(report.run_parameters.get("kd_prompt_count", "")),
        "kd_prompt_hash": str(report.run_parameters.get("kd_prompt_hash", "")),
        "benchmark_prompt_file": str(report.run_parameters.get("benchmark_prompt_file", "")),
        "benchmark_prompt_count": str(report.run_parameters.get("benchmark_prompt_count", "")),
        "benchmark_prompt_hash": str(report.run_parameters.get("benchmark_prompt_hash", "")),
        "benchmark_prompt_batch_size": str(report.run_parameters.get("benchmark_prompt_batch_size", "")),
        "quality_proxy_batch_size": str(report.run_parameters.get("quality_proxy_batch_size", "")),
        "tinybenchmarks_split_datasets": _mlflow_param_value(
            report.run_parameters.get("tinybenchmarks_split_datasets", ())
        ),
        "tinybenchmarks_split_dataset_weights": _mlflow_param_value(
            report.run_parameters.get("tinybenchmarks_split_dataset_weights", {})
        ),
        "tinybenchmarks_split_ratios": _mlflow_param_value(
            report.run_parameters.get("tinybenchmarks_split_ratios", {})
        ),
        "tinybenchmarks_split_seed": str(report.run_parameters.get("tinybenchmarks_split_seed", "")),
        "tinybenchmarks_split_version": str(report.run_parameters.get("tinybenchmarks_split_version", "")),
        "tinybenchmarks_split_source_file": str(report.run_parameters.get("tinybenchmarks_split_source_file", "")),
        "tinybenchmarks_split_counts": _mlflow_param_value(
            report.run_parameters.get("tinybenchmarks_split_counts", {})
        ),
        "tinybenchmarks_split_counts_by_dataset": _mlflow_param_value(
            report.run_parameters.get("tinybenchmarks_split_counts_by_dataset", {})
        ),
        "tinybenchmarks_eligible_counts_by_dataset": _mlflow_param_value(
            report.run_parameters.get("tinybenchmarks_eligible_counts_by_dataset", {})
        ),
        "finalist_top_k": str(report.finalist_top_k),
        "finalist_selection_mode": report.finalist_selection_mode,
        "search_gpu_devices": ",".join(report.search_gpu_devices),
        "search_parallelism": str(report.search_parallelism),
        "search_workers_per_gpu": str(report.search_workers_per_gpu),
        "search_worker_gpu_assignments": _mlflow_param_value(search_assignments),
        "search_worker_gpu_density": _mlflow_param_value(search_density),
        "baseline_gpu_devices": ",".join(report.baseline_gpu_devices),
        "baseline_max_parallelism": str(report.baseline_max_parallelism),
        "baseline_enabled": str(report.baseline_enabled).lower(),
        "skip_baseline_benchmark": str(report.run_parameters.get("skip_baseline_benchmark", False)).lower(),
        "baseline_reuse_source_job": str(report.baseline_reuse.get("source_job", "")),
        "baseline_reuse_source_dir": str(report.baseline_reuse.get("source_dir", "")),
        "baseline_reuse_mismatch_policy": str(report.baseline_reuse.get("mismatch_policy", "")),
        "baseline_reuse_verification_result": str(report.baseline_reuse.get("verification_result", "")),
        "baseline_reuse_reason_codes": _mlflow_param_value(
            [str(reason.get("code", "")) for reason in list(report.baseline_reuse.get("reasons", ()) or [])]
        ),
        "benchmark_gpu_devices": ",".join(report.benchmark_gpu_devices),
        "benchmark_max_parallelism": str(report.benchmark_max_parallelism),
        "benchmark_data_sharding_mode": str(report.run_parameters.get("benchmark_data_sharding_mode", "")),
        "benchmark_isolation_mode": benchmark_isolation_mode,
        "benchmark_isolation_interval_trials": str(report.benchmark_isolation_interval_trials),
        "benchmark_isolation_sample_rate": str(report.benchmark_isolation_sample_rate),
        "finalist_materialization_parallelism": str(report.finalist_materialization_parallelism),
        "kd_gpu_devices": ",".join(report.kd_gpu_devices),
        "benchmark_torch_dtype": str(report.run_parameters.get("benchmark_torch_dtype", "")),
        "save_baseline_artifact": str(report.run_parameters.get("save_baseline_artifact", "")).lower(),
        "baseline_benchmark_contract_prompt_hash": str(report.baseline_benchmark_contract.get("prompt_hash", "")),
        "baseline_benchmark_contract_resolved_torch_dtype": str(
            report.baseline_benchmark_contract.get("resolved_torch_dtype", "")
        ),
        "pareto_finalist_top_k": "" if report.pareto_finalist_top_k is None else str(report.pareto_finalist_top_k),
        "kd_mode": report.kd_mode,
        "kd_epochs": str(report.kd_epochs),
        "checkpoint_materialization_enabled": str(report.checkpoint_materialization_enabled).lower(),
        "checkpoint_interval_trials": str(report.checkpoint_interval_trials),
        "checkpoint_interval_seconds": str(report.checkpoint_interval_seconds),
        "checkpoint_top_k": str(report.checkpoint_top_k),
        "checkpoint_retention_limit": str(report.checkpoint_retention_limit),
        "checkpoint_selection_mode": report.checkpoint_selection_mode,
        "checkpoint_tinybenchmarks_enabled": str(report.checkpoint_tinybenchmarks_enabled).lower(),
        "fail_hard_on_candidate_failures": str(report.fail_hard_on_candidate_failures).lower(),
        "adaptive_reject_learning_enabled": str(report.adaptive_reject_learning_enabled).lower(),
        "adaptive_reject_pruning_enabled": str(report.adaptive_reject_pruning_enabled).lower(),
        "adaptive_reject_min_samples": str(report.adaptive_reject_min_samples),
        "adaptive_reject_confidence_threshold": str(report.adaptive_reject_confidence_threshold),
        "adaptive_reject_max_bias_multiplier": str(report.adaptive_reject_max_bias_multiplier),
        "adaptive_search_weights_enabled": str(report.adaptive_search_weights_enabled).lower(),
        "adaptive_search_weight_min_samples": str(report.adaptive_search_weight_min_samples),
        "adaptive_search_weight_reward_weight": str(report.adaptive_search_weight_reward_weight),
        "adaptive_search_weight_reject_weight": str(report.adaptive_search_weight_reject_weight),
        "adaptive_search_weight_exploration_weight": str(report.adaptive_search_weight_exploration_weight),
        "adaptive_search_weight_coverage_weight": str(report.adaptive_search_weight_coverage_weight),
        "adaptive_search_weight_min_weight": str(report.adaptive_search_weight_min_weight),
        "adaptive_search_weight_max_weight": str(report.adaptive_search_weight_max_weight),
        "adaptive_search_weight_hard_pruning_enabled": str(report.adaptive_search_weight_hard_pruning_enabled).lower(),
        "adaptive_search_weight_hard_prune_min_samples": str(report.adaptive_search_weight_hard_prune_min_samples),
        "adaptive_search_weight_hard_prune_reject_rate": str(report.adaptive_search_weight_hard_prune_reject_rate),
        "adaptive_search_weight_dimensions": ",".join(report.adaptive_search_weight_dimensions),
        "adaptive_search_scope_model_id": str(report.adaptive_search_scope_identity.get("model_id", report.model_id)),
        "adaptive_search_scope_search_space_hash": str(
            report.adaptive_search_scope_identity.get("search_space_hash", "")
        ),
        "width_pruning_group_map_path": report.width_pruning_group_map_path or "",
        "width_pruning_group_map_hash": report.width_pruning_group_map_hash or "",
        "width_materialization_policy": str(report.width_search_parameters.get("width_materialization_policy", "")),
        "width_group_search_mode": str(report.width_search_parameters.get("width_group_search_mode", "")),
        "width_group_discovery_cache_mode": str(
            report.width_search_parameters.get("width_group_discovery_cache_mode", "")
        ),
        "width_group_discovery_order": _mlflow_param_value(
            report.width_search_parameters.get("width_group_discovery_order", ())
        ),
        "width_group_discovery_cache_dir": str(
            report.width_search_parameters.get("width_group_discovery_cache_dir", "")
        ),
        "width_group_discovery_source": str(discovery_metadata.get("source", "")),
        "width_group_discovery_cache_status": str(discovery_metadata.get("cache_status", "")),
        "width_group_discovery_cache_path": str(discovery_metadata.get("cache_path", "")),
        "width_group_discovery_scoring_device": str(discovery_metadata.get("scoring_device", "")),
        "width_group_discovery_metadata": _mlflow_param_value(discovery_metadata),
        "width_recipe_bundle_catalog_seed": str(bundle_summary.get("seed", "")),
        "width_recipe_bundle_catalog_target": str(bundle_summary.get("target", "")),
        "width_recipe_bundle_catalog_hard_cap": str(bundle_summary.get("hard_cap", "")),
        "width_recipe_bundle_per_stratum_limit": str(bundle_summary.get("per_stratum_limit", "")),
        "width_recipe_bundle_ranked_selection_enabled": str(
            bundle_summary.get("ranked_selection_enabled", "")
        ).lower(),
        "width_recipe_bundle_catalog_summary": _mlflow_param_value(bundle_summary),
        "estimated_search_space_size": "" if estimated_search_space_size is None else str(estimated_search_space_size),
        "search_space_efficiency_warning": str(efficiency.get("warning", False)).lower(),
        "search_space_efficiency_warning_reasons": _mlflow_param_value(efficiency.get("warning_reasons", ())),
        "search_space_efficiency_strict": str(efficiency.get("strict", False)).lower(),
        "allow_width_dense_fallback": str(report.run_parameters.get("allow_width_dense_fallback", "")).lower(),
        "width_group_max_groups_per_trial_by_target": _mlflow_param_value(
            report.width_search_parameters.get("width_group_max_groups_per_trial_by_target", {})
        ),
        "width_materialization_filter_summary": _mlflow_param_value(
            width_filter_summary
        ),
        "uniform_attention_width_pruning_enabled": str(
            report.width_search_parameters.get("uniform_attention_width_pruning_enabled", "")
        ).lower(),
        "uniform_attention_heads_removed_per_layer": _mlflow_param_value(
            report.width_search_parameters.get("uniform_attention_heads_removed_per_layer", ())
        ),
        "uniform_attention_width_mode": str(uniform_summary.get("attention_width_mode", "")),
        "uniform_attention_availability_status": str(uniform_viability.get("availability_status", "")),
        "uniform_attention_materialization_safe": str(uniform_viability.get("materialization_safe", False)).lower(),
        "uniform_attention_query_heads_per_kv": str(uniform_summary.get("attention_query_heads_per_kv", "")),
        "uniform_attention_materializable_unit_count": str(
            uniform_summary.get("attention_materializable_unit_count", "")
        ),
        "global_mlp_generated_choice_count": str(width_filter_summary.get("global_mlp_generated_choice_count", "")),
        "global_mlp_layer_count": str(global_mlp_summary.get("layer_count", "")),
        "global_mlp_rank_count": str(global_mlp_summary.get("rank_count", "")),
        "layer_local_attention_width_pruning_enabled": str(
            report.width_search_parameters.get("layer_local_attention_width_pruning_enabled", "")
        ).lower(),
        "layer_local_attention_width_mode": str(layer_local_summary.get("attention_width_mode", "")),
        "layer_local_attention_availability_status": str(layer_local_viability.get("availability_status", "")),
        "layer_local_attention_materialization_safe": str(
            layer_local_viability.get("materialization_safe", False)
        ).lower(),
        "layer_local_attention_query_heads_per_kv": str(layer_local_summary.get("attention_query_heads_per_kv", "")),
        "layer_local_attention_materializable_unit_count": str(
            layer_local_summary.get("attention_materializable_unit_count", "")
        ),
        "exhausted_search_space": str(report.exhausted_search_space).lower(),
        "stop_reason": report.stop_reason,
    }
    exit_decision = dict(report.exit_decision) or _optimizer_exit_decision(report).to_dict()
    params["exit.reason"] = str(exit_decision.get("reason", ""))
    params["exit.stop_reason"] = str(exit_decision.get("stop_reason", ""))
    params["exit.success_stop_reason"] = str(exit_decision.get("success_stop_reason", "")).lower()
    if report.effective_duration_gate is not None:
        params["effective_duration_gate"] = report.effective_duration_gate
    if report.requested_duration_seconds is not None:
        params["requested_duration_seconds"] = str(report.requested_duration_seconds)
    benchmark_equivalence = _benchmark_equivalence_summary(report)
    params["benchmark_equivalence.equivalent"] = str(benchmark_equivalence.get("equivalent", True)).lower()
    params["benchmark_equivalence.compared_fields"] = _mlflow_param_value(
        benchmark_equivalence.get("compared_fields", ())
    )
    for trial in report.trials:
        prefix = f"trial.{trial.trial_number}"
        trial_benchmark_isolation_mode = _parse_benchmark_isolation_mode(trial.benchmark_isolation_mode)
        params[f"{prefix}.candidate_id"] = trial.candidate_id
        params[f"{prefix}.pareto_candidate"] = str(trial.pareto_candidate).lower()
        params[f"{prefix}.finalist_candidate"] = str(trial.finalist_candidate).lower()
        params[f"{prefix}.search_gpu_device"] = trial.search_gpu_device or ""
        params[f"{prefix}.search_worker_index"] = "" if trial.search_worker_index is None else str(trial.search_worker_index)
        params[f"{prefix}.benchmark_gpu_device"] = trial.benchmark_gpu_device or ""
        params[f"{prefix}.benchmark_isolation_mode"] = trial_benchmark_isolation_mode
        params[f"{prefix}.benchmark_isolation_applied"] = str(trial.benchmark_isolation_applied).lower()
        params[f"{prefix}.pareto_finalist_retained"] = str(trial.pareto_finalist_retained).lower()
        params[f"{prefix}.pareto_finalist_skipped"] = str(trial.pareto_finalist_skipped).lower()
        params[f"{prefix}.extra_quality_finalist"] = str(trial.extra_quality_finalist).lower()
        params[f"{prefix}.finalist_selection_mode"] = trial.finalist_selection_mode
        params[f"{prefix}.finalist_selection_reason"] = trial.finalist_selection_reason
        params[f"{prefix}.materialized"] = str(trial.materialized).lower()
        params[f"{prefix}.recipe_only"] = str(not trial.materialized).lower()
        params[f"{prefix}.artifact_uri"] = trial.artifact_uri or ""
        contract = dict(trial.benchmark_contract)
        params[f"{prefix}.benchmark_contract_prompt_hash"] = str(contract.get("prompt_hash", ""))
        params[f"{prefix}.benchmark_contract_resolved_torch_dtype"] = str(contract.get("resolved_torch_dtype", ""))
        failure_details = dict(trial.failure_details)
        params[f"{prefix}.failure_classification"] = str(failure_details.get("classification", ""))
    return params


def _mlflow_summary_metrics(output_dir: Path, report: QwenMultiObjectiveReport) -> dict[str, float]:
    benchmark_isolation_mode = _parse_benchmark_isolation_mode(report.benchmark_isolation_mode)
    kd_timing = _kd_timing_summary(report.trials)
    search_throughput = _search_throughput_summary(report)
    exit_decision = dict(report.exit_decision) or _optimizer_exit_decision(report).to_dict()
    width_filter_summary = dict(report.width_search_parameters.get("width_materialization_filter_summary", {}) or {})
    bundle_summary = dict(report.width_search_parameters.get("width_recipe_bundle_catalog_summary", {}) or {})
    efficiency = _search_space_efficiency_summary(report)
    uniform_summary = dict(width_filter_summary.get("uniform_attention_summary", {}) or {})
    global_mlp_summary = dict(width_filter_summary.get("global_mlp_summary", {}) or {})
    layer_local_summary = dict(width_filter_summary.get("layer_local_attention_summary", {}) or {})
    uniform_totals = _attention_width_mode_summary_totals(report, "uniform_all_layer_attention")
    layer_local_totals = _attention_width_mode_summary_totals(report, "layer_local_structural_attention")
    benchmark_equivalence = _benchmark_equivalence_summary(report)
    baseline_reuse = dict(report.baseline_reuse or {})
    metrics = {
        "summary.trial_count": float(report.trial_count),
        "summary.completed_count": float(report.completed_count),
        "summary.failed_count": float(report.failed_count),
        "summary.exit_code": float(exit_decision.get("exit_code", _optimizer_exit_code(report))),
        "summary.exit_classified_failure_count": float(exit_decision.get("classified_failure_count", 0.0)),
        "summary.exit_unclassified_failure_count": float(exit_decision.get("unclassified_failure_count", 0.0)),
        "summary.benchmark_equivalence_equivalent": float(bool(benchmark_equivalence.get("equivalent", True))),
        "summary.benchmark_equivalence_checked_candidate_count": float(
            benchmark_equivalence.get("checked_candidate_count", 0) or 0
        ),
        "summary.benchmark_equivalence_mismatch_count": float(benchmark_equivalence.get("mismatch_count", 0) or 0),
        "summary.benchmark_equivalence_missing_contract_count": float(
            benchmark_equivalence.get("missing_contract_count", 0) or 0
        ),
        "summary.benchmark_equivalence_baseline_parallel_mismatch_count": float(
            benchmark_equivalence.get("baseline_parallel_contract_mismatch_count", 0) or 0
        ),
        "summary.baseline_reuse_enabled": float(bool(baseline_reuse.get("reuse_enabled", False))),
        "summary.baseline_reuse_skipped": float(bool(baseline_reuse.get("baseline_skipped", False))),
        "summary.baseline_reuse_mismatch_count": float(len(baseline_reuse.get("mismatched_fields", ()) or ())),
        "summary.baseline_reuse_warning": float(str(baseline_reuse.get("verification_result", "")) == "warning"),
        "summary.fail_hard_on_candidate_failures": float(report.fail_hard_on_candidate_failures),
        "summary.per_trial_kd_enabled": float(report.per_trial_kd_enabled),
        "summary.per_trial_kd_ran_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.kd.ran") == 1.0)
        ),
        "summary.per_trial_kd_failed_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.kd.failed") == 1.0)
        ),
        "summary.per_trial_kd_skipped_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.kd.skipped") == 1.0)
        ),
        "summary.per_trial_tinybenchmarks_enabled": float(report.per_trial_tinybenchmarks_enabled),
        "summary.per_trial_tinybenchmarks_ran_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.tinybenchmarks.ran") == 1.0)
        ),
        "summary.per_trial_tinybenchmarks_failed_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.tinybenchmarks.failed") == 1.0)
        ),
        "summary.per_trial_tinybenchmarks_skipped_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.tinybenchmarks.skipped") == 1.0)
        ),
        "summary.per_trial_deployment_benchmark_mode_deferred": 1.0
        if report.per_trial_deployment_benchmark_mode == PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DEFERRED
        else 0.0,
        "summary.per_trial_deployment_benchmark_mode_inline": 1.0
        if report.per_trial_deployment_benchmark_mode == PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_INLINE
        else 0.0,
        "summary.per_trial_deployment_benchmark_mode_disabled": 1.0
        if report.per_trial_deployment_benchmark_mode == PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE_DISABLED
        else 0.0,
        "summary.per_trial_deployment_benchmark_deferred_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.deployment_benchmark.deferred") == 1.0)
        ),
        "summary.per_trial_deployment_benchmark_ran_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.deployment_benchmark.ran") == 1.0)
        ),
        "summary.per_trial_deployment_benchmark_completed_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.deployment_benchmark.completed") == 1.0)
        ),
        "summary.per_trial_deployment_benchmark_failed_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.deployment_benchmark.failed") == 1.0)
        ),
        "summary.per_trial_deployment_benchmark_skipped_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.deployment_benchmark.skipped") == 1.0)
        ),
        "summary.per_trial_optimizer_latency_source_materialized_probe": 1.0
        if report.per_trial_optimizer_latency_source == PER_TRIAL_OPTIMIZER_LATENCY_SOURCE_MATERIALIZED_PROBE
        else 0.0,
        "summary.per_trial_materialized_probe_ran_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.materialized_probe.ran") == 1.0)
        ),
        "summary.per_trial_materialized_probe_completed_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.materialized_probe.completed") == 1.0)
        ),
        "summary.per_trial_materialized_probe_failed_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("per_trial.materialized_probe.failed") == 1.0)
        ),
        "summary.per_trial_quality_gate_stage_masked_proxy": 1.0
        if report.per_trial_quality_gate_stage == PER_TRIAL_QUALITY_GATE_STAGE_MASKED_PROXY
        else 0.0,
        "summary.per_trial_quality_gate_stage_post_materialization": 1.0
        if report.per_trial_quality_gate_stage == PER_TRIAL_QUALITY_GATE_STAGE_POST_MATERIALIZATION
        else 0.0,
        "summary.per_trial_quality_gate_stage_post_kd_materialized": 1.0
        if report.per_trial_quality_gate_stage == PER_TRIAL_QUALITY_GATE_STAGE_POST_KD_MATERIALIZED
        else 0.0,
        "summary.per_trial_quality_gate_stage_disabled": 1.0
        if report.per_trial_quality_gate_stage == PER_TRIAL_QUALITY_GATE_STAGE_DISABLED
        else 0.0,
        "summary.per_trial_masked_proxy_rejection_deferred_count": float(
            sum(
                1
                for trial in report.trials
                if trial.metrics.get("per_trial.quality_gate.masked_proxy_rejection_deferred") == 1.0
            )
        ),
        "summary.per_trial_materialized_quality_gate_applied_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("quality.materialized.gate_applied") == 1.0)
        ),
        "summary.per_trial_materialized_quality_gate_rejected_count": float(
            sum(
                1
                for trial in report.trials
                if trial.failure_details.get("category") == "quality_gate"
                and str(trial.failure_details.get("stage", "")).endswith("quality_gate")
            )
        ),
        "summary.per_trial_retention_deleted_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("materialization.retention.deleted") == 1.0)
        ),
        "summary.benchmark_isolation_applied_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("benchmark.isolation.applied") == 1.0)
        ),
        "summary.benchmark_isolation_cache_clear_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("benchmark.isolation.cache_clear") == 1.0)
        ),
        "summary.benchmark_isolation_full_unload_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("benchmark.isolation.full_unload") == 1.0)
        ),
        "summary.benchmark_isolation_mode_none": 1.0
        if benchmark_isolation_mode == BENCHMARK_ISOLATION_NONE
        else 0.0,
        "summary.benchmark_isolation_mode_cache_clear": 1.0
        if benchmark_isolation_mode == BENCHMARK_ISOLATION_CACHE_CLEAR
        else 0.0,
        "summary.benchmark_isolation_mode_full_unload": 1.0
        if benchmark_isolation_mode == BENCHMARK_ISOLATION_FULL_UNLOAD
        else 0.0,
        "summary.objective_quality_weight": float(report.objective_quality_weight),
        "summary.objective_latency_weight": float(report.objective_latency_weight),
        "summary.objective_quality_target_retention": float(report.objective_quality_target_retention or 0.0),
        "summary.objective_quality_saturated_trial_count": float(
            sum(1 for trial in report.trials if trial.objective_quality_saturated)
        ),
        "summary.pruned_count": float(report.pruned_count),
        "summary.unique_candidate_count": float(report.unique_candidate_count),
        "summary.duplicate_candidate_count": float(report.duplicate_candidate_count),
        "summary.duplicate_pruned_count": float(report.duplicate_pruned_count),
        "summary.unique_candidate_rate": float(efficiency.get("unique_candidate_rate", 0.0) or 0.0),
        "summary.duplicate_candidate_rate": float(efficiency.get("duplicate_candidate_rate", 0.0) or 0.0),
        "summary.duplicate_pruned_rate": float(efficiency.get("duplicate_pruned_rate", 0.0) or 0.0),
        "summary.completed_unique_candidate_rate": float(
            efficiency.get("completed_unique_candidate_rate", 0.0) or 0.0
        ),
        "summary.estimated_search_space_size": float(efficiency.get("estimated_search_space_size", 0.0) or 0.0),
        "summary.search_space_efficiency_warning": float(bool(efficiency.get("warning", False))),
        "summary.search_space_efficiency_strict": float(bool(efficiency.get("strict", False))),
        "summary.exhausted_search_space": float(report.exhausted_search_space),
        "summary.actual_duration_seconds": float(report.wall_clock_seconds),
        "summary.finalist_count": float(sum(1 for trial in report.trials if trial.finalist_candidate)),
        "summary.width_group_choice_count": float(
            report.width_search_parameters.get("width_group_choice_count", 0) or 0
        ),
        "summary.width_recipe_bundle_catalog_enabled": float(bool(bundle_summary.get("enabled", False))),
        "summary.width_recipe_bundle_discovered_choice_count": float(
            bundle_summary.get("discovered_choice_count", 0) or 0
        ),
        "summary.width_recipe_bundle_post_stratum_candidate_count": float(
            bundle_summary.get("post_stratum_candidate_count", 0) or 0
        ),
        "summary.width_recipe_bundle_count": float(bundle_summary.get("bundle_count", 0) or 0),
        "summary.width_recipe_bundle_trait_count": float(bundle_summary.get("trait_count", 0) or 0),
        "summary.width_recipe_bundle_context_count": float(bundle_summary.get("context_count", 0) or 0),
        "summary.width_recipe_bundle_catalog_target_reached": float(
            bool(bundle_summary.get("catalog_target_reached", False))
        ),
        "summary.width_recipe_bundle_catalog_hard_cap_reached": float(
            bool(bundle_summary.get("catalog_hard_cap_reached", False))
        ),
        "summary.width_group_choice_count_raw": float(
            dict(report.width_search_parameters.get("width_materialization_filter_summary", {}) or {}).get(
                "raw_choice_count", 0
            )
            or 0
        ),
        "summary.width_group_choice_count_filtered": float(
            dict(report.width_search_parameters.get("width_materialization_filter_summary", {}) or {}).get(
                "filtered_choice_count", 0
            )
            or 0
        ),
        "summary.width_group_choice_count_excluded": float(
            dict(report.width_search_parameters.get("width_materialization_filter_summary", {}) or {}).get(
                "excluded_choice_count", 0
            )
            or 0
        ),
        "summary.uniform_attention_width_pruning_enabled": float(
            bool(report.width_search_parameters.get("uniform_attention_width_pruning_enabled", False))
        ),
        "summary.uniform_attention_generated_choice_count": float(
            width_filter_summary.get("uniform_attention_generated_choice_count", 0)
            or 0
        ),
        "summary.uniform_attention_filtered_choice_count": float(
            uniform_summary.get("filtered_choice_count", 0)
            or 0
        ),
        "summary.uniform_attention_materialization_safe": float(bool(uniform_summary.get("materialization_safe", False))),
        "summary.uniform_attention_query_heads_per_kv": float(
            uniform_summary.get("attention_query_heads_per_kv", 0) or 0
        ),
        "summary.uniform_attention_materializable_unit_count": float(
            uniform_summary.get("attention_materializable_unit_count", 0) or 0
        ),
        "summary.uniform_attention_sample_count": uniform_totals["sample_count"],
        "summary.uniform_attention_pass_count": uniform_totals["pass_count"],
        "summary.uniform_attention_reject_count": uniform_totals["reject_count"],
        "summary.uniform_attention_finalist_count": uniform_totals["finalist_count"],
        "summary.uniform_attention_materialized_count": uniform_totals["materialized_count"],
        "summary.global_mlp_generated_choice_count": float(
            width_filter_summary.get("global_mlp_generated_choice_count", 0)
            or 0
        ),
        "summary.global_mlp_layer_count": float(global_mlp_summary.get("layer_count", 0) or 0),
        "summary.global_mlp_rank_count": float(global_mlp_summary.get("rank_count", 0) or 0),
        "summary.layer_local_attention_width_pruning_enabled": float(
            bool(report.width_search_parameters.get("layer_local_attention_width_pruning_enabled", False))
        ),
        "summary.layer_local_attention_generated_choice_count": float(
            width_filter_summary.get("layer_local_attention_generated_choice_count", 0)
            or 0
        ),
        "summary.layer_local_attention_filtered_choice_count": float(
            layer_local_summary.get("filtered_choice_count", 0)
            or 0
        ),
        "summary.layer_local_attention_materialization_safe": float(
            bool(layer_local_summary.get("materialization_safe", False))
        ),
        "summary.layer_local_attention_query_heads_per_kv": float(
            layer_local_summary.get("attention_query_heads_per_kv", 0) or 0
        ),
        "summary.layer_local_attention_materializable_unit_count": float(
            layer_local_summary.get("attention_materializable_unit_count", 0) or 0
        ),
        "summary.layer_local_attention_sample_count": layer_local_totals["sample_count"],
        "summary.layer_local_attention_pass_count": layer_local_totals["pass_count"],
        "summary.layer_local_attention_reject_count": layer_local_totals["reject_count"],
        "summary.layer_local_attention_finalist_count": layer_local_totals["finalist_count"],
        "summary.layer_local_attention_materialized_count": layer_local_totals["materialized_count"],
        "summary.search_parallelism": float(
            _effective_search_parallelism(
                QwenMultiObjectiveConfig(
                    search_gpu_devices=report.search_gpu_devices,
                    search_parallelism=report.search_parallelism,
                    search_workers_per_gpu=report.search_workers_per_gpu,
                ),
                report.trial_count,
            )
        ),
        "summary.search_workers_per_gpu": float(report.search_workers_per_gpu),
        "summary.search_worker_gpu_count": float(len(report.search_gpu_devices)),
        "summary.search_worker_assignment_count": float(
            len(
                _search_worker_gpu_assignments(
                    QwenMultiObjectiveConfig(
                        search_gpu_devices=report.search_gpu_devices,
                        search_parallelism=report.search_parallelism,
                        search_workers_per_gpu=report.search_workers_per_gpu,
                    ),
                    report.trial_count,
                )
            )
        ),
        "summary.search_worker_gpu_density_max": float(
            max(
                _search_worker_gpu_density(
                    _search_worker_gpu_assignments(
                        QwenMultiObjectiveConfig(
                            search_gpu_devices=report.search_gpu_devices,
                            search_parallelism=report.search_parallelism,
                            search_workers_per_gpu=report.search_workers_per_gpu,
                        ),
                        report.trial_count,
                    )
                ).values(),
                default=0,
            )
        ),
        "summary.baseline_parallelism": float(
            _effective_baseline_parallelism(
                QwenMultiObjectiveConfig(
                    baseline_gpu_devices=report.baseline_gpu_devices,
                    baseline_max_parallelism=report.baseline_max_parallelism,
                )
            )
        ),
        "summary.benchmark_parallelism": float(
            _effective_benchmark_parallelism(
                QwenMultiObjectiveConfig(
                    benchmark_gpu_devices=report.benchmark_gpu_devices,
                    benchmark_max_parallelism=report.benchmark_max_parallelism,
                ),
                sum(1 for trial in report.trials if trial.benchmark_started_at is not None),
            )
        ),
        "summary.benchmark_data_sharding_split_requested": 1.0
        if report.run_parameters.get("benchmark_data_sharding_mode") == BENCHMARK_DATA_SHARDING_SPLIT
        else 0.0,
        "summary.benchmark_data_sharding_effective_count": float(
            sum(1 for trial in report.trials if float(trial.metrics.get("benchmark.data_sharding_effective", 0.0) or 0.0) > 0.0)
        ),
        "summary.search_timed_trial_count": float(search_throughput["timed_trial_count"]),
        "summary.search_trial_throughput_per_minute": float(search_throughput["trial_throughput_per_minute"]),
        "summary.search_completed_trial_throughput_per_minute": float(
            search_throughput["completed_trial_throughput_per_minute"]
        ),
        "summary.search_worker_wall_clock_total_seconds": float(search_throughput["worker_wall_clock_total_seconds"]),
        "summary.search_worker_wall_clock_mean_seconds": float(search_throughput["worker_wall_clock_mean_seconds"]),
        "summary.search_worker_utilization_ratio": float(search_throughput["worker_utilization_ratio"]),
        "summary.search_latency_skipped_count": float(search_throughput["latency_skipped_count"]),
        "summary.search_active_worker_count": float(search_throughput["active_worker_count"]),
        "summary.search_active_gpu_count": float(search_throughput["active_gpu_count"]),
        "summary.search_max_workers_per_gpu": float(search_throughput["max_workers_per_gpu"]),
        "summary.pareto_count": float(report.pareto_count),
        "summary.pareto_retained_count": float(report.pareto_retained_count),
        "summary.pareto_skipped_count": float(report.pareto_skipped_count),
        "summary.extra_quality_finalist_count": float(report.extra_quality_finalist_count),
        "summary.finalist_selection_mode_configured": float(
            FINALIST_SELECTION_MODES.index(report.finalist_selection_mode)
            if report.finalist_selection_mode in FINALIST_SELECTION_MODES
            else -1
        ),
        "summary.materialized_count": float(sum(1 for trial in report.trials if trial.materialized)),
        "summary.retained_artifact_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("materialization.retained_artifact") == 1.0)
        ),
        "summary.calibrated_count": float(sum(1 for trial in report.trials if "deployment.latency_p95_seconds" in trial.metrics)),
        "summary.checkpoint_count": float(len(report.checkpoint_materializations)),
        "summary.checkpoint_retained_count": float(sum(1 for checkpoint in report.checkpoint_materializations if checkpoint.retained)),
        "summary.benchmark_worker_failed_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("benchmark.worker_failed") == 1.0)
        ),
        "summary.finalist_materialization_parallelism_requested": float(report.finalist_materialization_parallelism),
        "summary.finalist_materialization_parallelism_effective": float(
            max(
                (
                    trial.metrics.get("materialization.worker_count", 0.0)
                    for trial in report.trials
                    if "materialization.worker_count" in trial.metrics
                ),
                default=1.0,
            )
        ),
        "summary.materialization_worker_failed_count": float(
            sum(1 for trial in report.trials if trial.metrics.get("materialization.worker_failed") == 1.0)
        ),
        "summary.kd_gpu_device_count": float(len(report.kd_gpu_devices)),
        "summary.quality_gate_rejection_count": float(
            sum(
                1
                for trial in report.trials
                if trial.failure_details.get("classification") == "quality_gate_rejection"
            )
        ),
        "summary.pruning_runtime_exception_count": float(
            sum(
                1
                for trial in report.trials
                if trial.failure_details.get("classification") == "pruning_runtime_exception"
            )
        ),
        "summary.materialization_failure_count": float(
            sum(1 for trial in report.trials if trial.failure_details.get("category") == "materialization")
        ),
        "summary.tinybenchmarks_failure_count": float(
            sum(1 for trial in report.trials if trial.failure_details.get("category") == "tinybenchmarks")
        ),
        "summary.benchmark_failure_count": float(
            sum(1 for trial in report.trials if trial.failure_details.get("category") == "benchmark")
        ),
        "summary.kd.materialized_finalist_count": float(kd_timing["materialized_finalist_count"]),
        "summary.kd.timed_finalist_count": float(kd_timing["timed_finalist_count"]),
        "summary.kd.wall_clock_total_seconds": float(kd_timing["wall_clock_total_seconds"]),
        "summary.kd.wall_clock_mean_seconds": float(kd_timing["wall_clock_mean_seconds"]),
        "summary.kd.wall_clock_max_seconds": float(kd_timing["wall_clock_max_seconds"]),
    }
    usage = shutil.disk_usage(output_dir)
    metrics["disk.free_gb"] = usage.free / (1024**3)
    metrics["disk.min_free_gb"] = report.min_free_disk_gb
    metrics.update(_latency_calibration_summary_metrics(report))
    metrics.update(_quality_calibration_summary_metrics(report))
    metrics.update(_adaptive_reject_summary_metrics(report))
    metrics.update(_adaptive_search_weight_summary_metrics(report))
    metrics.update({f"summary.{key}": value for key, value in report.baseline_metrics.items()})
    return metrics

def _baseline_performance_summary(baseline_metrics: Mapping[str, float]) -> dict[str, float | None]:
    return {
        "tinybenchmarks_composite_score": _optional_float(baseline_metrics.get("baseline.tinybenchmarks.composite_score")),
        "deployment_latency_p95_seconds": _optional_float(baseline_metrics.get("baseline.latency_p95_seconds")),
        "throughput_tokens_per_second": _optional_float(baseline_metrics.get("baseline.tokens_per_second")),
        "gpu_memory_allocated_mb": _optional_float(baseline_metrics.get("baseline.gpu_memory_allocated_mb")),
        "gpu_memory_generation_peak_mb": _optional_float(baseline_metrics.get("baseline.gpu_memory_peak_mb")),
        "gpu_memory_model_loaded_mb": _optional_float(baseline_metrics.get("baseline.gpu_memory_model_loaded_mb")),
        "gpu_memory_model_load_delta_mb": _optional_float(baseline_metrics.get("baseline.gpu_memory_model_load_delta_mb")),
        "gpu_memory_generation_peak_delta_mb": _optional_float(
            baseline_metrics.get("baseline.gpu_memory_generation_peak_delta_mb")
        ),
        "gpu_memory_reserved_mb": _optional_float(baseline_metrics.get("baseline.gpu_memory_reserved_mb")),
        "heldout_loss": _optional_float(baseline_metrics.get("baseline.heldout_loss")),
        "perplexity": _optional_float(baseline_metrics.get("baseline.perplexity")),
    }


def _finalist_quality_value(trial: QwenMultiObjectiveTrialResult, metrics: Mapping[str, object]) -> float | None:
    if _optional_float(metrics.get("tinybenchmarks.skipped")) == 1.0:
        return None
    return _optional_float(metrics.get("tinybenchmarks.composite_score", trial.benchmark_score))


def _finalist_performance_summary(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    baseline = report.baseline_metrics
    calibration_summary = dict(_latency_calibration_analysis(report)["summary"])
    deployment_ranking_enabled = bool(calibration_summary.get("deployment_confirmed_finalist_ranking_enabled", False))
    deployment_reordered = deployment_ranking_enabled and calibration_summary.get("calibration_health_status") == "weak"
    baseline_score = _positive_float(baseline.get("baseline.tinybenchmarks.composite_score"))
    baseline_latency = _positive_float(baseline.get("baseline.latency_p95_seconds"))
    baseline_throughput = _positive_float(baseline.get("baseline.tokens_per_second"))
    architecture_counts: dict[str, int] = {}
    for trial in report.trials:
        key = _equivalent_profile_key(trial)
        architecture_counts[key] = architecture_counts.get(key, 0) + 1
    width_group_channel_counts = _width_group_channel_counts(report.width_pruning_group_map_path)

    rows: list[dict[str, object]] = []
    for trial in report.trials:
        if not _successful_finalized_candidate(trial):
            continue
        metrics = dict(trial.metrics)
        accuracy = _finalist_quality_value(trial, metrics)
        quality_validated = (
            _optional_float(metrics.get("tinybenchmarks.skipped")) != 1.0
            and "tinybenchmarks.composite_score" in metrics
        )
        latency = _optional_float(metrics.get("deployment.latency_p95_seconds", trial.latency_p95_seconds))
        throughput = _optional_float(metrics.get("benchmark.tokens_per_second"))
        accuracy_proportion = _ratio(accuracy, baseline_score)
        latency_proportion = _ratio(latency, baseline_latency)
        throughput_proportion = _ratio(throughput, baseline_throughput)
        key = _equivalent_profile_key(trial)
        rows.append(
            {
                "trial_number": trial.trial_number,
                "candidate_id": trial.candidate_id,
                "membership": _finalist_membership(trial),
                "selection_confirmation": _finalist_selection_confirmation(
                    trial,
                    deployment_reordered=deployment_reordered,
                ),
                "deployment_confirmed_rank": None,
                "pareto_candidate": trial.pareto_candidate,
                "top_k_candidate": trial.extra_quality_finalist,
                "selection_mode": trial.finalist_selection_mode,
                "selection_reason": trial.finalist_selection_reason,
                "pruning_intervention": _pruning_intervention_summary_with_channel_counts(
                    trial.params,
                    width_group_channel_counts,
                ),
                "accuracy": accuracy,
                "accuracy_proportion_of_baseline": accuracy_proportion,
                "quality_validated": quality_validated,
                "latency_p95_seconds": latency,
                "latency_semantics": _trial_deployment_latency_semantics(trial),
                "generation_max_tokens": _generation_max_tokens(report),
                "generation_benchmark_iterations": _generation_benchmark_iterations(report),
                "generation_benchmark_warmup_iterations": _generation_benchmark_warmup_iterations(report),
                "latency_proportion_of_baseline": latency_proportion,
                "throughput_tokens_per_second": throughput,
                "throughput_proportion_of_baseline": throughput_proportion,
                "kd_knowledge_recovery_proportion": accuracy_proportion,
                "kd_loss_initial": _optional_float(metrics.get("kd.loss_initial")),
                "kd_loss_final": _optional_float(metrics.get("kd.loss_final")),
                "width_materialization": _width_materialization_label(metrics),
                "latency_claim_ready": _latency_claim_ready_label(metrics),
                "latency_semantics": _trial_deployment_latency_semantics(trial),
                "generation_max_tokens": _generation_max_tokens(report),
                "generation_benchmark_iterations": _generation_benchmark_iterations(report),
                "generation_benchmark_warmup_iterations": _generation_benchmark_warmup_iterations(report),
                "search_latency_p95_seconds": _optional_float(metrics.get("search.latency_p95_seconds")),
                "deployment_latency_p50_seconds": _optional_float(metrics.get("deployment.latency_p50_seconds")),
                "deployment_latency_p95_seconds": _optional_float(metrics.get("deployment.latency_p95_seconds")),
                "deployment_gpu_memory_peak_mb": _optional_float(metrics.get("deployment.gpu_memory_peak_mb")),
                "deployment_gpu_memory_model_loaded_mb": _optional_float(
                    metrics.get("deployment.gpu_memory_model_loaded_mb")
                ),
                "deployment_gpu_memory_model_load_delta_mb": _optional_float(
                    metrics.get("deployment.gpu_memory_model_load_delta_mb")
                ),
                "deployment_gpu_memory_generation_peak_delta_mb": _optional_float(
                    metrics.get("deployment.gpu_memory_generation_peak_delta_mb")
                ),
                "deployment_gpu_memory_reserved_mb": _optional_float(metrics.get("deployment.gpu_memory_reserved_mb")),
                "deployment_load_time_seconds": _optional_float(metrics.get("deployment.load_time_seconds")),
                "latency_calibration_error_seconds": _optional_float(
                    metrics.get("latency.calibration.search_to_deployment_error_seconds")
                ),
                "latency_calibration_error_percent": _optional_float(
                    metrics.get("latency.calibration.search_to_deployment_error_percent")
                ),
                "width_surgery_group_count": _optional_float(metrics.get("materialization.width_surgery_group_count")),
                "architecture_hash": trial.architecture_hash,
                "equivalent_profile_key": key,
                "equivalent_profile_count": architecture_counts.get(key, 1),
            }
        )
    if deployment_reordered:
        rows = sorted(rows, key=_deployment_confirmed_finalist_sort_key)
    for index, row in enumerate(rows, start=1):
        row["deployment_confirmed_rank"] = index if deployment_reordered else None
    return rows


def _finalist_selection_confirmation(
    trial: QwenMultiObjectiveTrialResult,
    *,
    deployment_reordered: bool,
) -> str:
    if deployment_reordered and _optional_float(trial.metrics.get("deployment.latency_p95_seconds")) is not None:
        return "deployment_reordered"
    if _optional_float(trial.metrics.get("deployment.latency_p95_seconds")) is not None:
        return "deployment_confirmed"
    return "proxy_selected"


def _deployment_confirmed_finalist_sort_key(row: Mapping[str, object]) -> tuple[float, float, float, float]:
    throughput = _optional_float(row.get("throughput_tokens_per_second")) or 0.0
    latency = _optional_float(row.get("deployment_latency_p95_seconds"))
    if latency is None:
        latency = _optional_float(row.get("latency_p95_seconds"))
    quality = _optional_float(row.get("accuracy")) or 0.0
    trial_number = _optional_float(row.get("trial_number")) or 0.0
    return (-throughput, latency if latency is not None else float("inf"), -quality, trial_number)


def _structural_materialization_validation_summary(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for trial in report.trials:
        if not _successful_finalized_candidate(trial):
            continue
        metrics = dict(trial.metrics)
        rows.append(
            {
                "trial_number": trial.trial_number,
                "candidate_id": trial.candidate_id,
                "width_materialization": _width_materialization_label(metrics),
                "latency_claim_ready": _latency_claim_ready_label(metrics),
                "latency_semantics": _trial_deployment_latency_semantics(trial),
                "generation_max_tokens": _generation_max_tokens(report),
                "generation_benchmark_iterations": _generation_benchmark_iterations(report),
                "generation_benchmark_warmup_iterations": _generation_benchmark_warmup_iterations(report),
                "search_latency_p95_seconds": _optional_float(metrics.get("search.latency_p95_seconds")),
                "deployment_latency_p50_seconds": _optional_float(metrics.get("deployment.latency_p50_seconds")),
                "deployment_latency_p95_seconds": _optional_float(metrics.get("deployment.latency_p95_seconds")),
                "deployment_tokens_per_second": _optional_float(metrics.get("deployment.tokens_per_second")),
                "deployment_gpu_memory_peak_mb": _optional_float(metrics.get("deployment.gpu_memory_peak_mb")),
                "deployment_gpu_memory_model_loaded_mb": _optional_float(
                    metrics.get("deployment.gpu_memory_model_loaded_mb")
                ),
                "deployment_gpu_memory_model_load_delta_mb": _optional_float(
                    metrics.get("deployment.gpu_memory_model_load_delta_mb")
                ),
                "deployment_gpu_memory_generation_peak_delta_mb": _optional_float(
                    metrics.get("deployment.gpu_memory_generation_peak_delta_mb")
                ),
                "deployment_gpu_memory_reserved_mb": _optional_float(metrics.get("deployment.gpu_memory_reserved_mb")),
                "deployment_load_time_seconds": _optional_float(metrics.get("deployment.load_time_seconds")),
                "latency_calibration_error_seconds": _optional_float(
                    metrics.get("latency.calibration.search_to_deployment_error_seconds")
                ),
                "latency_calibration_error_percent": _optional_float(
                    metrics.get("latency.calibration.search_to_deployment_error_percent")
                ),
                "width_surgery_group_count": _optional_float(metrics.get("materialization.width_surgery_group_count")),
                "objective_latency_source": _objective_latency_source(metrics),
                "artifact_uri": trial.artifact_uri or "",
            }
        )
    return rows


def _finalist_failure_summary(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    width_group_channel_counts = _width_group_channel_counts(report.width_pruning_group_map_path)
    for trial in report.trials:
        if not trial.finalist_candidate or _successful_finalized_candidate(trial):
            continue
        failure_details = dict(trial.failure_details)
        rows.append(
            {
                "trial_number": trial.trial_number,
                "candidate_id": trial.candidate_id,
                "state": trial.state,
                "membership": _finalist_membership(trial),
                "pruning_intervention": _pruning_intervention_summary_with_channel_counts(
                    trial.params,
                    width_group_channel_counts,
                ),
                "failure_modes": list(trial.failure_modes),
                "failure_classification": str(failure_details.get("classification", "")),
                "failure_category": str(failure_details.get("category", "")),
                "failure_stage": str(failure_details.get("stage", "")),
                "exception_type": str(failure_details.get("exception_type", "")),
                "exception_message": str(failure_details.get("exception_message", failure_details.get("message", ""))),
                "created_at": str(failure_details.get("created_at", "")),
                "benchmark_gpu_device": str(failure_details.get("benchmark_gpu_device", trial.benchmark_gpu_device or "")),
                "materialized": trial.materialized,
                "artifact_uri": trial.artifact_uri or "",
                "architecture_hash": trial.architecture_hash,
            }
        )
    return rows


def _finalist_failure_details_artifact(report: QwenMultiObjectiveReport) -> dict[str, object]:
    failures: list[dict[str, object]] = []
    for trial in report.trials:
        if not trial.finalist_candidate or _successful_finalized_candidate(trial):
            continue
        details = dict(trial.failure_details)
        if not details:
            details = {
                "schema_version": "qwen-finalist-failure-v1",
                "run_id": report.run_id,
                "classification": "",
                "category": "",
                "stage": "",
                "candidate_id": trial.candidate_id,
                "trial_number": trial.trial_number,
                "state": trial.state,
            }
        details.setdefault("run_id", report.run_id)
        details.setdefault("candidate_id", trial.candidate_id)
        details.setdefault("trial_number", trial.trial_number)
        details.setdefault("state", trial.state)
        details.setdefault("artifact_uri", trial.artifact_uri or "")
        details["failure_modes"] = list(trial.failure_modes)
        failures.append(details)
    return {
        "schema_version": "qwen-finalist-failure-details-v1",
        "run_id": report.run_id,
        "failed_finalist_count": len(failures),
        "failures": failures,
    }


def _successful_finalized_candidate(trial: QwenMultiObjectiveTrialResult) -> bool:
    return trial.finalist_candidate and trial.state == "COMPLETE" and trial.materialized


def _quality_assessment_summary(report: QwenMultiObjectiveReport) -> dict[str, object]:
    rows = _finalist_performance_summary(report)
    notes: list[str] = []
    failed_finalists = _finalist_failure_summary(report)
    if not rows:
        if failed_finalists:
            notes.append(f"{len(failed_finalists)} finalist candidate(s) failed finalization and were excluded.")
        return {
            "best_quality_retention_candidate_id": None,
            "best_latency_candidate_id": None,
            "best_balanced_candidate_id": None,
            "notes": notes or ["No finalized finalist candidates were selected."],
        }
    if failed_finalists:
        notes.append(f"{len(failed_finalists)} finalist candidate(s) failed finalization and were excluded.")
    unvalidated_rows = [row for row in rows if not row.get("quality_validated")]
    if unvalidated_rows:
        notes.append(
            f"{len(unvalidated_rows)} finalized finalist candidate(s) lack validated finalist tinyBenchmarks; "
            "accuracy ratios are omitted or should be treated as unvalidated."
        )

    duplicates = sorted(
        {
            str(row["equivalent_profile_key"])
            for row in rows
            if int(row.get("equivalent_profile_count", 1)) > 1
        }
    )
    for key in duplicates:
        notes.append(f"Equivalent candidate profile repeated for {key}.")
    for row in rows:
        intervention = str(row["pruning_intervention"]).lower()
        latency_ratio = row.get("latency_proportion_of_baseline")
        accuracy_ratio = row.get("accuracy_proportion_of_baseline")
        if "width" in intervention and isinstance(latency_ratio, float) and isinstance(accuracy_ratio, float):
            if latency_ratio >= 1.0 and accuracy_ratio < 1.0:
                notes.append(
                    f"{row['candidate_id']} width pruning did not improve p95 latency enough to justify quality loss."
                )

    validated_rows = [row for row in rows if row.get("quality_validated")]
    best_quality = (
        max(validated_rows, key=lambda row: float(row.get("accuracy_proportion_of_baseline") or -1.0))
        if validated_rows
        else None
    )
    best_latency = min(rows, key=lambda row: float(row.get("latency_p95_seconds") or float("inf")))
    best_balanced = max(validated_rows or rows, key=_balanced_quality_latency_score)
    return {
        "best_quality_retention_candidate_id": best_quality["candidate_id"] if best_quality else None,
        "best_latency_candidate_id": best_latency["candidate_id"],
        "best_balanced_candidate_id": best_balanced["candidate_id"],
        "notes": notes,
    }


def _operational_summary(report: QwenMultiObjectiveReport) -> dict[str, object]:
    exit_decision = dict(report.exit_decision) or _optimizer_exit_decision(report).to_dict()
    return {
        "image_reference": report.image_reference,
        "model_id": report.model_id,
        "run_id": report.run_id,
        "mlflow_experiment_name": report.mlflow_experiment_name,
        "study_name": report.study_name,
        "trial_count": report.trial_count,
        "completed_count": report.completed_count,
        "failed_count": report.failed_count,
        "unique_candidate_count": report.unique_candidate_count,
        "duplicate_candidate_count": report.duplicate_candidate_count,
        "finalist_top_k": report.finalist_top_k,
        "finalist_selection_mode": report.finalist_selection_mode,
        "pareto_finalist_top_k": report.pareto_finalist_top_k,
        "kd_mode": report.kd_mode,
        "kd_epochs": report.kd_epochs,
        "search_gpu_devices": list(report.search_gpu_devices),
        "search_parallelism": report.search_parallelism,
        "search_workers_per_gpu": report.search_workers_per_gpu,
        "search_worker_gpu_assignments": list(
            _search_worker_gpu_assignments(
                QwenMultiObjectiveConfig(
                    search_gpu_devices=report.search_gpu_devices,
                    search_parallelism=report.search_parallelism,
                    search_workers_per_gpu=report.search_workers_per_gpu,
                ),
                report.trial_count,
            )
        ),
        "benchmark_gpu_devices": list(report.benchmark_gpu_devices),
        "benchmark_max_parallelism": report.benchmark_max_parallelism,
        "width_search_parameters": dict(report.width_search_parameters),
        "run_parameters": dict(report.run_parameters),
        "resource_requests": dict(report.resource_requests),
        "runtime_environment": dict(report.runtime_environment),
        "fail_hard_on_candidate_failures": report.fail_hard_on_candidate_failures,
        "exit_decision": exit_decision,
    }


def _stage_timing_summary(report: QwenMultiObjectiveReport) -> dict[str, object]:
    search_durations = [
        float(trial.metrics["search.wall_clock_seconds"])
        for trial in report.trials
        if "search.wall_clock_seconds" in trial.metrics
    ]
    benchmark_durations = [
        float(trial.metrics["benchmark.finished_at"]) - float(trial.metrics["benchmark.started_at"])
        for trial in report.trials
        if trial.finalist_candidate and "benchmark.started_at" in trial.metrics and "benchmark.finished_at" in trial.metrics
    ]
    tinybench_durations = [
        float(trial.metrics["tinybenchmarks.wall_clock_seconds"])
        for trial in report.trials
        if trial.finalist_candidate and "tinybenchmarks.wall_clock_seconds" in trial.metrics
    ]
    kd_durations = [
        float(trial.metrics["kd.wall_clock_seconds"])
        for trial in report.trials
        if trial.finalist_candidate and "kd.wall_clock_seconds" in trial.metrics
    ]
    return {
        "baseline_latency_benchmark_seconds": _optional_float(report.baseline_metrics.get("baseline.load_time_seconds")),
        "baseline_tinybenchmarks_seconds": _optional_float(
            report.baseline_metrics.get("baseline.tinybenchmarks.wall_clock_seconds")
        ),
        "quality_search": _duration_stats(search_durations),
        "finalist_materialization_seconds": _duration_stats(
            [
                float(trial.metrics.get("materialization.wall_clock_seconds", 0.0))
                for trial in report.trials
                if trial.finalist_candidate and "materialization.wall_clock_seconds" in trial.metrics
            ]
        ),
        "kd_seconds": _duration_stats(kd_durations),
        "finalist_latency_benchmark_seconds": _duration_stats(benchmark_durations),
        "finalist_tinybenchmarks_seconds": _duration_stats(tinybench_durations),
        "total_wall_clock_seconds": report.wall_clock_seconds,
    }


def _search_trial_duration(trial: QwenMultiObjectiveTrialResult) -> float | None:
    if trial.search_started_at is not None and trial.search_finished_at is not None:
        duration = float(trial.search_finished_at) - float(trial.search_started_at)
        if duration >= 0:
            return duration
    if "search.wall_clock_seconds" in trial.metrics:
        duration = _optional_float(trial.metrics.get("search.wall_clock_seconds"))
        if duration is not None and duration >= 0:
            return duration
    return None


def _search_trial_start(trial: QwenMultiObjectiveTrialResult) -> float | None:
    if trial.search_started_at is not None:
        return float(trial.search_started_at)
    return None


def _search_trial_finish(trial: QwenMultiObjectiveTrialResult) -> float | None:
    if trial.search_finished_at is not None:
        return float(trial.search_finished_at)
    return None


def _search_throughput_summary(report: QwenMultiObjectiveReport) -> dict[str, object]:
    timed_trials = [
        trial
        for trial in report.trials
        if _search_trial_duration(trial) is not None
    ]
    starts = [_search_trial_start(trial) for trial in timed_trials]
    finishes = [_search_trial_finish(trial) for trial in timed_trials]
    starts = [value for value in starts if value is not None]
    finishes = [value for value in finishes if value is not None]
    worker_wall_clock_total_seconds = sum(float(_search_trial_duration(trial) or 0.0) for trial in timed_trials)
    has_wall_clock_envelope = bool(starts and finishes and max(finishes) >= min(starts))
    wall_clock_seconds = max(finishes) - min(starts) if has_wall_clock_envelope else worker_wall_clock_total_seconds
    search_parallelism = _effective_search_parallelism(
        QwenMultiObjectiveConfig(
            search_gpu_devices=report.search_gpu_devices,
            search_parallelism=report.search_parallelism,
            search_workers_per_gpu=report.search_workers_per_gpu,
        ),
        report.trial_count,
    )
    active_workers = {
        int(trial.search_worker_index)
        for trial in timed_trials
        if trial.search_worker_index is not None
    }
    active_gpus = {
        str(trial.search_gpu_device)
        for trial in timed_trials
        if trial.search_gpu_device
    }
    utilization_parallelism = (
        (min(search_parallelism, len(active_workers)) if active_workers else search_parallelism)
        if has_wall_clock_envelope
        else 1
    )
    latency_skipped_count = sum(1 for trial in report.trials if trial.metrics.get("search.latency_skipped") == 1.0)
    worker_density_rows = _search_worker_density_rows(report)
    return {
        "timed_trial_count": len(timed_trials),
        "completed_count": sum(1 for trial in timed_trials if trial.state == "COMPLETE"),
        "failed_count": sum(1 for trial in timed_trials if trial.state == "FAIL"),
        "quality_gate_rejection_count": sum(
            1
            for trial in report.trials
            if trial.failure_details.get("classification") == "quality_gate_rejection"
        ),
        "latency_skipped_count": latency_skipped_count,
        "search_wall_clock_seconds": wall_clock_seconds,
        "worker_wall_clock_total_seconds": worker_wall_clock_total_seconds,
        "worker_wall_clock_mean_seconds": worker_wall_clock_total_seconds / len(timed_trials) if timed_trials else 0.0,
        "trial_throughput_per_minute": (len(timed_trials) / wall_clock_seconds * 60.0) if wall_clock_seconds else 0.0,
        "completed_trial_throughput_per_minute": (
            sum(1 for trial in timed_trials if trial.state == "COMPLETE") / wall_clock_seconds * 60.0
        )
        if wall_clock_seconds
        else 0.0,
        "worker_utilization_ratio": (
            worker_wall_clock_total_seconds / (wall_clock_seconds * utilization_parallelism)
        )
        if wall_clock_seconds and utilization_parallelism
        else 0.0,
        "search_parallelism": search_parallelism,
        "active_worker_count": len(active_workers),
        "active_gpu_count": len(active_gpus),
        "max_workers_per_gpu": max((int(row["worker_count"]) for row in worker_density_rows), default=0),
    }


def _search_space_efficiency_summary(report: QwenMultiObjectiveReport) -> dict[str, object]:
    requested_trial_count = max(0, int(report.trial_count))
    sampled_count = max(
        requested_trial_count,
        int(report.unique_candidate_count) + int(report.duplicate_candidate_count) + int(report.duplicate_pruned_count),
    )
    denominator = float(sampled_count or requested_trial_count or 1)
    width_params = dict(report.width_search_parameters)
    bundle_summary = dict(width_params.get("width_recipe_bundle_catalog_summary", {}) or {})
    estimated_capacity = _optional_float(width_params.get("estimated_search_space_size"))
    bundle_count = int(bundle_summary.get("bundle_count", 0) or 0)
    bundle_target = int(bundle_summary.get("target", 0) or 0)
    catalog_enabled = bool(bundle_summary.get("enabled", False))
    catalog_target_reached = bool(bundle_summary.get("catalog_target_reached", False))
    duplicate_pruned_rate = round(float(report.duplicate_pruned_count) / denominator, 6)
    duplicate_candidate_rate = round(float(report.duplicate_candidate_count) / denominator, 6)
    unique_candidate_rate = round(float(report.unique_candidate_count) / denominator, 6)
    completed_unique_rate = _ratio(float(report.completed_count), float(report.unique_candidate_count))
    warning_reasons: list[str] = []
    min_capacity_multiplier = _optional_float(
        report.run_parameters.get("search_space_efficiency_min_capacity_multiplier")
    )
    if min_capacity_multiplier is None:
        min_capacity_multiplier = SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER
    duplicate_rate_threshold = _optional_float(
        report.run_parameters.get("search_space_efficiency_duplicate_pruned_rate_warning")
    )
    if duplicate_rate_threshold is None:
        duplicate_rate_threshold = SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING
    if duplicate_pruned_rate > duplicate_rate_threshold:
        warning_reasons.append("duplicate_pruned_rate_high")
    if catalog_enabled and bundle_target > 0 and not catalog_target_reached:
        warning_reasons.append("width_recipe_bundle_catalog_target_missed")
    if (
        estimated_capacity is not None
        and requested_trial_count > 0
        and estimated_capacity < requested_trial_count * min_capacity_multiplier
    ):
        warning_reasons.append("estimated_search_space_capacity_low")
    return {
        "requested_trial_count": requested_trial_count,
        "sampled_candidate_count": sampled_count,
        "unique_candidate_count": int(report.unique_candidate_count),
        "duplicate_candidate_count": int(report.duplicate_candidate_count),
        "duplicate_pruned_count": int(report.duplicate_pruned_count),
        "unique_candidate_rate": unique_candidate_rate,
        "duplicate_candidate_rate": duplicate_candidate_rate,
        "duplicate_pruned_rate": duplicate_pruned_rate,
        "completed_unique_candidate_rate": completed_unique_rate,
        "estimated_search_space_size": estimated_capacity,
        "min_capacity_multiplier": float(min_capacity_multiplier),
        "duplicate_pruned_rate_warning_threshold": float(duplicate_rate_threshold),
        "width_recipe_bundle_catalog_enabled": catalog_enabled,
        "width_recipe_bundle_count": bundle_count,
        "width_recipe_bundle_target": bundle_target,
        "width_recipe_bundle_target_reached": catalog_target_reached,
        "warning": bool(warning_reasons),
        "warning_reasons": warning_reasons,
        "strict": bool(report.run_parameters.get("search_space_efficiency_strict", False)),
    }


def _search_worker_utilization_rows(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str], list[QwenMultiObjectiveTrialResult]] = {}
    for trial in report.trials:
        if trial.search_worker_index is None:
            continue
        key = (int(trial.search_worker_index), str(trial.search_gpu_device or ""))
        grouped.setdefault(key, []).append(trial)
    rows: list[dict[str, object]] = []
    for (worker_index, gpu_device), trials in sorted(grouped.items()):
        durations = [float(_search_trial_duration(trial) or 0.0) for trial in trials if _search_trial_duration(trial) is not None]
        starts = [_search_trial_start(trial) for trial in trials]
        finishes = [_search_trial_finish(trial) for trial in trials]
        starts = [value for value in starts if value is not None]
        finishes = [value for value in finishes if value is not None]
        wall_clock_seconds = max(finishes) - min(starts) if starts and finishes and max(finishes) >= min(starts) else sum(durations)
        worker_wall_clock_seconds = sum(durations)
        rows.append(
            {
                "worker_index": worker_index,
                "gpu_device": gpu_device,
                "trial_count": len(trials),
                "completed_count": sum(1 for trial in trials if trial.state == "COMPLETE"),
                "failed_count": sum(1 for trial in trials if trial.state == "FAIL"),
                "latency_skipped_count": sum(1 for trial in trials if trial.metrics.get("search.latency_skipped") == 1.0),
                "wall_clock_seconds": wall_clock_seconds,
                "worker_wall_clock_seconds": worker_wall_clock_seconds,
                "throughput_per_minute": (len(trials) / wall_clock_seconds * 60.0) if wall_clock_seconds else 0.0,
            }
        )
    return rows


def _search_worker_density_rows(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    grouped: dict[str, list[QwenMultiObjectiveTrialResult]] = {}
    for trial in report.trials:
        if not trial.search_gpu_device:
            continue
        grouped.setdefault(str(trial.search_gpu_device), []).append(trial)
    rows: list[dict[str, object]] = []
    for gpu_device, trials in sorted(grouped.items()):
        workers = {
            int(trial.search_worker_index)
            for trial in trials
            if trial.search_worker_index is not None
        }
        rows.append(
            {
                "gpu_device": gpu_device,
                "worker_count": len(workers),
                "trial_count": len(trials),
                "completed_count": sum(1 for trial in trials if trial.state == "COMPLETE"),
                "failed_count": sum(1 for trial in trials if trial.state == "FAIL"),
                "latency_skipped_count": sum(1 for trial in trials if trial.metrics.get("search.latency_skipped") == 1.0),
                "worker_density": float(len(workers)),
            }
        )
    return rows


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _positive_float(value: object) -> float | None:
    parsed = _optional_float(value)
    if parsed is None or parsed <= 0.0:
        return None
    return parsed


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0.0:
        return None
    return round(numerator / denominator, 6)


def _duration_stats(values: Sequence[float]) -> dict[str, float]:
    clean = sorted(float(value) for value in values if value >= 0.0)
    if not clean:
        return {"count": 0.0, "total_seconds": 0.0, "mean_seconds": 0.0, "median_seconds": 0.0, "p95_seconds": 0.0}
    return {
        "count": float(len(clean)),
        "total_seconds": round(sum(clean), 6),
        "mean_seconds": round(sum(clean) / len(clean), 6),
        "median_seconds": round(_percentile(clean, 50), 6),
        "p95_seconds": round(_percentile(clean, 95), 6),
    }


def _balanced_quality_latency_score(row: Mapping[str, object]) -> float:
    quality = row.get("accuracy_proportion_of_baseline")
    latency = row.get("latency_proportion_of_baseline")
    if not isinstance(quality, float) or not isinstance(latency, float) or latency <= 0.0:
        return -1.0
    return quality / latency


def _finalist_membership(trial: QwenMultiObjectiveTrialResult) -> str:
    if trial.pareto_candidate and trial.extra_quality_finalist:
        return "pareto+top-k"
    if trial.pareto_candidate:
        return "pareto"
    if trial.extra_quality_finalist:
        return "top-k"
    return "finalist"


def _pruning_intervention_summary(params: Mapping[str, object]) -> str:
    return _pruning_intervention_summary_with_channel_counts(params, {})


def _pruning_intervention_summary_with_channel_counts(
    params: Mapping[str, object],
    width_group_channel_counts: Mapping[str, int] | None = None,
) -> str:
    depth_layers = _depth_layers_from_params(params)
    parts = [f"depth layers {','.join(str(layer) for layer in depth_layers)}" if depth_layers else "no depth pruning"]
    keep_ratio = float(params.get("width_keep_ratio", 1.0))
    if keep_ratio < 1.0:
        width_family = params.get("width_target_family")
        width_targets = (str(width_family),) if width_family else tuple(str(target) for target in params.get("width_targets", ()))
        normalized = ",".join(_normalize_width_target_name(target) for target in width_targets)
        group_count = params.get("width_group_count", len(tuple(params.get("width_group_ids", ()))))
        width_group_ids = params.get("width_group_ids", ())
        if isinstance(width_group_ids, str):
            width_group_ids = (width_group_ids,) if width_group_ids else ()
        width_group_ids = tuple(width_group_ids)
        if width_group_ids:
            width_group_ids = tuple(str(group_id) for group_id in width_group_ids if str(group_id))
            budget_suffix = _width_budget_summary_suffix(params)
            width_group_channel_counts = width_group_channel_counts or {}
            if width_group_channel_counts:
                groups = []
                for group_id in width_group_ids:
                    match = re.search(r"channel(\d+)$", group_id)
                    channel_number = match.group(1) if match else group_id
                    channels = width_group_channel_counts.get(group_id)
                    channel_spec = f"{channels} ch" if channels is not None else "unknown ch"
                    groups.append(f"{channel_number} ({channel_spec})")
                group_label = "group" if len(groups) == 1 else "groups"
                parts.append(
                    f"width {normalized or 'unknown'} keep {keep_ratio:g} {group_label} "
                    f"{', '.join(groups)}{budget_suffix}"
                )
            else:
                parts.append(
                    f"width {normalized or 'unknown'} keep {keep_ratio:g} "
                    f"group_ids [{', '.join(width_group_ids)}]{budget_suffix}"
                )
        else:
            group_suffix = "1 group" if group_count == 1 else f"{group_count} groups"
            parts.append(f"width {normalized or 'unknown'} keep {keep_ratio:g} {group_suffix}{_width_budget_summary_suffix(params)}")
    else:
        parts.append("no width pruning")
    return "; ".join(parts)


def _width_budget_summary_suffix(params: Mapping[str, object]) -> str:
    target_channels = _optional_int(params.get("width_budget_target_affected_channels"))
    realized_channels = _optional_int(params.get("width_budget_realized_affected_channels"))
    if target_channels is None or realized_channels is None:
        return ""
    suffix = f" budget {realized_channels}/{target_channels} ch"
    if bool(params.get("width_budget_cap_applied", False)):
        suffix = f"{suffix} capped"
    return suffix


def _width_group_channel_counts(group_map_path: str | None) -> dict[str, int]:
    if not group_map_path:
        return {}
    path = Path(group_map_path)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {
            str(group["group_id"]): len(group.get("channel_indices", ()))
            for group in payload.get("groups", ())
            if "group_id" in group
        }
    except (OSError, ValueError, TypeError):
        return {}


def _normalize_width_target_name(target: str) -> str:
    if target == "self_attn":
        return "attn"
    return target


def _equivalent_profile_key(trial: QwenMultiObjectiveTrialResult) -> str:
    if trial.architecture_hash:
        return f"architecture:{trial.architecture_hash}"
    return f"recipe:{trial.recipe.get('candidate_id', trial.candidate_id)}"


def _runtime_image_reference() -> str:
    for name in ("SLM_QWEN_IMAGE_REFERENCE", "SLM_OPTIMIZER_IMAGE", "IMAGE_REFERENCE", "CONTAINER_IMAGE"):
        value = os.environ.get(name)
        if value:
            return value
    return ""


def _runtime_resource_requests() -> dict[str, str]:
    keys = (
        "CPU_REQUEST",
        "CPU_LIMIT",
        "MEMORY_REQUEST",
        "MEMORY_LIMIT",
        "GPU_COUNT",
        "SLM_QWEN_CPU_REQUEST",
        "SLM_QWEN_CPU_LIMIT",
        "SLM_QWEN_MEMORY_REQUEST",
        "SLM_QWEN_MEMORY_LIMIT",
        "SLM_QWEN_GPU_COUNT",
    )
    return {key: os.environ[key] for key in keys if os.environ.get(key)}


def _runtime_environment_summary(config: QwenMultiObjectiveConfig) -> dict[str, str]:
    return {
        "namespace": os.environ.get("POD_NAMESPACE", ""),
        "pod": os.environ.get("HOSTNAME", ""),
        "job": os.environ.get("JOB_NAME", config.run_id),
    }


def _width_search_parameters(config: QwenMultiObjectiveConfig) -> dict[str, object]:
    space = config.search_space
    return {
        "width_keep_ratios": list(space.width_keep_ratios),
        "width_keep_ratios_by_target": {
            str(target): [float(ratio) for ratio in ratios]
            for target, ratios in sorted(space.width_keep_ratios_by_target.items())
        },
        "width_targets": list(space.width_targets),
        "width_group_targets": list(space.width_group_targets),
        "width_group_layer_min": space.width_group_layer_min,
        "width_group_layer_max": space.width_group_layer_max,
        "width_group_max_groups_per_trial": space.width_group_max_groups_per_trial,
        "width_group_max_groups_per_trial_by_target": {
            str(target): int(count)
            for target, count in sorted(space.width_group_max_groups_per_trial_by_target.items())
        },
        "width_group_slots_enabled": space.width_group_slots_enabled,
        "width_group_search_mode": space.width_group_search_mode,
        "width_recipe_bundle_catalog_summary": _width_recipe_bundle_catalog_summary(space),
        "estimated_search_space_size": _search_space_size(space),
        "width_group_choice_count": len(space.width_group_choices),
        "width_group_score_strategy": config.width_group_score_strategy,
        "width_group_score_top_k_per_bucket": config.width_group_score_top_k_per_bucket,
        "width_group_discovery_cache_mode": config.width_group_discovery_cache_mode,
        "width_group_discovery_order": list(config.width_group_discovery_order),
        "width_group_discovery_cache_dir": config.width_group_discovery_cache_dir or "",
        "width_group_discovery_metadata": dict(config.width_group_discovery_metadata),
        "width_materialization_policy": config.width_materialization_policy,
        "width_materialization_filter_summary": dict(config.width_materialization_filter_summary),
        "uniform_attention_width_pruning_enabled": config.uniform_attention_width_pruning_enabled,
        "uniform_attention_heads_removed_per_layer": list(config.uniform_attention_heads_removed_per_layer),
        "layer_local_attention_width_pruning_enabled": config.layer_local_attention_width_pruning_enabled,
    }


def _search_space_preflight_efficiency_summary(config: QwenMultiObjectiveConfig) -> dict[str, object]:
    bundle_summary = _width_recipe_bundle_catalog_summary(config.search_space)
    estimated_capacity = int(_search_space_size(config.search_space))
    requested_trial_count = int(config.trial_count)
    warning_reasons: list[str] = []
    if (
        bundle_summary.get("enabled")
        and int(bundle_summary.get("target", 0) or 0) > 0
        and not bool(bundle_summary.get("catalog_target_reached", False))
    ):
        warning_reasons.append("width_recipe_bundle_catalog_target_missed")
    if estimated_capacity < requested_trial_count * config.search_space_efficiency_min_capacity_multiplier:
        warning_reasons.append("estimated_search_space_capacity_low")
    return {
        "requested_trial_count": requested_trial_count,
        "estimated_search_space_size": estimated_capacity,
        "min_capacity_multiplier": float(config.search_space_efficiency_min_capacity_multiplier),
        "duplicate_pruned_rate_warning_threshold": float(
            config.search_space_efficiency_duplicate_pruned_rate_warning
        ),
        "width_recipe_bundle_count": int(bundle_summary.get("bundle_count", 0) or 0),
        "width_recipe_bundle_target": int(bundle_summary.get("target", 0) or 0),
        "width_recipe_bundle_target_reached": bool(bundle_summary.get("catalog_target_reached", False)),
        "warning": bool(warning_reasons),
        "warning_reasons": warning_reasons,
        "strict": bool(config.search_space_efficiency_strict),
    }


def _enforce_search_space_efficiency_strict(config: QwenMultiObjectiveConfig) -> None:
    if not config.search_space_efficiency_strict:
        return
    summary = _search_space_preflight_efficiency_summary(config)
    if summary["warning_reasons"]:
        raise ValueError(
            "search-space efficiency preflight failed: "
            + ", ".join(str(reason) for reason in summary["warning_reasons"])
        )


def _adaptive_search_scope_identity(config: QwenMultiObjectiveConfig) -> dict[str, object]:
    payload = _adaptive_search_scope_payload(config)
    search_space_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "model_id": config.model_id,
        "search_space_hash": search_space_hash,
        "search_space_hash_prefix": search_space_hash[:12],
        "adaptive_dimensions": list(config.adaptive_search_weight_dimensions),
    }


def _adaptive_search_scope_payload(config: QwenMultiObjectiveConfig) -> dict[str, object]:
    space = config.search_space
    return {
        "model_id": config.model_id,
        "depth_layer_min": space.depth_layer_min,
        "depth_layer_max": space.depth_layer_max,
        "depth_layer_counts": [int(count) for count in space.depth_layer_counts],
        "width_keep_ratios": [float(ratio) for ratio in space.width_keep_ratios],
        "width_keep_ratios_by_target": {
            str(target): [float(ratio) for ratio in ratios]
            for target, ratios in sorted(space.width_keep_ratios_by_target.items())
        },
        "width_targets": list(space.width_targets),
        "width_group_ids": list(space.width_group_ids),
        "width_group_choices": [
            {
                "group_id": choice.group_id,
                "layer_index": int(choice.layer_index),
                "target": choice.target,
                "ordinal": int(choice.ordinal),
                "affected_channel_count": int(choice.affected_channel_count),
                "score": choice.score,
                "score_rank": choice.score_rank,
            }
            for choice in space.width_group_choices
        ],
        "width_group_layer_min": space.width_group_layer_min,
        "width_group_layer_max": space.width_group_layer_max,
        "width_group_targets": list(space.width_group_targets),
        "width_group_max_groups_per_trial": int(space.width_group_max_groups_per_trial),
        "width_group_max_groups_per_trial_by_target": {
            str(target): int(count)
            for target, count in sorted(space.width_group_max_groups_per_trial_by_target.items())
        },
        "width_group_slots_enabled": bool(space.width_group_slots_enabled),
        "width_group_search_mode": space.width_group_search_mode,
        "width_recipe_bundle_catalog_summary": _width_recipe_bundle_catalog_summary(space),
        "width_materialization_policy": config.width_materialization_policy,
        "uniform_attention_width_pruning_enabled": bool(config.uniform_attention_width_pruning_enabled),
        "uniform_attention_heads_removed_per_layer": [int(count) for count in config.uniform_attention_heads_removed_per_layer],
        "layer_local_attention_width_pruning_enabled": bool(config.layer_local_attention_width_pruning_enabled),
        "adaptive_search_weight_dimensions": list(config.adaptive_search_weight_dimensions),
    }


def _run_parameters(config: QwenMultiObjectiveConfig) -> dict[str, object]:
    prompt_metadata = _multi_objective_heldout_prompt_metadata(config)
    return {
        "trial_count": config.trial_count,
        "completed_trial_deadline": config.run_until or "",
        "min_duration_seconds": config.min_duration_seconds,
        "max_deadline_trials": config.max_deadline_trials,
        "materialization_policy": config.materialization_policy,
        "objective_priority_mode": config.objective_priority_mode,
        "objective_quality_target_retention": config.objective_quality_target_retention,
        "objective_quality_weight": config.objective_quality_weight,
        "objective_latency_weight": config.objective_latency_weight,
        "max_loss_regression": config.max_loss_regression,
        "heldout_prompt_file": str(prompt_metadata.get("heldout_prompt_file", "")),
        "heldout_prompt_source": str(prompt_metadata.get("heldout_prompt_source", "")),
        "heldout_prompt_count": int(prompt_metadata.get("heldout_prompt_count", 0)),
        "heldout_prompt_hash": str(prompt_metadata.get("heldout_prompt_hash", "")),
        "heldout_prompt_duplicate_count": int(prompt_metadata.get("heldout_prompt_duplicate_count", 0)),
        "prompt_source": str(prompt_metadata.get("prompt_source", config.prompt_source)),
        "kd_prompt_file": str(prompt_metadata.get("kd_prompt_file", "" if config.kd_prompt_file is None else config.kd_prompt_file)),
        "kd_prompt_count": int(prompt_metadata.get("kd_prompt_count", len(config.kd_prompts))),
        "kd_prompt_hash": str(prompt_metadata.get("kd_prompt_hash", _heldout_prompt_hash(config.kd_prompts))),
        "benchmark_prompt_file": str(
            prompt_metadata.get("benchmark_prompt_file", "" if config.benchmark_prompt_file is None else config.benchmark_prompt_file)
        ),
        "benchmark_prompt_count": int(prompt_metadata.get("benchmark_prompt_count", len(config.benchmark_prompts))),
        "benchmark_prompt_hash": str(prompt_metadata.get("benchmark_prompt_hash", _heldout_prompt_hash(config.benchmark_prompts))),
        "benchmark_prompt_batch_size": config.benchmark_prompt_batch_size,
        "benchmark_data_sharding_mode": config.benchmark_data_sharding_mode,
        "quality_proxy_batch_size": config.quality_proxy_batch_size,
        "tinybenchmarks_split_datasets": list(prompt_metadata.get("tinybenchmarks_split_datasets", config.tinybenchmarks_split_datasets)),
        "tinybenchmarks_split_dataset_weights": dict(
            prompt_metadata.get("tinybenchmarks_split_dataset_weights", config.tinybenchmarks_split_dataset_weights)
        ),
        "tinybenchmarks_split_ratios": dict(
            prompt_metadata.get("tinybenchmarks_split_ratios", config.tinybenchmarks_split_ratios)
        ),
        "tinybenchmarks_split_seed": int(prompt_metadata.get("tinybenchmarks_split_seed", config.tinybenchmarks_split_seed)),
        "tinybenchmarks_split_version": str(
            prompt_metadata.get("tinybenchmarks_split_version", config.tinybenchmarks_split_version)
        ),
        "tinybenchmarks_split_source_file": str(
            prompt_metadata.get(
                "tinybenchmarks_split_source_file",
                "" if config.tinybenchmarks_split_source_file is None else config.tinybenchmarks_split_source_file,
            )
        ),
        "tinybenchmarks_split_counts": dict(prompt_metadata.get("split_counts", {})),
        "tinybenchmarks_split_counts_by_dataset": dict(prompt_metadata.get("split_counts_by_dataset", {})),
        "tinybenchmarks_eligible_counts_by_dataset": dict(prompt_metadata.get("eligible_counts_by_dataset", {})),
        "finalist_top_k": config.finalist_top_k,
        "finalist_selection_mode": config.finalist_selection_mode,
        "pareto_finalist_top_k": config.pareto_finalist_top_k,
        "latency_calibration_enabled": config.latency_calibration_enabled,
        "latency_calibration_count": config.latency_calibration_count,
        "latency_calibration_pct_gap_threshold": config.latency_calibration_pct_gap_threshold,
        "latency_calibration_min_relative_gap_aligned_rate": (
            config.latency_calibration_min_relative_gap_aligned_rate
        ),
        "latency_calibration_min_directional_agreement_rate": (
            config.latency_calibration_min_directional_agreement_rate
        ),
        "latency_calibration_min_r_squared": config.latency_calibration_min_r_squared,
        "deployment_confirmed_finalist_ranking_enabled": config.deployment_confirmed_finalist_ranking_enabled,
        "per_trial_kd_enabled": config.per_trial_kd_enabled,
        "per_trial_tinybenchmarks_enabled": config.per_trial_tinybenchmarks_enabled,
        "per_trial_deployment_benchmark_mode": config.per_trial_deployment_benchmark_mode,
        "per_trial_quality_gate_stage": _effective_per_trial_quality_gate_stage(config),
        "deferred_benchmark_objective_latency_source": config.deferred_benchmark_objective_latency_source,
        "per_trial_optimizer_latency_source": config.per_trial_optimizer_latency_source,
        "materialized_probe_benchmark_iterations": _effective_materialized_probe_benchmark_iterations(config),
        "materialized_probe_benchmark_warmup_iterations": _effective_materialized_probe_benchmark_warmup_iterations(
            config
        ),
        "materialized_probe_max_new_tokens": _effective_materialized_probe_max_new_tokens(config),
        "width_materialization_policy": config.width_materialization_policy,
        "width_group_search_mode": config.search_space.width_group_search_mode,
        "width_recipe_bundle_catalog_summary": _width_recipe_bundle_catalog_summary(config.search_space),
        "estimated_search_space_size": _search_space_size(config.search_space),
        "search_space_efficiency_strict": config.search_space_efficiency_strict,
        "search_space_efficiency_duplicate_pruned_rate_warning": (
            config.search_space_efficiency_duplicate_pruned_rate_warning
        ),
        "search_space_efficiency_min_capacity_multiplier": (
            config.search_space_efficiency_min_capacity_multiplier
        ),
        "search_space_efficiency_preflight_summary": _search_space_preflight_efficiency_summary(config),
        "width_group_discovery_cache_mode": config.width_group_discovery_cache_mode,
        "width_group_discovery_order": list(config.width_group_discovery_order),
        "width_group_discovery_cache_dir": config.width_group_discovery_cache_dir or "",
        "width_group_discovery_metadata": dict(config.width_group_discovery_metadata),
        "allow_width_dense_fallback": config.allow_width_dense_fallback,
        "uniform_attention_width_pruning_enabled": config.uniform_attention_width_pruning_enabled,
        "uniform_attention_heads_removed_per_layer": list(config.uniform_attention_heads_removed_per_layer),
        "layer_local_attention_width_pruning_enabled": config.layer_local_attention_width_pruning_enabled,
        "kd_mode": config.kd_mode,
        "kd_epochs": config.kd_epochs,
        "kd_optimizer": config.kd_optimizer,
        "kd_device_strategy": config.kd_device_strategy,
        "kd_teacher_device": config.kd_teacher_device or "",
        "kd_student_device": config.kd_student_device or "",
        "kd_mlflow_log_interval": config.kd_mlflow_log_interval,
        "search_gpu_devices": list(config.search_gpu_devices),
        "search_parallelism": config.search_parallelism,
        "search_workers_per_gpu": config.search_workers_per_gpu,
        "search_worker_gpu_assignments": list(_search_worker_gpu_assignments(config, config.trial_count)),
        "search_worker_gpu_density": _search_worker_gpu_density(
            _search_worker_gpu_assignments(config, config.trial_count)
        ),
        "baseline_gpu_devices": list(config.baseline_gpu_devices),
        "baseline_max_parallelism": config.baseline_max_parallelism,
        "baseline_enabled": config.baseline_enabled,
        "local_files_only": config.local_files_only,
        "skip_baseline_benchmark": config.skip_baseline_benchmark,
        "baseline_reuse_source_job": config.baseline_reuse_source_job or "",
        "baseline_reuse_source_dir": str(config.baseline_reuse_source_dir or ""),
        "baseline_reuse_mismatch_policy": config.baseline_reuse_mismatch_policy,
        "benchmark_iterations": config.benchmark_iterations,
        "benchmark_max_new_tokens": config.benchmark_max_new_tokens,
        "benchmark_torch_dtype": config.benchmark_torch_dtype,
        "benchmark_data_sharding_mode": config.benchmark_data_sharding_mode,
        "benchmark_isolation_mode": _parse_benchmark_isolation_mode(config.benchmark_isolation_mode),
        "benchmark_isolation_interval_trials": config.benchmark_isolation_interval_trials,
        "benchmark_isolation_sample_rate": config.benchmark_isolation_sample_rate,
        "save_baseline_artifact": config.save_baseline_artifact,
        "search_benchmark_iterations": _effective_search_benchmark_iterations(config),
        "search_benchmark_warmup_iterations": _effective_search_benchmark_warmup_iterations(config),
        "search_benchmark_max_new_tokens": _effective_search_benchmark_max_new_tokens(config),
        "benchmark_gpu_devices": list(config.benchmark_gpu_devices),
        "benchmark_max_parallelism": config.benchmark_max_parallelism,
        "finalist_materialization_parallelism": config.finalist_materialization_parallelism,
        "kd_gpu_devices": list(config.kd_gpu_devices),
        "tinybenchmarks_tasks": list(config.tinybenchmarks_tasks),
        "tinybenchmarks_limit": config.tinybenchmarks_limit,
        "tinybenchmarks_generation_max_tokens": config.tinybenchmarks_generation_max_tokens,
        "checkpoint_materialization_enabled": config.checkpoint_materialization_enabled,
        "checkpoint_interval_trials": config.checkpoint_interval_trials,
        "checkpoint_interval_seconds": config.checkpoint_interval_seconds,
        "checkpoint_top_k": config.checkpoint_top_k,
        "checkpoint_retention_limit": config.checkpoint_retention_limit,
        "checkpoint_selection_mode": config.checkpoint_selection_mode,
        "fail_hard_on_candidate_failures": config.fail_hard_on_candidate_failures,
        "adaptive_reject_learning_enabled": config.adaptive_reject_learning_enabled,
        "adaptive_reject_pruning_enabled": config.adaptive_reject_pruning_enabled,
        "adaptive_reject_min_samples": config.adaptive_reject_min_samples,
        "adaptive_reject_confidence_threshold": config.adaptive_reject_confidence_threshold,
        "adaptive_reject_max_bias_multiplier": config.adaptive_reject_max_bias_multiplier,
        "adaptive_search_weights_enabled": config.adaptive_search_weights_enabled,
        "adaptive_search_weight_min_samples": config.adaptive_search_weight_min_samples,
        "adaptive_search_weight_reward_weight": config.adaptive_search_weight_reward_weight,
        "adaptive_search_weight_reject_weight": config.adaptive_search_weight_reject_weight,
        "adaptive_search_weight_exploration_weight": config.adaptive_search_weight_exploration_weight,
        "adaptive_search_weight_coverage_weight": config.adaptive_search_weight_coverage_weight,
        "adaptive_search_weight_min_weight": config.adaptive_search_weight_min_weight,
        "adaptive_search_weight_max_weight": config.adaptive_search_weight_max_weight,
        "adaptive_search_weight_hard_pruning_enabled": config.adaptive_search_weight_hard_pruning_enabled,
        "adaptive_search_weight_hard_prune_min_samples": config.adaptive_search_weight_hard_prune_min_samples,
        "adaptive_search_weight_hard_prune_reject_rate": config.adaptive_search_weight_hard_prune_reject_rate,
        "adaptive_search_weight_dimensions": list(config.adaptive_search_weight_dimensions),
    }


def _trial_kd_timing(metrics: Mapping[str, float]) -> dict[str, float]:
    timing: dict[str, float] = {}
    for key in ("kd.started_at", "kd.finished_at", "kd.wall_clock_seconds"):
        if key in metrics:
            timing[key] = float(metrics[key])
    return timing


def _generation_latency_summary(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    return _generation_latency_rows(report)


def _generation_memory_rows(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    max_tokens = _generation_max_tokens(report)
    default_iterations = _generation_benchmark_iterations(report)
    default_warmup_iterations = _generation_benchmark_warmup_iterations(report)
    rows: list[dict[str, object]] = []
    baseline_iterations = _optional_int(report.baseline_metrics.get("baseline.benchmark_iterations")) or default_iterations
    baseline_warmup_iterations = _first_optional_int(
        report.baseline_metrics.get("baseline.benchmark_warmup_iterations"),
        default_warmup_iterations,
    )
    for scope, metric_key in (
        ("allocator_current", "baseline.gpu_memory_allocated_mb"),
        ("generation_allocator_peak_after_reset", "baseline.gpu_memory_peak_mb"),
        ("model_loaded_allocator_current", "baseline.gpu_memory_model_loaded_mb"),
        ("model_load_allocator_delta", "baseline.gpu_memory_model_load_delta_mb"),
        ("generation_allocator_peak_delta", "baseline.gpu_memory_generation_peak_delta_mb"),
        ("allocator_reserved", "baseline.gpu_memory_reserved_mb"),
    ):
        memory_mb = _optional_float(report.baseline_metrics.get(metric_key))
        if memory_mb is not None:
            rows.append(
                _generation_memory_row(
                    latency_source="baseline",
                    memory_scope=scope,
                    memory_megabytes=memory_mb,
                    max_tokens=max_tokens,
                    benchmark_iterations=baseline_iterations,
                    benchmark_warmup_iterations=baseline_warmup_iterations,
                )
            )
    for trial in report.trials:
        deployment_iterations = _optional_int(trial.metrics.get("benchmark.iterations")) or default_iterations
        deployment_warmup_iterations = _first_optional_int(
            trial.metrics.get("benchmark.warmup_iterations"),
            default_warmup_iterations,
        )
        for scope, metric_key in (
            ("allocator_current", "deployment.gpu_memory_allocated_mb"),
            ("generation_allocator_peak_after_reset", "deployment.gpu_memory_peak_mb"),
            ("model_loaded_allocator_current", "deployment.gpu_memory_model_loaded_mb"),
            ("model_load_allocator_delta", "deployment.gpu_memory_model_load_delta_mb"),
            ("generation_allocator_peak_delta", "deployment.gpu_memory_generation_peak_delta_mb"),
            ("allocator_reserved", "deployment.gpu_memory_reserved_mb"),
        ):
            memory_mb = _optional_float(trial.metrics.get(metric_key))
            if memory_mb is not None:
                rows.append(
                    _generation_memory_row(
                        latency_source="deployment",
                        memory_scope=scope,
                        memory_megabytes=memory_mb,
                        max_tokens=max_tokens,
                        benchmark_iterations=deployment_iterations,
                        benchmark_warmup_iterations=deployment_warmup_iterations,
                        trial=trial,
                    )
                )
    return rows


def _generation_memory_row(
    *,
    latency_source: str,
    memory_scope: str,
    memory_megabytes: float,
    max_tokens: int | None,
    benchmark_iterations: int | None,
    benchmark_warmup_iterations: int | None,
    trial: QwenMultiObjectiveTrialResult | None = None,
) -> dict[str, object]:
    return {
        "latency_source": latency_source,
        "memory_scope": memory_scope,
        "memory_megabytes": memory_megabytes,
        "max_tokens": max_tokens,
        "benchmark_iterations": benchmark_iterations,
        "benchmark_warmup_iterations": benchmark_warmup_iterations,
        "trial_number": trial.trial_number if trial else None,
        "candidate_id": trial.candidate_id if trial else "",
        "finalist_candidate": bool(trial.finalist_candidate) if trial else False,
        "calibration_candidate": bool(trial and "deployment.latency_p95_seconds" in trial.metrics),
    }


def _generation_latency_rows(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    max_tokens = _generation_max_tokens(report)
    search_max_tokens = _search_generation_max_tokens(report)
    default_iterations = _generation_benchmark_iterations(report)
    default_search_iterations = _search_generation_benchmark_iterations(report) or default_iterations
    default_warmup_iterations = _generation_benchmark_warmup_iterations(report)
    default_search_warmup_iterations = _search_generation_benchmark_warmup_iterations(report)
    rows: list[dict[str, object]] = []
    baseline_iterations = _optional_int(report.baseline_metrics.get("baseline.benchmark_iterations")) or default_iterations
    baseline_warmup_iterations = _first_optional_int(
        report.baseline_metrics.get("baseline.benchmark_warmup_iterations"),
        default_warmup_iterations,
    )
    for quantile, metric_key in (("0.50", "baseline.latency_p50_seconds"), ("0.95", "baseline.latency_p95_seconds")):
        latency = _optional_float(report.baseline_metrics.get(metric_key))
        if latency is not None:
            rows.append(
                _generation_latency_row(
                    latency_source="baseline",
                    quantile=quantile,
                    latency_seconds=latency,
                    max_tokens=max_tokens,
                    benchmark_iterations=baseline_iterations,
                    benchmark_warmup_iterations=baseline_warmup_iterations,
                    tokens_per_second=_optional_float(report.baseline_metrics.get("baseline.tokens_per_second")),
                    latency_semantics=_benchmark_contract_latency_semantics(report.baseline_benchmark_contract),
                )
            )
    for trial in report.trials:
        search_iterations = _optional_int(trial.metrics.get("search.benchmark_iterations")) or default_search_iterations
        search_warmup_iterations = _first_optional_int(
            trial.metrics.get("search.benchmark_warmup_iterations"),
            default_search_warmup_iterations,
        )
        for quantile, metric_key in (("0.50", "search.latency_p50_seconds"), ("0.95", "search.latency_p95_seconds")):
            latency = _optional_float(trial.metrics.get(metric_key))
            if latency is not None:
                rows.append(
                    _generation_latency_row(
                        latency_source="search",
                        quantile=quantile,
                        latency_seconds=latency,
                        max_tokens=search_max_tokens,
                        benchmark_iterations=search_iterations,
                        benchmark_warmup_iterations=search_warmup_iterations,
                        generated_tokens=_optional_int(trial.metrics.get("search.generated_tokens")),
                        tokens_per_second=_optional_float(trial.metrics.get("search.tokens_per_second")),
                        latency_semantics=_trial_search_latency_semantics(trial),
                        trial=trial,
                    )
                )
        probe_iterations = _optional_int(trial.metrics.get("materialized_probe.benchmark_iterations"))
        probe_warmup_iterations = _optional_int(trial.metrics.get("materialized_probe.benchmark_warmup_iterations"))
        probe_max_tokens = _optional_int(trial.metrics.get("materialized_probe.max_new_tokens"))
        for quantile, metric_key in (
            ("0.50", "materialized_probe.latency_p50_seconds"),
            ("0.95", "materialized_probe.latency_p95_seconds"),
        ):
            latency = _optional_float(trial.metrics.get(metric_key))
            if latency is not None:
                rows.append(
                    _generation_latency_row(
                        latency_source="materialized_probe",
                        quantile=quantile,
                        latency_seconds=latency,
                        max_tokens=probe_max_tokens or search_max_tokens,
                        benchmark_iterations=probe_iterations or default_search_iterations,
                        benchmark_warmup_iterations=probe_warmup_iterations or default_search_warmup_iterations,
                        generated_tokens=_optional_int(trial.metrics.get("materialized_probe.generated_tokens")),
                        tokens_per_second=_optional_float(trial.metrics.get("materialized_probe.tokens_per_second")),
                        latency_semantics=_latency_semantics_for_prompt_batch_size(
                            int(trial.metrics.get("materialized_probe.prompt_batch_size", 1.0) or 1)
                        ),
                        trial=trial,
                    )
                )
        deployment_iterations = _optional_int(trial.metrics.get("benchmark.iterations")) or default_iterations
        deployment_warmup_iterations = _first_optional_int(
            trial.metrics.get("benchmark.warmup_iterations"),
            default_warmup_iterations,
        )
        for quantile, metric_key in (("0.50", "deployment.latency_p50_seconds"), ("0.95", "deployment.latency_p95_seconds")):
            latency = _optional_float(trial.metrics.get(metric_key))
            if latency is not None:
                rows.append(
                    _generation_latency_row(
                        latency_source="deployment",
                        quantile=quantile,
                        latency_seconds=latency,
                        max_tokens=max_tokens,
                        benchmark_iterations=deployment_iterations,
                        benchmark_warmup_iterations=deployment_warmup_iterations,
                        generated_tokens=_optional_int(
                            trial.metrics.get("deployment.generated_tokens", trial.metrics.get("benchmark.generated_tokens"))
                        ),
                        tokens_per_second=_optional_float(
                            trial.metrics.get("deployment.tokens_per_second", trial.metrics.get("benchmark.tokens_per_second"))
                        ),
                        latency_semantics=_benchmark_contract_latency_semantics(trial.benchmark_contract),
                        trial=trial,
                    )
                )
    return rows


def _generation_latency_row(
    *,
    latency_source: str,
    quantile: str,
    latency_seconds: float,
    max_tokens: int | None,
    benchmark_iterations: int | None,
    benchmark_warmup_iterations: int | None,
    tokens_per_second: float | None,
    latency_semantics: str = "generation_complete",
    generated_tokens: int | None = None,
    trial: QwenMultiObjectiveTrialResult | None = None,
) -> dict[str, object]:
    return {
        "latency_semantics": latency_semantics,
        "latency_source": latency_source,
        "quantile": quantile,
        "generation_latency_seconds": latency_seconds,
        "max_tokens": max_tokens,
        "benchmark_iterations": benchmark_iterations,
        "benchmark_warmup_iterations": benchmark_warmup_iterations,
        "generated_tokens": generated_tokens,
        "tokens_per_second": tokens_per_second,
        "trial_number": trial.trial_number if trial else None,
        "candidate_id": trial.candidate_id if trial else "",
        "finalist_candidate": bool(trial.finalist_candidate) if trial else False,
        "calibration_candidate": bool(trial and "deployment.latency_p95_seconds" in trial.metrics),
    }


def _benchmark_contract_latency_semantics(contract: Mapping[str, object]) -> str:
    return str(contract.get("latency_semantics", "") or "generation_complete")


def _trial_search_latency_semantics(trial: QwenMultiObjectiveTrialResult) -> str:
    if trial.search_latency_semantics:
        return trial.search_latency_semantics
    prompt_batch_size = _optional_int(trial.metrics.get("search.prompt_batch_size"))
    if prompt_batch_size is not None:
        return _latency_semantics_for_prompt_batch_size(prompt_batch_size)
    return "generation_complete"


def _trial_deployment_latency_semantics(trial: QwenMultiObjectiveTrialResult) -> str:
    if (
        _optional_float(trial.metrics.get("deployment.latency_p95_seconds")) is None
        and _optional_float(trial.metrics.get("benchmark.latency_p95_seconds")) is None
    ):
        return _trial_search_latency_semantics(trial)
    contract_semantics = str(trial.benchmark_contract.get("latency_semantics", "") or "")
    if contract_semantics:
        return contract_semantics
    prompt_batch_size = _optional_int(
        trial.metrics.get("deployment.prompt_batch_size", trial.metrics.get("benchmark.prompt_batch_size"))
    )
    if prompt_batch_size is not None:
        return _latency_semantics_for_prompt_batch_size(prompt_batch_size)
    return "generation_complete"


def _latency_semantics_for_prompt_batch_size(prompt_batch_size: int) -> str:
    return "per_prompt_generation_complete" if int(prompt_batch_size) <= 1 else "per_microbatch_generation_complete"


def _generation_max_tokens(report: QwenMultiObjectiveReport) -> int | None:
    return _optional_int(report.run_parameters.get("benchmark_max_new_tokens"))


def _generation_benchmark_iterations(report: QwenMultiObjectiveReport) -> int | None:
    return _optional_int(report.run_parameters.get("benchmark_iterations"))


def _generation_benchmark_warmup_iterations(report: QwenMultiObjectiveReport) -> int | None:
    configured = _optional_int(report.run_parameters.get("benchmark_warmup_iterations"))
    if configured is not None:
        return configured
    return int(QwenCandidateBenchmarkConfig.__dataclass_fields__["warmup_iterations"].default)


def _search_generation_max_tokens(report: QwenMultiObjectiveReport) -> int | None:
    return _optional_int(report.run_parameters.get("search_benchmark_max_new_tokens")) or _generation_max_tokens(report)


def _search_generation_benchmark_iterations(report: QwenMultiObjectiveReport) -> int | None:
    return _optional_int(report.run_parameters.get("search_benchmark_iterations")) or _generation_benchmark_iterations(report)


def _search_generation_benchmark_warmup_iterations(report: QwenMultiObjectiveReport) -> int | None:
    configured = _optional_int(report.run_parameters.get("search_benchmark_warmup_iterations"))
    if configured is not None:
        return configured
    return _generation_benchmark_warmup_iterations(report)


def _optional_int(value: object) -> int | None:
    parsed = _optional_float(value)
    if parsed is None:
        return None
    return int(parsed)


def _first_optional_int(*values: object) -> int | None:
    for value in values:
        parsed = _optional_int(value)
        if parsed is not None:
            return parsed
    return None


def _kd_timing_summary(trials: Sequence[QwenMultiObjectiveTrialResult]) -> dict[str, float]:
    materialized_finalists = [trial for trial in trials if trial.materialized and trial.finalist_candidate]
    timed = [trial for trial in materialized_finalists if "kd.wall_clock_seconds" in trial.metrics]
    wall_times = [float(trial.metrics["kd.wall_clock_seconds"]) for trial in timed]
    starts = [float(trial.metrics["kd.started_at"]) for trial in timed if "kd.started_at" in trial.metrics]
    finishes = [float(trial.metrics["kd.finished_at"]) for trial in timed if "kd.finished_at" in trial.metrics]
    total = sum(wall_times)
    return {
        "materialized_finalist_count": float(len(materialized_finalists)),
        "timed_finalist_count": float(len(timed)),
        "wall_clock_total_seconds": round(total, 6),
        "wall_clock_mean_seconds": round(total / len(wall_times), 6) if wall_times else 0.0,
        "wall_clock_max_seconds": round(max(wall_times), 6) if wall_times else 0.0,
        "earliest_started_at": round(min(starts), 6) if starts else 0.0,
        "latest_finished_at": round(max(finishes), 6) if finishes else 0.0,
    }


def _write_width_recipe_bundle_catalog_artifact(output_dir: Path, report: QwenMultiObjectiveReport) -> None:
    summary = dict(report.width_search_parameters.get("width_recipe_bundle_catalog_summary", {}) or {})
    if not summary.get("enabled"):
        return
    bundles: dict[str, dict[str, object]] = {}
    for trial in report.trials:
        bundle_id = str(trial.params.get("width_recipe_bundle_id", "") or "")
        if not bundle_id or bundle_id in bundles:
            continue
        bundles[bundle_id] = {
            "recipe_id": bundle_id,
            "trait_key": str(trial.params.get("width_recipe_trait_key", "")),
            "context": str(trial.params.get("width_recipe_context", "")),
            "target_family": str(trial.params.get("width_recipe_target_family", "")),
            "layer_bucket": str(trial.params.get("width_recipe_layer_bucket", "")),
            "attention_mode": str(trial.params.get("width_recipe_attention_mode", "")),
            "score_bucket": str(trial.params.get("width_recipe_score_bucket", "")),
            "affected_channel_bucket": str(trial.params.get("width_recipe_affected_channel_bucket", "")),
            "width_group_choice_ids": list(trial.params.get("width_group_choice_ids", ()) or ()),
            "width_group_ids": list(trial.params.get("width_group_ids", ()) or ()),
            "width_group_slot_count": _optional_int(trial.params.get("width_group_slot_count")),
            "width_budget_realized_affected_channels": _optional_int(
                trial.params.get("width_budget_realized_affected_channels")
            ),
            "sampled_trial_numbers": [
                int(sample.trial_number)
                for sample in report.trials
                if str(sample.params.get("width_recipe_bundle_id", "") or "") == bundle_id
            ],
        }
    payload = {
        "schema_version": "qwen-width-recipe-bundle-catalog-v1",
        "summary": summary,
        "note": "Contains the deterministic prefiltered catalog plus sampled bundle details observed during this run.",
        "bundles": [dict(bundle) for bundle in report.width_recipe_bundle_catalog],
        "sampled_bundles": list(bundles.values()),
    }
    (output_dir / "qwen-width-recipe-bundle-catalog.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_reports(output_dir: Path, report: QwenMultiObjectiveReport, pareto_front: Sequence[object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not report.exit_decision:
        report = replace(report, exit_decision=_optimizer_exit_decision(report).to_dict())
    payload = report.to_dict()
    (output_dir / "qwen-multi-objective-report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "qwen-pareto-front.json").write_text(
        json.dumps([point.__dict__ for point in pareto_front], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_width_recipe_bundle_catalog_artifact(output_dir, report)
    equivalence_by_trial = {
        int(row["trial_number"]): dict(row) for row in _benchmark_equivalence_summary(report).get("candidates", ())
    }
    with (output_dir / "qwen-multi-objective-trials.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "trial_number",
                "candidate_id",
                "state",
                "pareto_candidate",
                "materialization_policy",
                "per_trial_deployment_benchmark_mode",
                "per_trial_deployment_benchmark_deferred",
                "per_trial_deployment_benchmark_completed",
                "per_trial_deployment_benchmark_failed",
                "per_trial_deployment_benchmark_skipped",
                "per_trial_optimizer_latency_source",
                "per_trial_materialized_probe_ran",
                "per_trial_materialized_probe_completed",
                "per_trial_materialized_probe_failed",
                "finalist_candidate",
                "benchmark_gpu_device",
                "benchmark_started_at",
                "benchmark_finished_at",
                "benchmark_isolation_mode",
                "benchmark_isolation_applied",
                "benchmark_isolation_interval_trials",
                "benchmark_isolation_sample_rate",
                "pareto_finalist_retained",
                "pareto_finalist_skipped",
                "extra_quality_finalist",
                "finalist_selection_mode",
                "finalist_selection_reason",
                "materialized",
                "benchmark_score",
                "latency_p95_seconds",
                "objective_priority_mode",
                "objective_quality_score",
                "objective_latency_score",
                "objective_quality_retention",
                "objective_quality_saturated",
                "depth_layers",
                "width_keep_ratio",
                "width_keep_ratio_source",
                "width_keep_ratio_target_family",
                "width_prune_ratio_requested",
                "width_group_search_mode",
                "width_recipe_bundle_id",
                "width_recipe_trait_key",
                "width_recipe_context",
                "width_recipe_target_family",
                "width_recipe_layer_bucket",
                "width_recipe_attention_mode",
                "width_recipe_score_bucket",
                "width_recipe_affected_channel_bucket",
                "width_group_slot_count",
                "width_budget_target_affected_channels",
                "width_budget_target_group_count",
                "width_budget_realized_group_count",
                "width_budget_realized_affected_channels",
                "width_budget_group_count_cap",
                "width_budget_cap_applied",
                "width_group_scores",
                "width_group_score_ranks",
                "search_wall_clock_seconds",
                "kd_started_at",
                "kd_finished_at",
                "kd_wall_clock_seconds",
                "latency_semantics",
                "generation_max_tokens",
                "generation_benchmark_iterations",
                "generation_benchmark_warmup_iterations",
                "search_generation_max_tokens",
                "search_generation_benchmark_iterations",
                "search_generation_benchmark_warmup_iterations",
                "deployment_generation_max_tokens",
                "deployment_generation_benchmark_iterations",
                "deployment_generation_benchmark_warmup_iterations",
                "search_latency_p95_seconds",
                "materialized_probe_latency_p50_seconds",
                "materialized_probe_latency_p95_seconds",
                "materialized_probe_tokens_per_second",
                "materialized_probe_generation_max_tokens",
                "materialized_probe_generation_benchmark_iterations",
                "materialized_probe_generation_benchmark_warmup_iterations",
                "deployment_latency_p50_seconds",
                "deployment_latency_p95_seconds",
                "deployment_tokens_per_second",
                "deployment_gpu_memory_peak_mb",
                "deployment_gpu_memory_model_loaded_mb",
                "deployment_gpu_memory_model_load_delta_mb",
                "deployment_gpu_memory_generation_peak_delta_mb",
                "deployment_gpu_memory_reserved_mb",
                "deployment_load_time_seconds",
                "benchmark_contract_prompt_hash",
                "benchmark_contract_resolved_torch_dtype",
                "benchmark_equivalent",
                "benchmark_equivalence_reason",
                "width_materialization",
                "latency_claim_ready",
                "width_surgery_group_count",
                "checkpoint_materialized",
                "checkpoint_rank",
                "deployment_latency_p95_delta_seconds",
                "deployment_latency_p95_delta_percent",
                "latency_calibration_error_seconds",
                "latency_calibration_error_percent",
                "tinybenchmarks_composite_score_delta",
                "artifact_uri",
                "failure_modes",
                "failure_classification",
                "failure_category",
            ),
        )
        writer.writeheader()
        for trial in report.trials:
            contract = dict(trial.benchmark_contract)
            equivalence = equivalence_by_trial.get(trial.trial_number, {})
            trial_benchmark_isolation_mode = _parse_benchmark_isolation_mode(trial.benchmark_isolation_mode)
            writer.writerow(
                {
                    "trial_number": trial.trial_number,
                    "candidate_id": trial.candidate_id,
                    "state": trial.state,
                    "pareto_candidate": trial.pareto_candidate,
                    "materialization_policy": trial.materialization_policy,
                    "per_trial_deployment_benchmark_mode": report.per_trial_deployment_benchmark_mode,
                    "per_trial_deployment_benchmark_deferred": trial.metrics.get(
                        "per_trial.deployment_benchmark.deferred", ""
                    ),
                    "per_trial_deployment_benchmark_completed": trial.metrics.get(
                        "per_trial.deployment_benchmark.completed", ""
                    ),
                    "per_trial_deployment_benchmark_failed": trial.metrics.get(
                        "per_trial.deployment_benchmark.failed", ""
                    ),
                    "per_trial_deployment_benchmark_skipped": trial.metrics.get(
                        "per_trial.deployment_benchmark.skipped", ""
                    ),
                    "per_trial_optimizer_latency_source": report.per_trial_optimizer_latency_source,
                    "per_trial_materialized_probe_ran": trial.metrics.get("per_trial.materialized_probe.ran", ""),
                    "per_trial_materialized_probe_completed": trial.metrics.get(
                        "per_trial.materialized_probe.completed", ""
                    ),
                    "per_trial_materialized_probe_failed": trial.metrics.get(
                        "per_trial.materialized_probe.failed", ""
                    ),
                    "finalist_candidate": trial.finalist_candidate,
                    "benchmark_gpu_device": trial.benchmark_gpu_device or "",
                    "benchmark_started_at": trial.benchmark_started_at or "",
                    "benchmark_finished_at": trial.benchmark_finished_at or "",
                    "benchmark_isolation_mode": trial_benchmark_isolation_mode,
                    "benchmark_isolation_applied": trial.benchmark_isolation_applied,
                    "benchmark_isolation_interval_trials": trial.metrics.get(
                        "benchmark.isolation.interval_trials", ""
                    ),
                    "benchmark_isolation_sample_rate": trial.metrics.get("benchmark.isolation.sample_rate", ""),
                    "pareto_finalist_retained": trial.pareto_finalist_retained,
                    "pareto_finalist_skipped": trial.pareto_finalist_skipped,
                    "extra_quality_finalist": trial.extra_quality_finalist,
                    "finalist_selection_mode": trial.finalist_selection_mode,
                    "finalist_selection_reason": trial.finalist_selection_reason,
                    "materialized": trial.materialized,
                    "benchmark_score": trial.benchmark_score,
                    "latency_p95_seconds": trial.latency_p95_seconds,
                    "objective_priority_mode": trial.objective_priority_mode,
                    "objective_quality_score": _csv_optional_value(trial.objective_quality_score),
                    "objective_latency_score": _csv_optional_value(trial.objective_latency_score),
                    "objective_quality_retention": _csv_optional_value(trial.objective_quality_retention),
                    "objective_quality_saturated": trial.objective_quality_saturated,
                    "depth_layers": ",".join(str(index) for index in _depth_layers_from_params(trial.params)),
                    "width_keep_ratio": trial.params.get("width_keep_ratio", ""),
                    "width_keep_ratio_source": trial.params.get("width_keep_ratio_source", ""),
                    "width_keep_ratio_target_family": trial.params.get("width_keep_ratio_target_family", ""),
                    "width_prune_ratio_requested": trial.params.get("width_prune_ratio_requested", ""),
                    "width_group_search_mode": trial.params.get("width_group_search_mode", ""),
                    "width_recipe_bundle_id": trial.params.get("width_recipe_bundle_id", ""),
                    "width_recipe_trait_key": trial.params.get("width_recipe_trait_key", ""),
                    "width_recipe_context": trial.params.get("width_recipe_context", ""),
                    "width_recipe_target_family": trial.params.get("width_recipe_target_family", ""),
                    "width_recipe_layer_bucket": trial.params.get("width_recipe_layer_bucket", ""),
                    "width_recipe_attention_mode": trial.params.get("width_recipe_attention_mode", ""),
                    "width_recipe_score_bucket": trial.params.get("width_recipe_score_bucket", ""),
                    "width_recipe_affected_channel_bucket": trial.params.get("width_recipe_affected_channel_bucket", ""),
                    "width_group_slot_count": trial.params.get("width_group_slot_count", ""),
                    "width_budget_target_affected_channels": trial.params.get("width_budget_target_affected_channels", ""),
                    "width_budget_target_group_count": trial.params.get("width_budget_target_group_count", ""),
                    "width_budget_realized_group_count": trial.params.get("width_budget_realized_group_count", ""),
                    "width_budget_realized_affected_channels": trial.params.get("width_budget_realized_affected_channels", ""),
                    "width_budget_group_count_cap": trial.params.get("width_budget_group_count_cap", ""),
                    "width_budget_cap_applied": trial.params.get("width_budget_cap_applied", ""),
                    "width_group_scores": ",".join(str(score) for score in trial.params.get("width_group_scores", ())),
                    "width_group_score_ranks": ",".join(
                        str(rank) for rank in trial.params.get("width_group_score_ranks", ())
                    ),
                    "search_wall_clock_seconds": trial.metrics.get("search.wall_clock_seconds", ""),
                    "kd_started_at": trial.metrics.get("kd.started_at", ""),
                    "kd_finished_at": trial.metrics.get("kd.finished_at", ""),
                    "kd_wall_clock_seconds": trial.metrics.get("kd.wall_clock_seconds", ""),
                    "latency_semantics": _trial_deployment_latency_semantics(trial),
                    "generation_max_tokens": _generation_max_tokens(report) or "",
                    "generation_benchmark_iterations": _generation_benchmark_iterations(report) or "",
                    "generation_benchmark_warmup_iterations": _csv_optional_value(
                        _generation_benchmark_warmup_iterations(report)
                    ),
                    "search_generation_max_tokens": _search_generation_max_tokens(report) or "",
                    "search_generation_benchmark_iterations": _search_generation_benchmark_iterations(report) or "",
                    "search_generation_benchmark_warmup_iterations": _csv_optional_value(
                        _search_generation_benchmark_warmup_iterations(report)
                    ),
                    "deployment_generation_max_tokens": _generation_max_tokens(report) or "",
                    "deployment_generation_benchmark_iterations": _generation_benchmark_iterations(report) or "",
                    "deployment_generation_benchmark_warmup_iterations": _csv_optional_value(
                        _generation_benchmark_warmup_iterations(report)
                    ),
                    "search_latency_p95_seconds": trial.metrics.get("search.latency_p95_seconds", ""),
                    "materialized_probe_latency_p50_seconds": trial.metrics.get(
                        "materialized_probe.latency_p50_seconds", ""
                    ),
                    "materialized_probe_latency_p95_seconds": trial.metrics.get(
                        "materialized_probe.latency_p95_seconds", ""
                    ),
                    "materialized_probe_tokens_per_second": trial.metrics.get(
                        "materialized_probe.tokens_per_second", ""
                    ),
                    "materialized_probe_generation_max_tokens": trial.metrics.get(
                        "materialized_probe.max_new_tokens", ""
                    ),
                    "materialized_probe_generation_benchmark_iterations": trial.metrics.get(
                        "materialized_probe.benchmark_iterations", ""
                    ),
                    "materialized_probe_generation_benchmark_warmup_iterations": trial.metrics.get(
                        "materialized_probe.benchmark_warmup_iterations", ""
                    ),
                    "deployment_latency_p50_seconds": trial.metrics.get("deployment.latency_p50_seconds", ""),
                    "deployment_latency_p95_seconds": trial.metrics.get("deployment.latency_p95_seconds", ""),
                    "deployment_tokens_per_second": trial.metrics.get("deployment.tokens_per_second", ""),
                    "deployment_gpu_memory_peak_mb": trial.metrics.get("deployment.gpu_memory_peak_mb", ""),
                    "deployment_gpu_memory_model_loaded_mb": trial.metrics.get(
                        "deployment.gpu_memory_model_loaded_mb", ""
                    ),
                    "deployment_gpu_memory_model_load_delta_mb": trial.metrics.get(
                        "deployment.gpu_memory_model_load_delta_mb", ""
                    ),
                    "deployment_gpu_memory_generation_peak_delta_mb": trial.metrics.get(
                        "deployment.gpu_memory_generation_peak_delta_mb", ""
                    ),
                    "deployment_gpu_memory_reserved_mb": trial.metrics.get("deployment.gpu_memory_reserved_mb", ""),
                    "deployment_load_time_seconds": trial.metrics.get("deployment.load_time_seconds", ""),
                    "benchmark_contract_prompt_hash": contract.get("prompt_hash", ""),
                    "benchmark_contract_resolved_torch_dtype": contract.get("resolved_torch_dtype", ""),
                    "benchmark_equivalent": equivalence.get("equivalent", ""),
                    "benchmark_equivalence_reason": equivalence.get("reason", ""),
                    "width_materialization": _width_materialization_label(trial.metrics),
                    "latency_claim_ready": trial.metrics.get("materialization.latency_claim_ready", ""),
                    "width_surgery_group_count": trial.metrics.get("materialization.width_surgery_group_count", ""),
                    "checkpoint_materialized": trial.metrics.get("checkpoint.materialized", ""),
                    "checkpoint_rank": trial.metrics.get("checkpoint.rank", ""),
                    "deployment_latency_p95_delta_seconds": trial.metrics.get("deployment.latency_p95_delta_seconds", ""),
                    "deployment_latency_p95_delta_percent": trial.metrics.get("deployment.latency_p95_delta_percent", ""),
                    "latency_calibration_error_seconds": trial.metrics.get(
                        "latency.calibration.search_to_deployment_error_seconds", ""
                    ),
                    "latency_calibration_error_percent": trial.metrics.get(
                        "latency.calibration.search_to_deployment_error_percent", ""
                    ),
                    "tinybenchmarks_composite_score_delta": trial.metrics.get("tinybenchmarks.composite_score_delta", ""),
                    "artifact_uri": trial.artifact_uri or "",
                    "failure_modes": "|".join(trial.failure_modes),
                    "failure_classification": trial.failure_details.get("classification", ""),
                    "failure_category": trial.failure_details.get("category", ""),
                }
            )
    tradeoff_rows = [
        {
            "rank": index,
            "candidate_id": trial.candidate_id,
            "pareto_candidate": trial.pareto_candidate,
            "materialization_policy": trial.materialization_policy,
            "finalist_candidate": trial.finalist_candidate,
            "benchmark_gpu_device": trial.benchmark_gpu_device,
            "benchmark_started_at": trial.benchmark_started_at,
            "benchmark_finished_at": trial.benchmark_finished_at,
            "benchmark_isolation_mode": _parse_benchmark_isolation_mode(trial.benchmark_isolation_mode),
            "benchmark_isolation_applied": trial.benchmark_isolation_applied,
            "benchmark_isolation_interval_trials": trial.metrics.get("benchmark.isolation.interval_trials"),
            "benchmark_isolation_sample_rate": trial.metrics.get("benchmark.isolation.sample_rate"),
            "pareto_finalist_retained": trial.pareto_finalist_retained,
            "pareto_finalist_skipped": trial.pareto_finalist_skipped,
            "extra_quality_finalist": trial.extra_quality_finalist,
            "finalist_selection_mode": trial.finalist_selection_mode,
            "finalist_selection_reason": trial.finalist_selection_reason,
            "selection_mode": trial.finalist_selection_mode,
            "selection_reason": trial.finalist_selection_reason,
            "materialized": trial.materialized,
            "benchmark_score": trial.benchmark_score,
            "latency_p95_seconds": trial.latency_p95_seconds,
            "objective_priority_mode": trial.objective_priority_mode,
            "objective_quality_score": trial.objective_quality_score,
            "objective_latency_score": trial.objective_latency_score,
            "objective_quality_retention": trial.objective_quality_retention,
            "objective_quality_saturated": trial.objective_quality_saturated,
            "depth_layers": list(_depth_layers_from_params(trial.params)),
            "width_keep_ratio": trial.params.get("width_keep_ratio"),
            "width_keep_ratio_source": trial.params.get("width_keep_ratio_source"),
            "width_keep_ratio_target_family": trial.params.get("width_keep_ratio_target_family"),
            "width_keep_ratio_by_target": dict(trial.params.get("width_keep_ratio_by_target", {})),
            "width_prune_ratio_requested": trial.params.get("width_prune_ratio_requested"),
            "width_group_search_mode": trial.params.get("width_group_search_mode"),
            "width_recipe_bundle_id": trial.params.get("width_recipe_bundle_id"),
            "width_recipe_trait_key": trial.params.get("width_recipe_trait_key"),
            "width_recipe_context": trial.params.get("width_recipe_context"),
            "width_recipe_target_family": trial.params.get("width_recipe_target_family"),
            "width_recipe_layer_bucket": trial.params.get("width_recipe_layer_bucket"),
            "width_recipe_attention_mode": trial.params.get("width_recipe_attention_mode"),
            "width_recipe_score_bucket": trial.params.get("width_recipe_score_bucket"),
            "width_recipe_affected_channel_bucket": trial.params.get("width_recipe_affected_channel_bucket"),
            "width_group_slot_count": trial.params.get("width_group_slot_count"),
            "width_group_slots": _width_group_slots_payload(trial.params.get("width_group_slots", ())),
            "width_budget_target_affected_channels": trial.params.get("width_budget_target_affected_channels"),
            "width_budget_target_group_count": trial.params.get("width_budget_target_group_count"),
            "width_budget_realized_group_count": trial.params.get("width_budget_realized_group_count"),
            "width_budget_realized_affected_channels": trial.params.get("width_budget_realized_affected_channels"),
            "width_budget_group_count_cap": trial.params.get("width_budget_group_count_cap"),
            "width_budget_cap_applied": trial.params.get("width_budget_cap_applied"),
            "width_group_scores": list(trial.params.get("width_group_scores", ())),
            "width_group_score_ranks": list(trial.params.get("width_group_score_ranks", ())),
            "search_wall_clock_seconds": trial.metrics.get("search.wall_clock_seconds"),
            "kd_started_at": trial.metrics.get("kd.started_at"),
            "kd_finished_at": trial.metrics.get("kd.finished_at"),
            "kd_wall_clock_seconds": trial.metrics.get("kd.wall_clock_seconds"),
            "latency_semantics": _trial_deployment_latency_semantics(trial),
            "generation_max_tokens": _generation_max_tokens(report),
            "generation_benchmark_iterations": _generation_benchmark_iterations(report),
            "generation_benchmark_warmup_iterations": _generation_benchmark_warmup_iterations(report),
            "search_generation_max_tokens": _search_generation_max_tokens(report),
            "search_generation_benchmark_iterations": _search_generation_benchmark_iterations(report),
            "search_generation_benchmark_warmup_iterations": _search_generation_benchmark_warmup_iterations(report),
            "deployment_generation_max_tokens": _generation_max_tokens(report),
            "deployment_generation_benchmark_iterations": _generation_benchmark_iterations(report),
            "deployment_generation_benchmark_warmup_iterations": _generation_benchmark_warmup_iterations(report),
            "search_latency_p95_seconds": trial.metrics.get("search.latency_p95_seconds"),
            "deployment_latency_p50_seconds": trial.metrics.get("deployment.latency_p50_seconds"),
            "deployment_latency_p95_seconds": trial.metrics.get("deployment.latency_p95_seconds"),
            "deployment_tokens_per_second": trial.metrics.get("deployment.tokens_per_second"),
            "deployment_gpu_memory_peak_mb": trial.metrics.get("deployment.gpu_memory_peak_mb"),
            "deployment_load_time_seconds": trial.metrics.get("deployment.load_time_seconds"),
            "width_materialization": _width_materialization_label(trial.metrics),
            "latency_claim_ready": _latency_claim_ready_label(trial.metrics),
            "width_surgery_group_count": trial.metrics.get("materialization.width_surgery_group_count"),
            "checkpoint_materialized": trial.metrics.get("checkpoint.materialized"),
            "checkpoint_rank": trial.metrics.get("checkpoint.rank"),
            "checkpoint_completed_trial_count": trial.metrics.get("checkpoint.completed_trial_count"),
            "deployment_latency_p95_delta_seconds": trial.metrics.get("deployment.latency_p95_delta_seconds"),
            "deployment_latency_p95_delta_percent": trial.metrics.get("deployment.latency_p95_delta_percent"),
            "latency_calibration_error_seconds": trial.metrics.get(
                "latency.calibration.search_to_deployment_error_seconds"
            ),
            "latency_calibration_error_percent": trial.metrics.get(
                "latency.calibration.search_to_deployment_error_percent"
            ),
            "tinybenchmarks_composite_score_delta": trial.metrics.get("tinybenchmarks.composite_score_delta"),
            "quality_heldout_loss_delta_percent": trial.metrics.get("quality.heldout_loss_delta_percent"),
            "objective_latency_source": _objective_latency_source(trial.metrics),
            "artifact_uri": trial.artifact_uri,
            "failure_classification": trial.failure_details.get("classification"),
            "failure_category": trial.failure_details.get("category"),
        }
        for index, trial in enumerate(report.trials, start=1)
    ]
    (output_dir / "qwen-ranked-tradeoff-table.json").write_text(
        json.dumps(tradeoff_rows, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    tinybenchmarks_rows = [
        {
            "trial_number": trial.trial_number,
            "candidate_id": trial.candidate_id,
            "benchmark_score": trial.benchmark_score,
            "finalist_candidate": trial.finalist_candidate,
            "materialized": trial.materialized,
            "tinybenchmarks_metrics": {
                key: value for key, value in trial.metrics.items() if key.startswith("tinybenchmarks.")
            },
        }
        for trial in report.trials
    ]
    (output_dir / "qwen-tinybenchmarks-report.json").write_text(
        json.dumps(tinybenchmarks_rows, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    _write_convergence_artifacts(output_dir, report)
    _write_latency_calibration_artifacts(output_dir, report)
    _write_quality_calibration_artifacts(output_dir, report)
    _write_adaptive_reject_artifacts(output_dir, report)
    _write_adaptive_search_weight_artifacts(output_dir, report)
    (output_dir / "qwen-finalist-failure-details.json").write_text(
        json.dumps(_finalist_failure_details_artifact(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "qwen-finalist-summary.md").write_text(_markdown_report_summary(report), encoding="utf-8")
    (output_dir / "qwen-optimizer-metrics.prom").write_text(_prometheus_metrics(output_dir, report), encoding="utf-8")


CONVERGENCE_ROLLING_WINDOW = 50
CONVERGENCE_ARTIFACT_FILENAMES = (
    "qwen-search-convergence-report.json",
    "qwen-search-convergence-timeline.csv",
    "qwen-search-duplicate-rate-windows.csv",
    "qwen-finalist-tradeoff-summary.csv",
    "qwen-search-outcome-timeline.png",
    "qwen-search-outcome-density.png",
    "qwen-search-quality-discovery.png",
    "qwen-quality-latency-scatter.png",
    "qwen-throughput-quality-scatter.png",
    "qwen-kd-recovery-latency-scatter.png",
)
LATENCY_CALIBRATION_ARTIFACT_FILENAMES = (
    "qwen-latency-calibration-analysis.json",
    "qwen-latency-calibration-pairs.csv",
    "qwen-latency-calibration-proxy-vs-deployment.png",
)
QUALITY_CALIBRATION_ARTIFACT_FILENAMES = (
    "qwen-quality-calibration-analysis.json",
    "qwen-quality-calibration-summary.csv",
    "qwen-quality-calibration-pairs.csv",
)
ADAPTIVE_REJECT_ARTIFACT_FILENAMES = (
    "qwen-adaptive-reject-learning-summary.json",
    "qwen-adaptive-reject-distribution.csv",
)
ADAPTIVE_SEARCH_WEIGHT_ARTIFACT_FILENAMES = (
    "qwen-adaptive-search-weights-summary.json",
    "qwen-adaptive-search-weights.csv",
)


def _convergence_artifact_references() -> dict[str, str]:
    return {Path(name).stem: name for name in CONVERGENCE_ARTIFACT_FILENAMES}


def _convergence_artifact_paths(output_dir: Path) -> tuple[Path, ...]:
    return tuple(output_dir / name for name in CONVERGENCE_ARTIFACT_FILENAMES)


def _latency_calibration_artifact_references() -> dict[str, str]:
    return {Path(name).stem: name for name in LATENCY_CALIBRATION_ARTIFACT_FILENAMES}


def _latency_calibration_artifact_paths(output_dir: Path) -> tuple[Path, ...]:
    return tuple(output_dir / name for name in LATENCY_CALIBRATION_ARTIFACT_FILENAMES)


def _quality_calibration_artifact_references() -> dict[str, str]:
    return {Path(name).stem: name for name in QUALITY_CALIBRATION_ARTIFACT_FILENAMES}


def _quality_calibration_artifact_paths(output_dir: Path) -> tuple[Path, ...]:
    return tuple(output_dir / name for name in QUALITY_CALIBRATION_ARTIFACT_FILENAMES)


def _adaptive_reject_artifact_references() -> dict[str, str]:
    return {Path(name).stem: name for name in ADAPTIVE_REJECT_ARTIFACT_FILENAMES}


def _adaptive_reject_artifact_paths(output_dir: Path) -> tuple[Path, ...]:
    return tuple(output_dir / name for name in ADAPTIVE_REJECT_ARTIFACT_FILENAMES)


def _adaptive_search_weight_artifact_references() -> dict[str, str]:
    return {Path(name).stem: name for name in ADAPTIVE_SEARCH_WEIGHT_ARTIFACT_FILENAMES}


def _adaptive_search_weight_artifact_paths(output_dir: Path) -> tuple[Path, ...]:
    return tuple(output_dir / name for name in ADAPTIVE_SEARCH_WEIGHT_ARTIFACT_FILENAMES)


def _write_convergence_artifacts(output_dir: Path, report: QwenMultiObjectiveReport) -> None:
    timeline_rows = _convergence_timeline_rows(report)
    window_rows = _rolling_outcome_window_rows(timeline_rows, window_size=CONVERGENCE_ROLLING_WINDOW)
    finalist_rows = _finalist_tradeoff_rows(report)
    payload = {
        "schema_version": "qwen-search-convergence-report-v1",
        "rolling_window_trials": CONVERGENCE_ROLLING_WINDOW,
        "artifact_references": _convergence_artifact_references(),
        "summary": {
            "trial_count": report.trial_count,
            "completed_count": report.completed_count,
            "failed_count": report.failed_count,
            "pruned_count": report.pruned_count,
            "duplicate_candidate_count": report.duplicate_candidate_count,
            "duplicate_pruned_count": report.duplicate_pruned_count,
            "first_best_quality_trial": _first_best_quality_trial(timeline_rows),
            "last_best_quality_trial": _last_best_quality_trial(timeline_rows),
        },
        "timeline": timeline_rows,
        "rolling_windows": window_rows,
        "finalists": finalist_rows,
    }
    (output_dir / "qwen-search-convergence-report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_csv(output_dir / "qwen-search-convergence-timeline.csv", timeline_rows)
    _write_csv(output_dir / "qwen-search-duplicate-rate-windows.csv", window_rows)
    _write_csv(output_dir / "qwen-finalist-tradeoff-summary.csv", finalist_rows)
    _write_convergence_plots(output_dir, timeline_rows, window_rows, finalist_rows)


def _write_latency_calibration_artifacts(output_dir: Path, report: QwenMultiObjectiveReport) -> None:
    analysis = _latency_calibration_analysis(report)
    (output_dir / "qwen-latency-calibration-analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_csv(output_dir / "qwen-latency-calibration-pairs.csv", analysis["pairs"])
    _write_latency_calibration_plot(
        output_dir / "qwen-latency-calibration-proxy-vs-deployment.png",
        analysis["samples"],
    )


def _write_quality_calibration_artifacts(output_dir: Path, report: QwenMultiObjectiveReport) -> None:
    analysis = _quality_calibration_analysis(report)
    (output_dir / "qwen-quality-calibration-analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_csv(output_dir / "qwen-quality-calibration-summary.csv", (analysis["summary"],))
    _write_csv(output_dir / "qwen-quality-calibration-pairs.csv", analysis["pairs"])


def _write_adaptive_reject_artifacts(output_dir: Path, report: QwenMultiObjectiveReport) -> None:
    summary = _adaptive_reject_learning_summary(report)
    (output_dir / "qwen-adaptive-reject-learning-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_csv(output_dir / "qwen-adaptive-reject-distribution.csv", summary["distribution"])


def _write_adaptive_search_weight_artifacts(output_dir: Path, report: QwenMultiObjectiveReport) -> None:
    summary = _adaptive_search_weights_summary(report)
    (output_dir / "qwen-adaptive-search-weights-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_csv(output_dir / "qwen-adaptive-search-weights.csv", summary["distribution"])


def _adaptive_search_weights_summary(report: QwenMultiObjectiveReport) -> dict[str, object]:
    rows = _adaptive_search_weight_rows(report)
    action_counts: dict[str, int] = {}
    for row in rows:
        action = str(row["action"])
        action_counts[action] = action_counts.get(action, 0) + 1
    weights = [float(row["current_weight"]) for row in rows]
    return {
        "schema_version": "qwen-adaptive-search-weights-v1",
        "enabled": bool(report.adaptive_search_weights_enabled),
        "min_samples": int(report.adaptive_search_weight_min_samples),
        "reward_weight": float(report.adaptive_search_weight_reward_weight),
        "reject_weight": float(report.adaptive_search_weight_reject_weight),
        "exploration_weight": float(report.adaptive_search_weight_exploration_weight),
        "coverage_weight": float(report.adaptive_search_weight_coverage_weight),
        "min_weight": float(report.adaptive_search_weight_min_weight),
        "max_weight": float(report.adaptive_search_weight_max_weight),
        "hard_pruning_enabled": bool(report.adaptive_search_weight_hard_pruning_enabled),
        "hard_prune_min_samples": int(report.adaptive_search_weight_hard_prune_min_samples),
        "hard_prune_reject_rate": float(report.adaptive_search_weight_hard_prune_reject_rate),
        "dimensions": list(report.adaptive_search_weight_dimensions),
        "scope_identity": dict(report.adaptive_search_scope_identity),
        "observed_region_count": len(rows),
        "damped_region_count": action_counts.get("damp", 0),
        "boosted_region_count": action_counts.get("boost", 0),
        "exploration_region_count": action_counts.get("explore", 0),
        "pruned_region_count": action_counts.get("prune", 0),
        "min_observed_weight": min(weights) if weights else 0.0,
        "mean_observed_weight": round(sum(weights) / len(weights), 6) if weights else 0.0,
        "max_observed_weight": max(weights) if weights else 0.0,
        "interpretation": _adaptive_search_weight_interpretation(report, action_counts),
        "distribution": rows,
    }


def _adaptive_search_weight_rows(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    state = _AdaptiveSearchWeightState(
        QwenMultiObjectiveConfig(
            adaptive_search_weights_enabled=report.adaptive_search_weights_enabled,
            adaptive_search_weight_min_samples=report.adaptive_search_weight_min_samples,
            adaptive_search_weight_reward_weight=report.adaptive_search_weight_reward_weight,
            adaptive_search_weight_reject_weight=report.adaptive_search_weight_reject_weight,
            adaptive_search_weight_exploration_weight=report.adaptive_search_weight_exploration_weight,
            adaptive_search_weight_coverage_weight=report.adaptive_search_weight_coverage_weight,
            adaptive_search_weight_min_weight=report.adaptive_search_weight_min_weight,
            adaptive_search_weight_max_weight=report.adaptive_search_weight_max_weight,
            adaptive_search_weight_hard_pruning_enabled=report.adaptive_search_weight_hard_pruning_enabled,
            adaptive_search_weight_hard_prune_min_samples=report.adaptive_search_weight_hard_prune_min_samples,
            adaptive_search_weight_hard_prune_reject_rate=report.adaptive_search_weight_hard_prune_reject_rate,
            adaptive_search_weight_dimensions=report.adaptive_search_weight_dimensions,
        )
    )
    for trial in report.trials:
        state.observe(trial)
    regions_by_dimension: dict[str, set[str]] = {}
    for dimension, region in state.stats:
        regions_by_dimension.setdefault(dimension, set()).add(region)
    rows: list[dict[str, object]] = []
    for dimension in sorted(regions_by_dimension):
        regions = sorted(regions_by_dimension[dimension])
        for region in regions:
            rows.append(state._weight_row(dimension, region, choice_count=len(regions)))
    return sorted(
        rows,
        key=lambda row: (
            str(row["action"]) not in {"prune", "damp", "boost"},
            -abs(float(row["current_weight"]) - 1.0),
            str(row["dimension"]),
            str(row["region"]),
        ),
    )


def _adaptive_search_weight_interpretation(report: QwenMultiObjectiveReport, action_counts: Mapping[str, int]) -> str:
    if not report.adaptive_search_weights_enabled:
        return "Adaptive search weights are disabled; distributions are reported for observability only."
    damped = int(action_counts.get("damp", 0))
    boosted = int(action_counts.get("boost", 0))
    exploring = int(action_counts.get("explore", 0))
    return (
        "Adaptive search weights use run-local reward, reject, coverage, and uncertainty evidence; "
        f"{damped} region(s) are damped, {boosted} region(s) are boosted, and {exploring} region(s) remain in exploration."
    )


def _adaptive_reject_learning_summary(report: QwenMultiObjectiveReport) -> dict[str, object]:
    rows = _adaptive_reject_distribution_rows(report)
    high_risk_rows = [
        row for row in rows if str(row["action"]) in {"bias", "prune"}
    ]
    depth_rows = [row for row in rows if str(row["dimension"]).startswith("depth_")]
    width_group_rows = [row for row in rows if str(row["dimension"]).startswith("width_group")]
    return {
        "schema_version": "qwen-adaptive-reject-learning-v1",
        "enabled": bool(report.adaptive_reject_learning_enabled),
        "pruning_enabled": bool(report.adaptive_reject_pruning_enabled),
        "min_samples": int(report.adaptive_reject_min_samples),
        "confidence_threshold": float(report.adaptive_reject_confidence_threshold),
        "max_bias_multiplier": float(report.adaptive_reject_max_bias_multiplier),
        "total_quality_gate_rejections": sum(1 for trial in report.trials if _is_quality_gate_rejection(trial)),
        "observed_region_count": len(rows),
        "biased_region_count": sum(1 for row in rows if row["action"] == "bias"),
        "pruned_region_count": sum(1 for row in rows if row["action"] == "prune"),
        "highest_risk_regions": _adaptive_reject_highest_risk_rows(rows),
        "highest_risk_depth_regions": _adaptive_reject_highest_risk_rows(depth_rows, limit=5),
        "highest_risk_width_group_regions": _adaptive_reject_highest_risk_rows(width_group_rows, limit=5),
        "high_risk_region_count": len(high_risk_rows),
        "interpretation": _adaptive_reject_interpretation(report, high_risk_rows),
        "distribution": rows,
    }


def _adaptive_reject_distribution_rows(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    sample_counts: dict[tuple[str, str], int] = {}
    reject_counts: dict[tuple[str, str], int] = {}
    for trial in report.trials:
        is_reject = _is_quality_gate_rejection(trial)
        for key in _adaptive_reject_region_keys(trial.params):
            sample_counts[key] = sample_counts.get(key, 0) + 1
            if is_reject:
                reject_counts[key] = reject_counts.get(key, 0) + 1
    rows: list[dict[str, object]] = []
    for (dimension, region), sample_count in sorted(sample_counts.items()):
        reject_count = reject_counts.get((dimension, region), 0)
        reject_rate = reject_count / sample_count if sample_count else 0.0
        action = _adaptive_reject_region_action(
            report,
            sample_count=sample_count,
            reject_rate=reject_rate,
        )
        rows.append(
            {
                "dimension": dimension,
                "region": region,
                "sample_count": sample_count,
                "reject_count": reject_count,
                "reject_rate": round(reject_rate, 6),
                "confidence": round(reject_rate, 6),
                "action": action,
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            str(row["action"]) not in {"prune", "bias"},
            -float(row["reject_rate"]),
            -int(row["sample_count"]),
            str(row["dimension"]),
            str(row["region"]),
        ),
    )


def _adaptive_reject_region_action(
    report: QwenMultiObjectiveReport,
    *,
    sample_count: int,
    reject_rate: float,
) -> str:
    if not report.adaptive_reject_learning_enabled:
        return "observe"
    if sample_count < report.adaptive_reject_min_samples:
        return "observe"
    if reject_rate < report.adaptive_reject_confidence_threshold:
        return "observe"
    return "prune" if report.adaptive_reject_pruning_enabled else "bias"


def _adaptive_reject_highest_risk_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    limit: int = 10,
) -> list[dict[str, object]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            -float(row.get("reject_rate", 0.0)),
            -int(row.get("sample_count", 0)),
            str(row.get("dimension", "")),
            str(row.get("region", "")),
        ),
    )
    return [dict(row) for row in ordered[:limit]]


def _adaptive_reject_interpretation(
    report: QwenMultiObjectiveReport,
    high_risk_rows: Sequence[Mapping[str, object]],
) -> str:
    if not report.adaptive_reject_learning_enabled:
        return "Adaptive reject learning is disabled; distributions are reported for observability only."
    if not high_risk_rows:
        return "No regions met the minimum sample and reject-confidence threshold; search behavior remains observational."
    action = "pruned" if report.adaptive_reject_pruning_enabled else "down-weighted"
    return (
        f"{len(high_risk_rows)} region(s) met the reject threshold and will be {action} "
        "for future sampled candidates with matching layer or width selections."
    )


def _adaptive_reject_summary_metrics(report: QwenMultiObjectiveReport) -> dict[str, float]:
    summary = _adaptive_reject_learning_summary(report)
    highest = summary["highest_risk_regions"][0] if summary["highest_risk_regions"] else {}
    depth = summary["highest_risk_depth_regions"][0] if summary["highest_risk_depth_regions"] else {}
    width_group = summary["highest_risk_width_group_regions"][0] if summary["highest_risk_width_group_regions"] else {}
    return {
        "adaptive.reject_learning.enabled": 1.0 if summary["enabled"] else 0.0,
        "adaptive.reject_learning.pruning_enabled": 1.0 if summary["pruning_enabled"] else 0.0,
        "adaptive.reject_learning.total_quality_gate_rejections": float(summary["total_quality_gate_rejections"]),
        "adaptive.reject_learning.observed_region_count": float(summary["observed_region_count"]),
        "adaptive.reject_learning.biased_region_count": float(summary["biased_region_count"]),
        "adaptive.reject_learning.pruned_region_count": float(summary["pruned_region_count"]),
        "adaptive.reject_learning.high_risk_region_count": float(summary["high_risk_region_count"]),
        "adaptive.reject_learning.highest_risk_reject_rate": float(highest.get("reject_rate", 0.0)),
        "adaptive.reject_learning.highest_risk_sample_count": float(highest.get("sample_count", 0.0)),
        "adaptive.reject_learning.depth_highest_risk_reject_rate": float(depth.get("reject_rate", 0.0)),
        "adaptive.reject_learning.width_group_highest_risk_reject_rate": float(width_group.get("reject_rate", 0.0)),
    }


def _adaptive_search_weight_summary_metrics(report: QwenMultiObjectiveReport) -> dict[str, float]:
    summary = _adaptive_search_weights_summary(report)
    rows = list(summary["distribution"])
    largest = max(rows, key=lambda row: float(row.get("current_weight", 0.0)), default={})
    smallest = min(rows, key=lambda row: float(row.get("current_weight", 0.0)), default={})
    return {
        "adaptive.search_weights.enabled": 1.0 if summary["enabled"] else 0.0,
        "adaptive.search_weights.observed_region_count": float(summary["observed_region_count"]),
        "adaptive.search_weights.damped_region_count": float(summary["damped_region_count"]),
        "adaptive.search_weights.boosted_region_count": float(summary["boosted_region_count"]),
        "adaptive.search_weights.exploration_region_count": float(summary["exploration_region_count"]),
        "adaptive.search_weights.pruned_region_count": float(summary["pruned_region_count"]),
        "adaptive.search_weights.min_observed_weight": float(summary["min_observed_weight"]),
        "adaptive.search_weights.mean_observed_weight": float(summary["mean_observed_weight"]),
        "adaptive.search_weights.max_observed_weight": float(summary["max_observed_weight"]),
        "adaptive.search_weights.largest_weight": float(largest.get("current_weight", 0.0)),
        "adaptive.search_weights.smallest_weight": float(smallest.get("current_weight", 0.0)),
    }


def _attention_width_mode_outcome_summary(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    rows_by_mode: dict[str, dict[str, object]] = {}
    for trial in report.trials:
        mode = _attention_width_mode_label(trial.params)
        if not mode:
            continue
        row = rows_by_mode.setdefault(
            mode,
            {
                "mode": mode,
                "sample_count": 0,
                "pass_count": 0,
                "reject_count": 0,
                "pruned_count": 0,
                "finalist_count": 0,
                "materialized_count": 0,
                "best_reward": 0.0,
                "materialization_modes": {},
            },
        )
        row["sample_count"] = int(row["sample_count"]) + 1
        if trial.state == "COMPLETE":
            row["pass_count"] = int(row["pass_count"]) + 1
        if _is_quality_gate_rejection(trial):
            row["reject_count"] = int(row["reject_count"]) + 1
        if trial.state == "PRUNED":
            row["pruned_count"] = int(row["pruned_count"]) + 1
        if trial.finalist_candidate:
            row["finalist_count"] = int(row["finalist_count"]) + 1
        if trial.materialized:
            row["materialized_count"] = int(row["materialized_count"]) + 1
        reward = _adaptive_search_reward(trial)
        if reward is not None:
            row["best_reward"] = max(float(row["best_reward"]), reward)
        materialization = _width_materialization_label(trial.metrics)
        materialization_modes = row["materialization_modes"]
        if isinstance(materialization_modes, dict) and materialization:
            materialization_modes[materialization] = int(materialization_modes.get(materialization, 0)) + 1
    rows: list[dict[str, object]] = []
    for row in rows_by_mode.values():
        sample_count = int(row["sample_count"])
        pass_count = int(row["pass_count"])
        reject_count = int(row["reject_count"])
        rows.append(
            {
                **row,
                "pass_rate": (pass_count / sample_count) if sample_count else 0.0,
                "reject_rate": (reject_count / sample_count) if sample_count else 0.0,
                "best_reward": round(float(row["best_reward"]), 6),
                "materialization_modes": dict(row["materialization_modes"])
                if isinstance(row["materialization_modes"], dict)
                else {},
            }
        )
    return sorted(rows, key=lambda item: str(item["mode"]))


def _attention_width_viability_summary(report: QwenMultiObjectiveReport) -> dict[str, object]:
    width_filter_summary = dict(report.width_search_parameters.get("width_materialization_filter_summary", {}) or {})
    uniform_summary = dict(width_filter_summary.get("uniform_attention_summary", {}) or {})
    layer_local_summary = dict(width_filter_summary.get("layer_local_attention_summary", {}) or {})
    uniform_totals = _attention_width_mode_summary_totals(report, "uniform_all_layer_attention")
    layer_local_totals = _attention_width_mode_summary_totals(report, "layer_local_structural_attention")
    return {
        "uniform_attention": _attention_width_viability_entry(
            uniform_summary,
            enabled=bool(report.width_search_parameters.get("uniform_attention_width_pruning_enabled", False)),
            generated_choice_count=int(width_filter_summary.get("uniform_attention_generated_choice_count", 0) or 0),
            totals=uniform_totals,
        ),
        "layer_local_attention": _attention_width_viability_entry(
            layer_local_summary,
            enabled=bool(report.width_search_parameters.get("layer_local_attention_width_pruning_enabled", False)),
            generated_choice_count=int(width_filter_summary.get("layer_local_attention_generated_choice_count", 0) or 0),
            totals=layer_local_totals,
        ),
    }


def _attention_width_viability_entry(
    summary: Mapping[str, object],
    *,
    enabled: bool,
    generated_choice_count: int,
    totals: Mapping[str, float],
) -> dict[str, object]:
    skipped = dict(summary.get("skipped", {}) or {})
    availability_status = str(summary.get("availability_status", "") or ("available" if generated_choice_count else "disabled"))
    return {
        "enabled": bool(enabled),
        "availability_status": availability_status,
        "materialization_safe": bool(summary.get("materialization_safe", False)),
        "attention_width_mode": summary.get("attention_width_mode"),
        "attention_query_heads_per_kv": summary.get("attention_query_heads_per_kv"),
        "materializable_unit_count": int(summary.get("attention_materializable_unit_count", 0) or 0),
        "requested_choice_count": int(summary.get("requested_choice_count", generated_choice_count) or 0),
        "generated_choice_count": int(generated_choice_count),
        "filtered_choice_count": int(summary.get("filtered_choice_count", sum(int(count or 0) for count in skipped.values())) or 0),
        "skipped": skipped,
        "sample_count": float(totals.get("sample_count", 0.0) or 0.0),
        "pass_count": float(totals.get("pass_count", 0.0) or 0.0),
        "reject_count": float(totals.get("reject_count", 0.0) or 0.0),
        "finalist_count": float(totals.get("finalist_count", 0.0) or 0.0),
        "materialized_count": float(totals.get("materialized_count", 0.0) or 0.0),
    }


def _attention_width_mode_label(params: Mapping[str, object]) -> str:
    if bool(params.get("width_layer_local_attention_pruning", False)):
        metadata = dict(params.get("width_layer_local_attention", {}) or {})
        choice_modes = tuple(str(mode) for mode in metadata.get("choice_modes", ()) or () if str(mode))
        if len(choice_modes) == 1:
            return choice_modes[0]
        return "layer_local_structural_attention"
    if bool(params.get("width_uniform_attention_pruning", False)):
        return "uniform_all_layer_attention"
    group_ids = tuple(str(group_id) for group_id in params.get("width_group_ids", ()) or () if str(group_id))
    if any(".self_attn." in group_id for group_id in group_ids):
        return "raw_sparse_attention"
    return ""


def _attention_width_mode_summary_totals(report: QwenMultiObjectiveReport, mode_fragment: str) -> dict[str, float]:
    totals = {
        "sample_count": 0.0,
        "pass_count": 0.0,
        "reject_count": 0.0,
        "finalist_count": 0.0,
        "materialized_count": 0.0,
    }
    for row in _attention_width_mode_outcome_summary(report):
        if mode_fragment not in str(row.get("mode", "")):
            continue
        for key in tuple(totals):
            totals[key] += float(row.get(key, 0) or 0)
    return totals


def _latency_calibration_analysis(report: QwenMultiObjectiveReport) -> dict[str, object]:
    samples = _latency_calibration_sample_rows(report)
    pairs = _latency_calibration_pair_rows(samples, threshold=report.latency_calibration_pct_gap_threshold)
    summary = _latency_calibration_analysis_summary(
        samples,
        pairs,
        threshold=report.latency_calibration_pct_gap_threshold,
    )
    summary.update(_latency_calibration_health_summary(summary, report.run_parameters))
    return {
        "schema_version": "qwen-latency-calibration-analysis-v1",
        "summary": summary,
        "samples": samples,
        "pairs": pairs,
    }


def _quality_calibration_analysis(report: QwenMultiObjectiveReport) -> dict[str, object]:
    samples = _quality_calibration_sample_rows(report)
    pairs = _quality_calibration_pair_rows(samples)
    summary = _quality_calibration_analysis_summary(samples, pairs)
    summary.update(_quality_calibration_health_summary(summary))
    return {
        "schema_version": "qwen-quality-calibration-analysis-v1",
        "metric_policy": (
            "ordering_only_mismatched_units; quality proxy and materialized tinyBenchmarks use different "
            "units, so cross-unit proportionality, residual, absolute-error, and R-squared metrics are "
            "intentionally not computed"
        ),
        "summary": summary,
        "samples": samples,
        "pairs": pairs,
    }


def _quality_calibration_sample_rows(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for trial in sorted(report.trials, key=lambda item: item.trial_number):
        materialized_quality = _optional_float(trial.metrics.get("tinybenchmarks.composite_score"))
        search_proxy = _quality_proxy_score_for_calibration(trial.metrics)
        if search_proxy is None or materialized_quality is None:
            continue
        rows.append(
            {
                "trial_number": trial.trial_number,
                "candidate_id": trial.candidate_id,
                "finalist_candidate": int(trial.finalist_candidate),
                "pareto_candidate": int(trial.pareto_candidate),
                "materialized": int(trial.materialized),
                "intervention_family": _trial_intervention_family(trial.params),
                "search_quality_proxy_score": search_proxy,
                "materialized_tinybenchmarks_quality_score": materialized_quality,
            }
        )
    return rows


def _quality_proxy_score_for_calibration(metrics: Mapping[str, object]) -> float | None:
    stored_proxy = _optional_float(metrics.get("quality.proxy_score"))
    if stored_proxy is not None:
        return stored_proxy
    loss_regression = _optional_float(metrics.get("quality.loss_regression"))
    if loss_regression is None:
        return None
    return max(0.0, 1.0 - loss_regression)


def _quality_calibration_pair_rows(
    samples: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for left, right in itertools.combinations(samples, 2):
        left_search_quality = float(left["search_quality_proxy_score"])
        right_search_quality = float(right["search_quality_proxy_score"])
        left_materialized_quality = float(left["materialized_tinybenchmarks_quality_score"])
        right_materialized_quality = float(right["materialized_tinybenchmarks_quality_score"])
        search_delta = left_search_quality - right_search_quality
        materialized_delta = left_materialized_quality - right_materialized_quality
        search_sign = _sign(search_delta)
        materialized_sign = _sign(materialized_delta)
        comparable = search_sign != 0 and materialized_sign != 0
        rows.append(
            {
                "left_trial_number": left["trial_number"],
                "right_trial_number": right["trial_number"],
                "left_candidate_id": left["candidate_id"],
                "right_candidate_id": right["candidate_id"],
                "left_intervention_family": left["intervention_family"],
                "right_intervention_family": right["intervention_family"],
                "search_quality_proxy_delta": search_delta,
                "materialized_tinybenchmarks_quality_delta": materialized_delta,
                "same_direction": comparable and search_sign == materialized_sign,
                "direction_comparable": comparable,
            }
        )
    return rows


def _quality_calibration_analysis_summary(
    samples: Sequence[Mapping[str, object]],
    pairs: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    search_values = [float(row["search_quality_proxy_score"]) for row in samples]
    materialized_values = [float(row["materialized_tinybenchmarks_quality_score"]) for row in samples]
    comparable_pairs = [row for row in pairs if int(row.get("direction_comparable", 0)) == 1]
    same_direction_pairs = [row for row in comparable_pairs if int(row.get("same_direction", 0)) == 1]
    rank_correlation = _rank_correlation(search_values, materialized_values)
    directional_agreement_rate = (len(same_direction_pairs) / len(comparable_pairs)) if comparable_pairs else None
    interpretation = _quality_calibration_interpretation(
        len(samples),
        len(comparable_pairs),
        rank_correlation,
        directional_agreement_rate,
    )
    return {
        "sample_count": len(samples),
        "pair_count": len(pairs),
        "direction_comparable_pair_count": len(comparable_pairs),
        "same_direction_pair_count": len(same_direction_pairs),
        "insufficient_samples": len(samples) < 2,
        "rank_correlation": rank_correlation,
        "directional_agreement_rate": directional_agreement_rate,
        "interpretation": interpretation,
        "directional_interpretation": interpretation,
        "metric_policy": "ordering_only_mismatched_units",
    }


def _quality_calibration_interpretation(
    sample_count: int,
    direction_comparable_pair_count: int,
    rank_correlation: float | None,
    directional_agreement_rate: float | None,
) -> str:
    if sample_count < 2:
        return "insufficient_samples"
    if direction_comparable_pair_count == 0:
        return "weak_non_comparable_ordering"
    if directional_agreement_rate is not None and directional_agreement_rate < QUALITY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE:
        return "weak_directional_agreement"
    if rank_correlation is not None and rank_correlation < QUALITY_CALIBRATION_MIN_RANK_CORRELATION:
        return "weak_rank_tracking"
    return "strong_ordering_alignment"


def _quality_calibration_health_summary(summary: Mapping[str, object]) -> dict[str, object]:
    sample_count = int(summary.get("sample_count", 0) or 0)
    pair_count = int(summary.get("pair_count", 0) or 0)
    reasons: list[str] = []
    if sample_count < 2 or pair_count < 1:
        reasons.append("insufficient_quality_calibration_samples")
        status = "insufficient"
    else:
        directional_rate = _optional_float(summary.get("directional_agreement_rate"))
        rank_correlation = _optional_float(summary.get("rank_correlation"))
        if directional_rate is None:
            reasons.append("directional_agreement_rate_unavailable")
        elif directional_rate < QUALITY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE:
            reasons.append("directional_agreement_rate_below_threshold")
        if rank_correlation is None:
            reasons.append("rank_correlation_unavailable")
        elif rank_correlation < QUALITY_CALIBRATION_MIN_RANK_CORRELATION:
            reasons.append("rank_correlation_below_threshold")
        status = "weak" if reasons else "strong"
    return {
        "calibration_health_status": status,
        "weak_calibration": status == "weak",
        "calibration_health_warning": status in {"weak", "insufficient"},
        "calibration_health_reasons": reasons,
        "min_directional_agreement_rate": float(QUALITY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE),
        "min_rank_correlation": float(QUALITY_CALIBRATION_MIN_RANK_CORRELATION),
    }


def _latency_calibration_sample_rows(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for trial in sorted(report.trials, key=lambda item: item.trial_number):
        search_latency = _optional_float(trial.metrics.get("search.latency_p95_seconds", trial.latency_p95_seconds))
        deployment_latency = _optional_float(trial.metrics.get("deployment.latency_p95_seconds"))
        if search_latency is None or deployment_latency is None:
            continue
        rows.append(
            {
                "trial_number": trial.trial_number,
                "candidate_id": trial.candidate_id,
                "finalist_candidate": int(trial.finalist_candidate),
                "pareto_candidate": int(trial.pareto_candidate),
                "intervention_family": _trial_intervention_family(trial.params),
                "search_latency_p95_seconds": search_latency,
                "deployment_latency_p95_seconds": deployment_latency,
                "calibration_error_seconds": deployment_latency - search_latency,
                "calibration_error_percent": ((deployment_latency - search_latency) / search_latency * 100.0)
                if search_latency
                else None,
            }
        )
    return rows


def _latency_calibration_pair_rows(
    samples: Sequence[Mapping[str, object]],
    *,
    threshold: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for left, right in itertools.combinations(samples, 2):
        left_search_latency = float(left["search_latency_p95_seconds"])
        right_search_latency = float(right["search_latency_p95_seconds"])
        left_deployment_latency = float(left["deployment_latency_p95_seconds"])
        right_deployment_latency = float(right["deployment_latency_p95_seconds"])
        search_delta = left_search_latency - right_search_latency
        deployment_delta = left_deployment_latency - right_deployment_latency
        search_sign = _sign(search_delta)
        deployment_sign = _sign(deployment_delta)
        comparable = search_sign != 0 and deployment_sign != 0
        search_relative_delta = _relative_delta_percent(left_search_latency, right_search_latency)
        deployment_relative_delta = _relative_delta_percent(left_deployment_latency, right_deployment_latency)
        relative_gap = (
            abs(search_relative_delta - deployment_relative_delta)
            if search_relative_delta is not None and deployment_relative_delta is not None
            else None
        )
        rows.append(
            {
                "left_trial_number": left["trial_number"],
                "right_trial_number": right["trial_number"],
                "left_candidate_id": left["candidate_id"],
                "right_candidate_id": right["candidate_id"],
                "left_intervention_family": left["intervention_family"],
                "right_intervention_family": right["intervention_family"],
                "search_delta_seconds": search_delta,
                "deployment_delta_seconds": deployment_delta,
                "absolute_delta_error_seconds": deployment_delta - search_delta,
                "delta_ratio": deployment_delta / search_delta if search_delta else None,
                "same_direction": comparable and search_sign == deployment_sign,
                "direction_comparable": comparable,
                "search_relative_delta_percent": search_relative_delta,
                "deployment_relative_delta_percent": deployment_relative_delta,
                "relative_delta_gap_percent_points": relative_gap,
                "relative_gap_within_threshold": relative_gap is not None and relative_gap <= threshold,
            }
        )
    return rows


def _latency_calibration_analysis_summary(
    samples: Sequence[Mapping[str, object]],
    pairs: Sequence[Mapping[str, object]],
    *,
    threshold: float,
) -> dict[str, object]:
    search_values = [float(row["search_latency_p95_seconds"]) for row in samples]
    deployment_values = [float(row["deployment_latency_p95_seconds"]) for row in samples]
    linear = _linear_fit(search_values, deployment_values)
    errors = [deployment - search for search, deployment in zip(search_values, deployment_values)]
    comparable_pairs = [row for row in pairs if int(row.get("direction_comparable", 0)) == 1]
    same_direction_pairs = [row for row in comparable_pairs if int(row.get("same_direction", 0)) == 1]
    delta_ratios = [float(row["delta_ratio"]) for row in pairs if row.get("delta_ratio") is not None]
    relative_gaps = [
        float(row["relative_delta_gap_percent_points"])
        for row in pairs
        if row.get("relative_delta_gap_percent_points") is not None
    ]
    relative_gap_aligned_pairs = [
        row for row in pairs if int(row.get("relative_gap_within_threshold", 0)) == 1
    ]
    near_tie_pairs = [
        row
        for row in pairs
        if row.get("search_relative_delta_percent") is not None
        and row.get("deployment_relative_delta_percent") is not None
        and abs(float(row["search_relative_delta_percent"])) < threshold
        and abs(float(row["deployment_relative_delta_percent"])) < threshold
    ]
    rank_correlation = _rank_correlation(search_values, deployment_values)
    directional_agreement_rate = (len(same_direction_pairs) / len(comparable_pairs)) if comparable_pairs else None
    relative_gap_aligned_rate = (len(relative_gap_aligned_pairs) / len(pairs)) if pairs else None
    near_tie_rate = (len(near_tie_pairs) / len(pairs)) if pairs else None
    directional_interpretation = _latency_calibration_interpretation(
        len(samples),
        len(comparable_pairs),
        linear["r_squared"],
        rank_correlation,
        directional_agreement_rate,
    )
    return {
        "sample_count": len(samples),
        "pair_count": len(pairs),
        "direction_comparable_pair_count": len(comparable_pairs),
        "relative_gap_threshold_percent_points": threshold,
        "relative_gap_aligned_pair_count": len(relative_gap_aligned_pairs),
        "relative_gap_aligned_rate": relative_gap_aligned_rate,
        "relative_gap_mean_percent_points": _mean(relative_gaps),
        "relative_gap_p50_percent_points": _percentile(relative_gaps, 50) if relative_gaps else None,
        "relative_gap_p95_percent_points": _percentile(relative_gaps, 95) if relative_gaps else None,
        "relative_gap_min_percent_points": min(relative_gaps) if relative_gaps else None,
        "relative_gap_max_percent_points": max(relative_gaps) if relative_gaps else None,
        "near_tie_pair_count": len(near_tie_pairs),
        "near_tie_pair_rate": near_tie_rate,
        "insufficient_samples": len(samples) < 2,
        "insufficient_proportionality_samples": len(samples) < 3,
        "pearson_correlation": _pearson_correlation(search_values, deployment_values),
        "rank_correlation": rank_correlation,
        "linear_slope": linear["slope"],
        "linear_intercept": linear["intercept"],
        "r_squared": linear["r_squared"],
        "mean_absolute_error_seconds": _mean_absolute(errors),
        "mean_absolute_percentage_error": _mean_absolute_percentage_error(search_values, errors),
        "directional_agreement_rate": directional_agreement_rate,
        "delta_ratio_mean": _mean(delta_ratios),
        "delta_ratio_p50": _percentile(delta_ratios, 50) if delta_ratios else None,
        "delta_ratio_min": min(delta_ratios) if delta_ratios else None,
        "delta_ratio_max": max(delta_ratios) if delta_ratios else None,
        "interpretation": directional_interpretation,
        "directional_interpretation": directional_interpretation,
        "practical_interpretation": _latency_calibration_practical_interpretation(
            len(samples),
            len(pairs),
            directional_interpretation,
            relative_gap_aligned_rate,
            len(near_tie_pairs),
        ),
    }


def _latency_calibration_health_summary(
    summary: Mapping[str, object],
    run_parameters: Mapping[str, object],
) -> dict[str, object]:
    min_relative_gap_rate = _optional_float(
        run_parameters.get("latency_calibration_min_relative_gap_aligned_rate")
    )
    if min_relative_gap_rate is None:
        min_relative_gap_rate = LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE
    min_directional_rate = _optional_float(
        run_parameters.get("latency_calibration_min_directional_agreement_rate")
    )
    if min_directional_rate is None:
        min_directional_rate = LATENCY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE
    min_r_squared = _optional_float(run_parameters.get("latency_calibration_min_r_squared"))
    if min_r_squared is None:
        min_r_squared = LATENCY_CALIBRATION_MIN_R_SQUARED

    sample_count = int(summary.get("sample_count", 0) or 0)
    pair_count = int(summary.get("pair_count", 0) or 0)
    reasons: list[str] = []
    if sample_count < 3 or pair_count < 2:
        reasons.append("insufficient_calibration_pairs")
        status = "insufficient"
    else:
        relative_gap_rate = _optional_float(summary.get("relative_gap_aligned_rate"))
        directional_rate = _optional_float(summary.get("directional_agreement_rate"))
        r_squared = _optional_float(summary.get("r_squared"))
        if relative_gap_rate is None or relative_gap_rate < min_relative_gap_rate:
            reasons.append("relative_gap_aligned_rate_below_threshold")
        if directional_rate is None or directional_rate < min_directional_rate:
            reasons.append("directional_agreement_rate_below_threshold")
        if r_squared is None or r_squared < min_r_squared:
            reasons.append("r_squared_below_threshold")
        status = "weak" if reasons else "strong"
    return {
        "calibration_health_status": status,
        "weak_calibration": status == "weak",
        "calibration_health_warning": status in {"weak", "insufficient"},
        "calibration_health_reasons": reasons,
        "min_relative_gap_aligned_rate": float(min_relative_gap_rate),
        "min_directional_agreement_rate": float(min_directional_rate),
        "min_r_squared": float(min_r_squared),
        "deployment_confirmed_finalist_ranking_enabled": bool(
            run_parameters.get("deployment_confirmed_finalist_ranking_enabled", False)
        ),
    }


def _latency_calibration_summary_metrics(report: QwenMultiObjectiveReport) -> dict[str, float]:
    summary = _latency_calibration_analysis(report)["summary"]
    metrics: dict[str, float] = {}
    for key in (
        "sample_count",
        "pair_count",
        "direction_comparable_pair_count",
        "relative_gap_threshold_percent_points",
        "relative_gap_aligned_pair_count",
        "relative_gap_aligned_rate",
        "relative_gap_mean_percent_points",
        "relative_gap_p50_percent_points",
        "relative_gap_p95_percent_points",
        "relative_gap_min_percent_points",
        "relative_gap_max_percent_points",
        "near_tie_pair_count",
        "near_tie_pair_rate",
        "pearson_correlation",
        "rank_correlation",
        "linear_slope",
        "linear_intercept",
        "r_squared",
        "mean_absolute_error_seconds",
        "mean_absolute_percentage_error",
        "directional_agreement_rate",
        "delta_ratio_mean",
        "delta_ratio_p50",
        "delta_ratio_min",
        "delta_ratio_max",
        "weak_calibration",
        "calibration_health_warning",
        "min_relative_gap_aligned_rate",
        "min_directional_agreement_rate",
        "min_r_squared",
        "deployment_confirmed_finalist_ranking_enabled",
    ):
        value = summary.get(key)
        if value is not None:
            metrics[f"latency.calibration.{key}"] = float(value)
    return metrics


def _quality_calibration_summary_metrics(report: QwenMultiObjectiveReport) -> dict[str, float]:
    summary = _quality_calibration_analysis(report)["summary"]
    metrics: dict[str, float] = {}
    for key in (
        "sample_count",
        "pair_count",
        "direction_comparable_pair_count",
        "same_direction_pair_count",
        "rank_correlation",
        "directional_agreement_rate",
        "weak_calibration",
        "calibration_health_warning",
        "min_directional_agreement_rate",
        "min_rank_correlation",
    ):
        value = summary.get(key)
        if value is not None:
            metrics[f"quality.calibration.{key}"] = float(value)
    return metrics


def _write_latency_calibration_plot(path: Path, samples: Sequence[Mapping[str, object]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        _write_placeholder_png(path)
        return
    figure, axis = plt.subplots(figsize=(8, 5))
    families = sorted({str(row.get("intervention_family", "unknown")) for row in samples})
    for family in families:
        family_rows = [row for row in samples if str(row.get("intervention_family", "unknown")) == family]
        axis.scatter(
            [float(row["search_latency_p95_seconds"]) for row in family_rows],
            [float(row["deployment_latency_p95_seconds"]) for row in family_rows],
            label=family,
            s=[60 if int(row.get("finalist_candidate", 0)) == 1 else 25 for row in family_rows],
        )
        for row in family_rows:
            if int(row.get("finalist_candidate", 0)) == 1:
                axis.annotate(
                    str(row["trial_number"]),
                    (float(row["search_latency_p95_seconds"]), float(row["deployment_latency_p95_seconds"])),
                    fontsize=8,
                )
    axis.set_xlabel("search proxy p95 latency seconds")
    axis.set_ylabel("deployment p95 latency seconds")
    axis.set_title("Qwen latency calibration: deployment vs search proxy")
    handles, _ = axis.get_legend_handles_labels()
    if handles:
        axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _convergence_timeline_rows(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    best_quality: float | None = None
    for trial in sorted(report.trials, key=lambda item: item.trial_number):
        quality = _trial_quality_value(trial)
        is_best_discovery = False
        if trial.state == "COMPLETE" and quality is not None and (best_quality is None or quality > best_quality):
            best_quality = quality
            is_best_discovery = True
        rows.append(
            {
                "trial_number": trial.trial_number,
                "candidate_id": trial.candidate_id,
                "state": trial.state,
                "duplicate_sampled": int(float(trial.metrics.get("search_space.duplicate_sampled", 0.0)) == 1.0),
                "duplicate_pruned": int(float(trial.metrics.get("search_space.duplicate_pruned", 0.0)) == 1.0),
                "failure_classification": str(trial.failure_details.get("classification", "")),
                "quality_score": quality,
                "best_so_far_quality": best_quality,
                "best_quality_discovery": int(is_best_discovery),
                "latency_p95_seconds": _trial_latency_value(trial),
                "throughput_tokens_per_second": _trial_throughput_value(trial),
                "kd_recovery_proportion": _trial_kd_recovery_value(trial, report.baseline_metrics),
                "finalist_candidate": int(trial.finalist_candidate),
                "pareto_candidate": int(trial.pareto_candidate),
                "materialized": int(trial.materialized),
                "finalist_class": _trial_finalist_class(trial),
                "intervention_family": _trial_intervention_family(trial.params),
                "recipe_id": str(trial.params.get("recipe_id", "")),
                "architecture_hash": trial.architecture_hash,
            }
        )
    return rows


def _rolling_outcome_window_rows(
    timeline_rows: Sequence[Mapping[str, object]],
    *,
    window_size: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    ordered = sorted(timeline_rows, key=lambda item: int(item["trial_number"]))
    for end_index in range(len(ordered)):
        window = ordered[max(0, end_index - window_size + 1) : end_index + 1]
        total = len(window)
        if total == 0:
            continue
        duplicate_pruned = sum(1 for row in window if int(row.get("duplicate_pruned", 0)) == 1)
        failed = sum(1 for row in window if str(row.get("state", "")).upper() == "FAIL")
        complete = sum(1 for row in window if str(row.get("state", "")).upper() == "COMPLETE")
        rows.append(
            {
                "window_start_trial": int(window[0]["trial_number"]),
                "window_end_trial": int(window[-1]["trial_number"]),
                "window_size": total,
                "duplicate_pruned_count": duplicate_pruned,
                "failed_count": failed,
                "complete_count": complete,
                "duplicate_pruned_rate": round(duplicate_pruned / total, 6),
                "failure_rate": round(failed / total, 6),
                "evaluated_complete_rate": round(complete / total, 6),
            }
        )
    return rows


def _finalist_tradeoff_rows(report: QwenMultiObjectiveReport) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    baseline_score = _positive_metric(report.baseline_metrics.get("baseline.tinybenchmarks.composite_score"))
    for trial in report.trials:
        if not trial.finalist_candidate:
            continue
        quality = _trial_quality_value(trial)
        rows.append(
            {
                "trial_number": trial.trial_number,
                "candidate_id": trial.candidate_id,
                "finalist_class": _trial_finalist_class(trial),
                "selection_mode": trial.finalist_selection_mode,
                "selection_reason": trial.finalist_selection_reason,
                "intervention_family": _trial_intervention_family(trial.params),
                "quality_score": quality,
                "latency_p95_seconds": _trial_latency_value(trial),
                "throughput_tokens_per_second": _trial_throughput_value(trial),
                "kd_recovery_proportion": _ratio_or_none(quality, baseline_score),
                "width_materialization": _width_materialization_label(trial.metrics),
                "latency_claim_ready": _latency_claim_ready_label(trial.metrics),
                "search_latency_p95_seconds": _optional_float(trial.metrics.get("search.latency_p95_seconds")),
                "deployment_latency_p50_seconds": _optional_float(trial.metrics.get("deployment.latency_p50_seconds")),
                "deployment_latency_p95_seconds": _optional_float(trial.metrics.get("deployment.latency_p95_seconds")),
                "deployment_gpu_memory_peak_mb": _optional_float(trial.metrics.get("deployment.gpu_memory_peak_mb")),
                "deployment_load_time_seconds": _optional_float(trial.metrics.get("deployment.load_time_seconds")),
                "latency_calibration_error_seconds": _optional_float(
                    trial.metrics.get("latency.calibration.search_to_deployment_error_seconds")
                ),
                "latency_calibration_error_percent": _optional_float(
                    trial.metrics.get("latency.calibration.search_to_deployment_error_percent")
                ),
                "architecture_hash": trial.architecture_hash,
                "materialized": int(trial.materialized),
            }
        )
    return rows


def _csv_optional_value(value: object) -> object:
    return "" if value is None else value


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not fieldnames:
            handle.write("")
            return
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))


def _write_convergence_plots(
    output_dir: Path,
    timeline_rows: Sequence[Mapping[str, object]],
    window_rows: Sequence[Mapping[str, object]],
    finalist_rows: Sequence[Mapping[str, object]],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        for name in CONVERGENCE_ARTIFACT_FILENAMES:
            if name.endswith(".png"):
                _write_placeholder_png(output_dir / name)
        return

    _plot_outcome_timeline(plt, output_dir / "qwen-search-outcome-timeline.png", timeline_rows)
    _plot_outcome_density(plt, output_dir / "qwen-search-outcome-density.png", window_rows)
    _plot_quality_discovery(plt, output_dir / "qwen-search-quality-discovery.png", timeline_rows)
    _plot_scatter(
        plt,
        output_dir / "qwen-quality-latency-scatter.png",
        timeline_rows,
        x_key="latency_p95_seconds",
        y_key="quality_score",
        x_label="p95 latency seconds",
        y_label="quality score",
    )
    _plot_scatter(
        plt,
        output_dir / "qwen-throughput-quality-scatter.png",
        timeline_rows,
        x_key="throughput_tokens_per_second",
        y_key="quality_score",
        x_label="tokens/sec",
        y_label="quality score",
    )
    _plot_scatter(
        plt,
        output_dir / "qwen-kd-recovery-latency-scatter.png",
        finalist_rows,
        x_key="latency_p95_seconds",
        y_key="kd_recovery_proportion",
        x_label="p95 latency seconds",
        y_label="KD recovery / baseline",
    )


def _plot_outcome_timeline(plt: object, path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    figure, axis = plt.subplots(figsize=(10, 4))
    state_y = {"COMPLETE": 2, "FAIL": 1, "PRUNED": 0}
    colors = {"COMPLETE": "tab:green", "FAIL": "tab:red", "PRUNED": "tab:orange"}
    for state, y_value in state_y.items():
        xs = [int(row["trial_number"]) for row in rows if str(row.get("state")) == state]
        ys = [y_value for _ in xs]
        axis.scatter(xs, ys, label=state, color=colors[state], s=18)
    best_x = [int(row["trial_number"]) for row in rows if int(row.get("best_quality_discovery", 0)) == 1]
    axis.scatter(best_x, [2.25 for _ in best_x], marker="*", color="black", label="best-so-far", s=70)
    finalist_x = [int(row["trial_number"]) for row in rows if int(row.get("finalist_candidate", 0)) == 1]
    axis.scatter(finalist_x, [2.5 for _ in finalist_x], marker="D", color="tab:blue", label="finalist", s=30)
    axis.set_xlabel("trial number")
    axis.set_yticks([0, 1, 2])
    axis.set_yticklabels(["PRUNED", "FAIL", "COMPLETE"])
    axis.set_title("Qwen search outcome timeline")
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _plot_outcome_density(plt: object, path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    figure, axis = plt.subplots(figsize=(10, 4))
    xs = [int(row["window_end_trial"]) for row in rows]
    for key, label in (
        ("duplicate_pruned_rate", "duplicate/pruned"),
        ("failure_rate", "failure"),
        ("evaluated_complete_rate", "complete"),
    ):
        axis.plot(xs, [float(row[key]) for row in rows], label=label)
    axis.set_xlabel("window end trial")
    axis.set_ylabel("rolling density")
    axis.set_title("Qwen rolling outcome density")
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _plot_quality_discovery(plt: object, path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    figure, axis = plt.subplots(figsize=(10, 4))
    xs = [int(row["trial_number"]) for row in rows if row.get("best_so_far_quality") is not None]
    ys = [float(row["best_so_far_quality"]) for row in rows if row.get("best_so_far_quality") is not None]
    axis.plot(xs, ys, label="best-so-far quality")
    finalist_x = [int(row["trial_number"]) for row in rows if int(row.get("finalist_candidate", 0)) == 1]
    finalist_y = [float(row["quality_score"]) for row in rows if int(row.get("finalist_candidate", 0)) == 1 and row.get("quality_score") is not None]
    axis.scatter(finalist_x[: len(finalist_y)], finalist_y, color="tab:blue", label="finalists")
    axis.set_xlabel("trial number")
    axis.set_ylabel("quality score")
    axis.set_title("Qwen quality discovery")
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _plot_scatter(
    plt: object,
    path: Path,
    rows: Sequence[Mapping[str, object]],
    *,
    x_key: str,
    y_key: str,
    x_label: str,
    y_label: str,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    families = sorted({str(row.get("intervention_family", "unknown")) for row in rows})
    for family in families:
        family_rows = [
            row for row in rows if str(row.get("intervention_family", "unknown")) == family and row.get(x_key) is not None and row.get(y_key) is not None
        ]
        axis.scatter(
            [float(row[x_key]) for row in family_rows],
            [float(row[y_key]) for row in family_rows],
            label=family,
            s=[60 if int(row.get("finalist_candidate", row.get("materialized", 0))) == 1 else 20 for row in family_rows],
        )
        for row in family_rows:
            if int(row.get("finalist_candidate", row.get("materialized", 0))) == 1:
                axis.annotate(str(row["trial_number"]), (float(row[x_key]), float(row[y_key])), fontsize=8)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.set_title(f"{y_label} vs {x_label}")
    handles, _ = axis.get_legend_handles_labels()
    if handles:
        axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _write_placeholder_png(path: Path) -> None:
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDAT\x08\xd7c\xf8\xff\xff?"
        b"\x00\x05\xfe\x02\xfeA\xe2%}\x00\x00\x00\x00IEND\xaeB`\x82"
    )


def _trial_quality_value(trial: QwenMultiObjectiveTrialResult) -> float | None:
    if trial.state != "COMPLETE":
        return None
    return _positive_metric(_quality_score(trial))


def _trial_latency_value(trial: QwenMultiObjectiveTrialResult) -> float | None:
    return _positive_metric(trial.metrics.get("deployment.latency_p95_seconds", trial.latency_p95_seconds))


def _trial_throughput_value(trial: QwenMultiObjectiveTrialResult) -> float | None:
    return _positive_metric(trial.metrics.get("benchmark.tokens_per_second"))


def _trial_kd_recovery_value(
    trial: QwenMultiObjectiveTrialResult,
    baseline_metrics: Mapping[str, float],
) -> float | None:
    return _ratio_or_none(_trial_quality_value(trial), _positive_metric(baseline_metrics.get("baseline.tinybenchmarks.composite_score")))


def _positive_metric(value: object) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    return parsed


def _ratio_or_none(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0.0:
        return None
    return round(numerator / denominator, 6)


def _first_best_quality_trial(rows: Sequence[Mapping[str, object]]) -> int | None:
    discoveries = [int(row["trial_number"]) for row in rows if int(row.get("best_quality_discovery", 0)) == 1]
    return min(discoveries) if discoveries else None


def _last_best_quality_trial(rows: Sequence[Mapping[str, object]]) -> int | None:
    discoveries = [int(row["trial_number"]) for row in rows if int(row.get("best_quality_discovery", 0)) == 1]
    return max(discoveries) if discoveries else None


def _trial_finalist_class(trial: QwenMultiObjectiveTrialResult) -> str:
    if trial.pareto_candidate and trial.extra_quality_finalist:
        return "both"
    if trial.pareto_candidate:
        return "pareto"
    if trial.extra_quality_finalist:
        return "top-k"
    return "non-finalist"


def _trial_intervention_family(params: Mapping[str, object]) -> str:
    try:
        has_depth = bool(_depth_layers_from_params(params))
    except KeyError:
        has_depth = False
    keep_ratio = float(params.get("width_keep_ratio", 1.0))
    if keep_ratio >= 1.0:
        return "depth-only" if has_depth else "none"
    family = str(params.get("width_target_family") or ",".join(str(target) for target in params.get("width_targets", ())))
    normalized = family.replace("self_attn", "attn")
    if "attn" in normalized and "mlp" in normalized:
        return "mixed"
    if "attn" in normalized:
        return "attn-width"
    if "mlp" in normalized:
        return "mlp-width"
    return "mixed"

def _markdown_report_summary(report: QwenMultiObjectiveReport) -> str:
    benchmark_isolation_mode = _parse_benchmark_isolation_mode(report.benchmark_isolation_mode)
    baseline = _baseline_performance_summary(report.baseline_metrics)
    finalists = _finalist_performance_summary(report)
    structural_validation = _structural_materialization_validation_summary(report)
    calibration_analysis = _latency_calibration_analysis(report)["summary"]
    quality_calibration_analysis = _quality_calibration_analysis(report)["summary"]
    adaptive_reject = _adaptive_reject_learning_summary(report)
    adaptive_search = _adaptive_search_weights_summary(report)
    failed_finalists = _finalist_failure_summary(report)
    assessment = _quality_assessment_summary(report)
    benchmark_equivalence = _benchmark_equivalence_summary(report)
    baseline_contract = dict(report.baseline_benchmark_contract)
    operational = _operational_summary(report)
    search_throughput = _search_throughput_summary(report)
    search_worker_density = _search_worker_density_rows(report)
    search_worker_utilization = _search_worker_utilization_rows(report)
    timing = _stage_timing_summary(report)
    benchmark_sharded_count = sum(
        1
        for trial in report.trials
        if float(trial.metrics.get("benchmark.data_sharding_effective", 0.0) or 0.0) > 0.0
    )
    exit_decision = dict(report.exit_decision) or _optimizer_exit_decision(report).to_dict()
    search_assignments = _search_worker_gpu_assignments(
        QwenMultiObjectiveConfig(
            search_gpu_devices=report.search_gpu_devices,
            search_parallelism=report.search_parallelism,
            search_workers_per_gpu=report.search_workers_per_gpu,
        ),
        report.trial_count,
    )
    search_density = _search_worker_gpu_density(search_assignments)
    width_filter_summary = dict(report.width_search_parameters.get("width_materialization_filter_summary", {}) or {})
    uniform_attention_summary = dict(width_filter_summary.get("uniform_attention_summary", {}) or {})
    global_mlp_summary = dict(width_filter_summary.get("global_mlp_summary", {}) or {})
    layer_local_attention_summary = dict(width_filter_summary.get("layer_local_attention_summary", {}) or {})
    bundle_summary = dict(report.width_search_parameters.get("width_recipe_bundle_catalog_summary", {}) or {})
    search_space_efficiency = _search_space_efficiency_summary(report)
    lines = [
        "# Qwen Optimization Summary",
        "",
        "## Baseline",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| tinyBenchmarks composite accuracy | {_format_report_value(baseline['tinybenchmarks_composite_score'])} |",
        f"| p95 deployment latency seconds | {_format_report_value(baseline['deployment_latency_p95_seconds'])} |",
        f"| latency semantics | generation_complete |",
        f"| deployment generation max tokens | {_format_report_value(_generation_max_tokens(report))} |",
        f"| deployment benchmark iterations | {_format_report_value(_generation_benchmark_iterations(report))} |",
        f"| deployment benchmark warmup iterations | {_format_report_value(_generation_benchmark_warmup_iterations(report))} |",
        f"| search proxy generation max tokens | {_format_report_value(_search_generation_max_tokens(report))} |",
        f"| search proxy benchmark iterations | {_format_report_value(_search_generation_benchmark_iterations(report))} |",
        f"| search proxy benchmark warmup iterations | {_format_report_value(_search_generation_benchmark_warmup_iterations(report))} |",
        f"| benchmark torch dtype policy | {_format_report_value(report.run_parameters.get('benchmark_torch_dtype'))} |",
        f"| benchmark data sharding mode | {_format_report_value(report.run_parameters.get('benchmark_data_sharding_mode'))} |",
        f"| benchmark sharded finalist count | {_format_report_value(benchmark_sharded_count)} |",
        f"| benchmark resolved torch dtype | {_format_report_value(baseline_contract.get('resolved_torch_dtype'))} |",
        f"| benchmark prompt hash | {_format_report_value(baseline_contract.get('prompt_hash'))} |",
        f"| benchmark prompt batch size | {_format_report_value(report.run_parameters.get('benchmark_prompt_batch_size'))} |",
        f"| benchmark prompt batch count | {_format_report_value(baseline_contract.get('prompt_batch_count'))} |",
        f"| benchmark max prompt tokens | {_format_report_value(baseline_contract.get('max_prompt_tokens'))} |",
        f"| quality proxy batch size | {_format_report_value(report.run_parameters.get('quality_proxy_batch_size'))} |",
        f"| heldout prompt count | {_format_report_value(report.run_parameters.get('heldout_prompt_count'))} |",
        f"| heldout prompt hash | {_format_report_value(report.run_parameters.get('heldout_prompt_hash'))} |",
        f"| save baseline artifact | {_format_report_value(report.run_parameters.get('save_baseline_artifact'))} |",
        f"| baseline reuse enabled | {_format_report_value(report.baseline_reuse.get('reuse_enabled', False))} |",
        f"| baseline skipped by reuse | {_format_report_value(report.baseline_reuse.get('baseline_skipped', False))} |",
        f"| baseline reuse verification | {_format_report_value(report.baseline_reuse.get('verification_result'))} |",
        f"| baseline reuse source job | {_format_report_value(report.baseline_reuse.get('source_job'))} |",
        f"| baseline reuse source dir | {_format_report_value(report.baseline_reuse.get('source_dir'))} |",
        f"| baseline reuse mismatch policy | {_format_report_value(report.baseline_reuse.get('mismatch_policy'))} |",
        f"| throughput tokens/sec | {_format_report_value(baseline['throughput_tokens_per_second'])} |",
        f"| GPU memory model loaded MB | {_format_report_value(baseline['gpu_memory_model_loaded_mb'])} |",
        f"| GPU memory model load delta MB | {_format_report_value(baseline['gpu_memory_model_load_delta_mb'])} |",
        f"| GPU memory generation peak delta MB | {_format_report_value(baseline['gpu_memory_generation_peak_delta_mb'])} |",
        f"| GPU memory allocator peak MB | {_format_report_value(baseline['gpu_memory_generation_peak_mb'])} |",
        f"| GPU memory reserved MB | {_format_report_value(baseline['gpu_memory_reserved_mb'])} |",
        f"| heldout loss | {_format_report_value(baseline['heldout_loss'])} |",
        f"| perplexity | {_format_report_value(baseline['perplexity'])} |",
        "",
        "### Baseline Reuse Diagnostics",
        "",
        "| Reason | Current | Source | Explanation | Remediation |",
        "| --- | --- | --- | --- | --- |",
    ]
    for reason in list(report.baseline_reuse.get("reasons", ()) or ()):
        reason_dict = dict(reason)
        lines.append(
            "| {code} | {current} | {source} | {explanation} | {remediation} |".format(
                code=_format_report_value(reason_dict.get("code")),
                current=_format_report_value(reason_dict.get("current_value")),
                source=_format_report_value(reason_dict.get("source_value")),
                explanation=_format_report_value(reason_dict.get("explanation")),
                remediation=_format_report_value(reason_dict.get("remediation")),
            )
        )
    if not report.baseline_reuse.get("reasons"):
        lines.append("| none | | | baseline measured or reuse verified | |")
    lines.extend(
        [
            "",
            "## Benchmark Equivalence",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| equivalent | {_format_report_value(benchmark_equivalence.get('equivalent'))} |",
            f"| checked candidates | {_format_report_value(benchmark_equivalence.get('checked_candidate_count'))} |",
            f"| equivalent candidates | {_format_report_value(benchmark_equivalence.get('equivalent_candidate_count'))} |",
            f"| contract mismatches | {_format_report_value(benchmark_equivalence.get('mismatch_count'))} |",
            f"| missing contracts | {_format_report_value(benchmark_equivalence.get('missing_contract_count'))} |",
            f"| parallel baseline contract mismatches | {_format_report_value(benchmark_equivalence.get('baseline_parallel_contract_mismatch_count'))} |",
            f"| compared fields | {_format_report_value(benchmark_equivalence.get('compared_fields'))} |",
            "",
            "## Finalists",
            "",
            "| Trial | Candidate | Set | Selection | Confirmation | Deploy rank | Intervention | Quality validated | Accuracy | Accuracy/base | Search p95 | Deployment p95 | Max tokens | Iterations | Warmup | Latency/base | Throughput | Throughput/base | KD recovery | KD loss initial | KD loss final |",
            "| ---: | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in finalists:
        lines.append(
            "| {trial_number} | {candidate_id} | {membership} | {selection_reason} | {confirmation} | {deploy_rank} | {pruning_intervention} | {quality_validated} | {accuracy} | {accuracy_base} | {search_latency} | {deployment_latency} | {max_tokens} | {iterations} | {warmup_iterations} | {latency_base} | {throughput} | {throughput_base} | {kd_recovery} | {kd_initial} | {kd_final} |".format(
                trial_number=row["trial_number"],
                candidate_id=row["candidate_id"],
                membership=row["membership"],
                selection_reason=_format_report_value(row["selection_reason"]),
                confirmation=_format_report_value(row["selection_confirmation"]),
                deploy_rank=_format_report_value(row["deployment_confirmed_rank"]),
                pruning_intervention=row["pruning_intervention"],
                quality_validated=_format_report_value(row["quality_validated"]),
                accuracy=_format_report_value(row["accuracy"]),
                accuracy_base=_format_report_value(row["accuracy_proportion_of_baseline"]),
                search_latency=_format_report_value(row["search_latency_p95_seconds"]),
                deployment_latency=_format_report_value(row["deployment_latency_p95_seconds"]),
                max_tokens=_format_report_value(row["generation_max_tokens"]),
                iterations=_format_report_value(row["generation_benchmark_iterations"]),
                warmup_iterations=_format_report_value(row["generation_benchmark_warmup_iterations"]),
                latency_base=_format_report_value(row["latency_proportion_of_baseline"]),
                throughput=_format_report_value(row["throughput_tokens_per_second"]),
                throughput_base=_format_report_value(row["throughput_proportion_of_baseline"]),
                kd_recovery=_format_report_value(row["kd_knowledge_recovery_proportion"]),
                kd_initial=_format_report_value(row["kd_loss_initial"]),
                kd_final=_format_report_value(row["kd_loss_final"]),
            )
        )
    if not finalists:
        lines.append("| | | | No finalized finalists selected | | | | | | | | | | | | | | | | | | |")
    lines.extend(
        [
            "",
            "## Structural Materialization Validation",
            "",
            "| Trial | Candidate | Materialization | Latency claim ready | Max tokens | Iterations | Warmup | Search p95 | Deployment p50 | Deployment p95 | Throughput | Model loaded MB | Generation peak delta MB | Allocator peak MB | Load seconds | Calibration error |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in structural_validation:
        lines.append(
            "| {trial_number} | {candidate_id} | {width_materialization} | {latency_claim_ready} | {max_tokens} | {iterations} | {warmup_iterations} | {search_p95} | {deployment_p50} | {deployment_p95} | {throughput} | {model_loaded_memory} | {generation_peak_delta} | {gpu_memory} | {load_time} | {calibration_error} |".format(
                trial_number=row["trial_number"],
                candidate_id=row["candidate_id"],
                width_materialization=row["width_materialization"],
                latency_claim_ready=row["latency_claim_ready"],
                max_tokens=_format_report_value(row["generation_max_tokens"]),
                iterations=_format_report_value(row["generation_benchmark_iterations"]),
                warmup_iterations=_format_report_value(row["generation_benchmark_warmup_iterations"]),
                search_p95=_format_report_value(row["search_latency_p95_seconds"]),
                deployment_p50=_format_report_value(row["deployment_latency_p50_seconds"]),
                deployment_p95=_format_report_value(row["deployment_latency_p95_seconds"]),
                throughput=_format_report_value(row["deployment_tokens_per_second"]),
                model_loaded_memory=_format_report_value(row["deployment_gpu_memory_model_loaded_mb"]),
                generation_peak_delta=_format_report_value(row["deployment_gpu_memory_generation_peak_delta_mb"]),
                gpu_memory=_format_report_value(row["deployment_gpu_memory_peak_mb"]),
                load_time=_format_report_value(row["deployment_load_time_seconds"]),
                calibration_error=_format_report_value(row["latency_calibration_error_percent"]),
            )
        )
    if not structural_validation:
        lines.append("| | | No finalized materialized candidates | | | | | | | | | | | | |")
    lines.extend(
        [
            "",
            "## Search Throughput Diagnostics",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| timed search trials | {_format_report_value(search_throughput['timed_trial_count'])} |",
            f"| completed search trials | {_format_report_value(search_throughput['completed_count'])} |",
            f"| failed search trials | {_format_report_value(search_throughput['failed_count'])} |",
            f"| quality-gate rejects | {_format_report_value(search_throughput['quality_gate_rejection_count'])} |",
            f"| skipped search latency benchmarks | {_format_report_value(search_throughput['latency_skipped_count'])} |",
            f"| search wall-clock seconds | {_format_report_value(search_throughput['search_wall_clock_seconds'])} |",
            f"| worker active seconds | {_format_report_value(search_throughput['worker_wall_clock_total_seconds'])} |",
            f"| trial throughput per minute | {_format_report_value(search_throughput['trial_throughput_per_minute'])} |",
            f"| completed trial throughput per minute | {_format_report_value(search_throughput['completed_trial_throughput_per_minute'])} |",
            f"| worker utilization ratio | {_format_report_value(search_throughput['worker_utilization_ratio'])} |",
            f"| configured search parallelism | {_format_report_value(search_throughput['search_parallelism'])} |",
            f"| active workers | {_format_report_value(search_throughput['active_worker_count'])} |",
            f"| active GPUs | {_format_report_value(search_throughput['active_gpu_count'])} |",
            f"| max workers per GPU | {_format_report_value(search_throughput['max_workers_per_gpu'])} |",
            "",
            "| GPU | Workers | Trials | Completed | Failed | Skipped latency |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in search_worker_density:
        lines.append(
            "| {gpu} | {workers} | {trials} | {completed} | {failed} | {skipped} |".format(
                gpu=row["gpu_device"],
                workers=_format_report_value(row["worker_count"]),
                trials=_format_report_value(row["trial_count"]),
                completed=_format_report_value(row["completed_count"]),
                failed=_format_report_value(row["failed_count"]),
                skipped=_format_report_value(row["latency_skipped_count"]),
            )
        )
    if not search_worker_density:
        lines.append("| | 0 | 0 | 0 | 0 | 0 |")
    lines.extend(
        [
            "",
            "| Worker | GPU | Trials | Active seconds | Throughput/min | Skipped latency |",
            "| ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in search_worker_utilization:
        lines.append(
            "| {worker} | {gpu} | {trials} | {active} | {throughput} | {skipped} |".format(
                worker=row["worker_index"],
                gpu=row["gpu_device"],
                trials=_format_report_value(row["trial_count"]),
                active=_format_report_value(row["worker_wall_clock_seconds"]),
                throughput=_format_report_value(row["throughput_per_minute"]),
                skipped=_format_report_value(row["latency_skipped_count"]),
            )
        )
    if not search_worker_utilization:
        lines.append("| | | 0 | 0 | 0 | 0 |")
    lines.extend(
        [
            "",
            "## Latency Calibration Proportionality",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| health status | {_format_report_value(calibration_analysis['calibration_health_status'])} |",
            f"| health warning | {_format_report_value(calibration_analysis['calibration_health_warning'])} |",
            f"| weak calibration | {_format_report_value(calibration_analysis['weak_calibration'])} |",
            f"| health reasons | {_format_report_value(calibration_analysis['calibration_health_reasons'])} |",
            f"| deployment-confirmed ranking enabled | {_format_report_value(calibration_analysis['deployment_confirmed_finalist_ranking_enabled'])} |",
            f"| minimum relative-gap aligned rate | {_format_report_value(calibration_analysis['min_relative_gap_aligned_rate'])} |",
            f"| minimum directional agreement rate | {_format_report_value(calibration_analysis['min_directional_agreement_rate'])} |",
            f"| minimum R-squared | {_format_report_value(calibration_analysis['min_r_squared'])} |",
            f"| calibrated samples | {_format_report_value(calibration_analysis['sample_count'])} |",
            f"| calibrated pairs | {_format_report_value(calibration_analysis['pair_count'])} |",
            f"| relative gap threshold percentage points | {_format_report_value(calibration_analysis['relative_gap_threshold_percent_points'])} |",
            f"| relative-gap aligned pairs | {_format_report_value(calibration_analysis['relative_gap_aligned_pair_count'])} |",
            f"| relative-gap aligned rate | {_format_report_value(calibration_analysis['relative_gap_aligned_rate'])} |",
            f"| relative gap mean percentage points | {_format_report_value(calibration_analysis['relative_gap_mean_percent_points'])} |",
            f"| relative gap p50 percentage points | {_format_report_value(calibration_analysis['relative_gap_p50_percent_points'])} |",
            f"| relative gap p95 percentage points | {_format_report_value(calibration_analysis['relative_gap_p95_percent_points'])} |",
            f"| relative gap min percentage points | {_format_report_value(calibration_analysis['relative_gap_min_percent_points'])} |",
            f"| relative gap max percentage points | {_format_report_value(calibration_analysis['relative_gap_max_percent_points'])} |",
            f"| near-tie pairs | {_format_report_value(calibration_analysis['near_tie_pair_count'])} |",
            f"| near-tie pair rate | {_format_report_value(calibration_analysis['near_tie_pair_rate'])} |",
            f"| directional agreement rate | {_format_report_value(calibration_analysis['directional_agreement_rate'])} |",
            f"| rank correlation | {_format_report_value(calibration_analysis['rank_correlation'])} |",
            f"| Pearson correlation | {_format_report_value(calibration_analysis['pearson_correlation'])} |",
            f"| linear slope | {_format_report_value(calibration_analysis['linear_slope'])} |",
            f"| linear intercept | {_format_report_value(calibration_analysis['linear_intercept'])} |",
            f"| R-squared | {_format_report_value(calibration_analysis['r_squared'])} |",
            f"| mean absolute error seconds | {_format_report_value(calibration_analysis['mean_absolute_error_seconds'])} |",
            f"| mean absolute percentage error | {_format_report_value(calibration_analysis['mean_absolute_percentage_error'])} |",
            f"| practical interpretation | {_format_report_value(calibration_analysis['practical_interpretation'])} |",
            f"| directional interpretation | {_format_report_value(calibration_analysis['directional_interpretation'])} |",
            "",
            "## Quality Calibration Ordering",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| health status | {_format_report_value(quality_calibration_analysis['calibration_health_status'])} |",
            f"| health warning | {_format_report_value(quality_calibration_analysis['calibration_health_warning'])} |",
            f"| weak calibration | {_format_report_value(quality_calibration_analysis['weak_calibration'])} |",
            f"| health reasons | {_format_report_value(quality_calibration_analysis['calibration_health_reasons'])} |",
            f"| metric policy | {_format_report_value(quality_calibration_analysis['metric_policy'])} |",
            f"| calibrated samples | {_format_report_value(quality_calibration_analysis['sample_count'])} |",
            f"| calibrated pairs | {_format_report_value(quality_calibration_analysis['pair_count'])} |",
            f"| direction-comparable pairs | {_format_report_value(quality_calibration_analysis['direction_comparable_pair_count'])} |",
            f"| same-direction pairs | {_format_report_value(quality_calibration_analysis['same_direction_pair_count'])} |",
            f"| directional agreement rate | {_format_report_value(quality_calibration_analysis['directional_agreement_rate'])} |",
            f"| rank correlation | {_format_report_value(quality_calibration_analysis['rank_correlation'])} |",
            f"| minimum directional agreement rate | {_format_report_value(quality_calibration_analysis['min_directional_agreement_rate'])} |",
            f"| minimum rank correlation | {_format_report_value(quality_calibration_analysis['min_rank_correlation'])} |",
            f"| directional interpretation | {_format_report_value(quality_calibration_analysis['directional_interpretation'])} |",
        ]
    )
    lines.extend(
        [
            "",
            "## Adaptive Reject Learning",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| learning enabled | {_format_report_value(adaptive_reject['enabled'])} |",
            f"| pruning enabled | {_format_report_value(adaptive_reject['pruning_enabled'])} |",
            f"| minimum samples | {_format_report_value(adaptive_reject['min_samples'])} |",
            f"| confidence threshold | {_format_report_value(adaptive_reject['confidence_threshold'])} |",
            f"| max bias multiplier | {_format_report_value(adaptive_reject['max_bias_multiplier'])} |",
            f"| quality-gate rejects | {_format_report_value(adaptive_reject['total_quality_gate_rejections'])} |",
            f"| observed regions | {_format_report_value(adaptive_reject['observed_region_count'])} |",
            f"| biased regions | {_format_report_value(adaptive_reject['biased_region_count'])} |",
            f"| pruned regions | {_format_report_value(adaptive_reject['pruned_region_count'])} |",
            f"| interpretation | {_format_report_value(adaptive_reject['interpretation'])} |",
            "",
            "| Dimension | Region | Samples | Rejects | Reject rate | Action |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in adaptive_reject["highest_risk_regions"][:5]:
        lines.append(
            "| {dimension} | {region} | {samples} | {rejects} | {rate} | {action} |".format(
                dimension=row["dimension"],
                region=row["region"],
                samples=_format_report_value(row["sample_count"]),
                rejects=_format_report_value(row["reject_count"]),
                rate=_format_report_value(row["reject_rate"]),
                action=row["action"],
            )
        )
    if not adaptive_reject["highest_risk_regions"]:
        lines.append("| | | 0 | 0 | 0 | observe |")
    lines.extend(
        [
            "",
            "## Adaptive Search Weights",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| enabled | {_format_report_value(adaptive_search['enabled'])} |",
            f"| minimum samples | {_format_report_value(adaptive_search['min_samples'])} |",
            f"| reward weight | {_format_report_value(adaptive_search['reward_weight'])} |",
            f"| reject weight | {_format_report_value(adaptive_search['reject_weight'])} |",
            f"| exploration weight | {_format_report_value(adaptive_search['exploration_weight'])} |",
            f"| coverage weight | {_format_report_value(adaptive_search['coverage_weight'])} |",
            f"| observed regions | {_format_report_value(adaptive_search['observed_region_count'])} |",
            f"| damped regions | {_format_report_value(adaptive_search['damped_region_count'])} |",
            f"| boosted regions | {_format_report_value(adaptive_search['boosted_region_count'])} |",
            f"| interpretation | {_format_report_value(adaptive_search['interpretation'])} |",
            "",
            "| Dimension | Region | Samples | Pass rate | Reject rate | Best reward | Weight | Action |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in adaptive_search["distribution"][:8]:
        lines.append(
            "| {dimension} | {region} | {samples} | {pass_rate} | {reject_rate} | {best_reward} | {weight} | {action} |".format(
                dimension=row["dimension"],
                region=row["region"],
                samples=_format_report_value(row["sample_count"]),
                pass_rate=_format_report_value(row["pass_rate"]),
                reject_rate=_format_report_value(row["reject_rate"]),
                best_reward=_format_report_value(row["best_reward"]),
                weight=_format_report_value(row["current_weight"]),
                action=row["action"],
            )
        )
    if not adaptive_search["distribution"]:
        lines.append("| | | 0 | 0 | 0 | 0 | 1 | observe |")
    if failed_finalists:
        lines.extend(
            [
                "",
                "## Failed Finalists",
                "",
                "| Trial | Candidate | Set | Intervention | State | Stage | Classification | Category | Exception |",
                "| ---: | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in failed_finalists:
            lines.append(
                "| {trial_number} | {candidate_id} | {membership} | {pruning_intervention} | {state} | {stage} | {classification} | {category} | {exception} |".format(
                    trial_number=row["trial_number"],
                    candidate_id=row["candidate_id"],
                    membership=row["membership"],
                    pruning_intervention=row["pruning_intervention"],
                    state=row["state"],
                    stage=row["failure_stage"],
                    classification=row["failure_classification"],
                    category=row["failure_category"],
                    exception=_format_report_value(row["exception_message"]),
                )
            )
    lines.extend(
        [
            "",
            "## Quality Assessment",
            "",
            f"- Best quality retention: {_format_report_value(assessment['best_quality_retention_candidate_id'])}",
            f"- Best latency: {_format_report_value(assessment['best_latency_candidate_id'])}",
            f"- Best balanced: {_format_report_value(assessment['best_balanced_candidate_id'])}",
        ]
    )
    for note in assessment.get("notes", ()):
        lines.append(f"- {note}")
    if report.replay_metadata:
        lines.extend(
            [
                "",
                "## Replay",
                "",
                "| Field | Value |",
                "| --- | --- |",
                f"| source priority | {_format_report_value(report.replay_metadata.get('source_priority'))} |",
                f"| source type | {_format_report_value(report.replay_metadata.get('source_type'))} |",
                f"| source report | {_format_report_value(report.replay_metadata.get('source_report_path'))} |",
                f"| source run ID | {_format_report_value(report.replay_metadata.get('source_run_id'))} |",
                f"| selection mode | {_format_report_value(report.replay_metadata.get('selection_mode'))} |",
                f"| selected trial numbers | {_format_report_value(report.replay_metadata.get('selected_trial_numbers'))} |",
                f"| strict source config | {_format_report_value(report.replay_metadata.get('strict_source_config'))} |",
                f"| source config warnings | {_format_report_value(report.replay_metadata.get('source_config_warnings'))} |",
                f"| baseline decision | {_format_report_value(report.replay_metadata.get('baseline_decision'))} |",
                f"| user overrides | {_format_report_value(report.replay_metadata.get('user_overrides'))} |",
            ]
        )
    lines.extend(
        [
            "",
            "## Operational Summary",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| image reference | {_format_report_value(operational['image_reference'])} |",
            f"| run ID | {report.run_id} |",
            f"| MLflow experiment | {_format_report_value(report.mlflow_experiment_name)} |",
            f"| study | {report.study_name} |",
            f"| trials completed/failed | {report.completed_count}/{report.failed_count} |",
            f"| unique/duplicate candidates | {report.unique_candidate_count}/{report.duplicate_candidate_count} |",
            f"| duplicate-pruned rate | {_format_report_value(search_space_efficiency.get('duplicate_pruned_rate'))} |",
            f"| search-space efficiency warning | {_format_report_value(search_space_efficiency.get('warning'))} |",
            f"| search-space efficiency warning reasons | {_format_report_value(search_space_efficiency.get('warning_reasons'))} |",
            f"| finalist top-k / Pareto cap | {report.finalist_top_k}/{_format_report_value(report.pareto_finalist_top_k)} |",
            f"| finalist selection mode | {_format_report_value(report.finalist_selection_mode)} |",
            f"| objective priority mode | {_format_report_value(report.objective_priority_mode)} |",
            f"| objective quality target retention | {_format_report_value(report.objective_quality_target_retention)} |",
            f"| objective quality weight | {_format_report_value(report.objective_quality_weight)} |",
            f"| objective latency weight | {_format_report_value(report.objective_latency_weight)} |",
            f"| max loss regression | {_format_report_value(report.run_parameters.get('max_loss_regression'))} |",
            f"| heldout prompt count | {_format_report_value(report.run_parameters.get('heldout_prompt_count'))} |",
            f"| heldout prompt hash | {_format_report_value(report.run_parameters.get('heldout_prompt_hash'))} |",
            f"| KD mode / epochs | {report.kd_mode}/{report.kd_epochs} |",
            f"| search GPUs / parallelism | {','.join(report.search_gpu_devices)}/{report.search_parallelism} |",
            f"| search workers per GPU | {report.search_workers_per_gpu} |",
            f"| effective search worker assignments | {_format_report_value(list(search_assignments))} |",
            f"| search worker GPU density | {_format_report_value(search_density)} |",
            f"| baseline GPUs / parallelism | {','.join(report.baseline_gpu_devices)}/{report.baseline_max_parallelism} |",
            f"| benchmark GPUs / parallelism | {','.join(report.benchmark_gpu_devices)}/{report.benchmark_max_parallelism} |",
            f"| benchmark isolation mode / interval / sample rate | {benchmark_isolation_mode}/{report.benchmark_isolation_interval_trials}/{report.benchmark_isolation_sample_rate} |",
            f"| KD GPUs / finalist materialization parallelism | {','.join(report.kd_gpu_devices)}/{report.finalist_materialization_parallelism} |",
            "",
            "## Width Search Materialization Policy",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| policy | {_format_report_value(report.width_search_parameters.get('width_materialization_policy'))} |",
            f"| dense fallback allowed | {_format_report_value(report.run_parameters.get('allow_width_dense_fallback'))} |",
            f"| width search mode | {_format_report_value(report.width_search_parameters.get('width_group_search_mode'))} |",
            f"| recipe bundle catalog size | {_format_report_value(bundle_summary.get('bundle_count'))} |",
            f"| recipe bundle trait count | {_format_report_value(bundle_summary.get('trait_count'))} |",
            f"| recipe bundle context count | {_format_report_value(bundle_summary.get('context_count'))} |",
            f"| recipe bundle discovered / post-stratum choices | {_format_report_value(bundle_summary.get('discovered_choice_count'))}/{_format_report_value(bundle_summary.get('post_stratum_candidate_count'))} |",
            f"| recipe bundle seed | {_format_report_value(bundle_summary.get('seed'))} |",
            f"| recipe bundle target / hard cap | {_format_report_value(bundle_summary.get('target'))}/{_format_report_value(bundle_summary.get('hard_cap'))} |",
            f"| recipe bundle target reached | {_format_report_value(bundle_summary.get('catalog_target_reached'))} |",
            f"| estimated search-space size | {_format_report_value(search_space_efficiency.get('estimated_search_space_size'))} |",
            f"| unique candidate rate | {_format_report_value(search_space_efficiency.get('unique_candidate_rate'))} |",
            f"| minimum capacity multiplier | {_format_report_value(search_space_efficiency.get('min_capacity_multiplier'))} |",
            f"| recipe bundle per-stratum limit | {_format_report_value(bundle_summary.get('per_stratum_limit'))} |",
            f"| recipe bundle ranked selection | {_format_report_value(bundle_summary.get('ranked_selection_enabled'))} |",
            f"| uniform attention enabled | {_format_report_value(report.width_search_parameters.get('uniform_attention_width_pruning_enabled'))} |",
            f"| uniform attention availability | {_format_report_value(uniform_attention_summary.get('availability_status'))} |",
            f"| uniform attention heads removed per layer | {_format_report_value(report.width_search_parameters.get('uniform_attention_heads_removed_per_layer'))} |",
            f"| uniform attention mode | {_format_report_value(uniform_attention_summary.get('attention_width_mode'))} |",
            f"| uniform attention query heads per KV | {_format_report_value(uniform_attention_summary.get('attention_query_heads_per_kv'))} |",
            f"| uniform attention materializable units | {_format_report_value(uniform_attention_summary.get('attention_materializable_unit_count'))} |",
            f"| uniform attention filtered choices | {_format_report_value(uniform_attention_summary.get('filtered_choice_count'))} |",
            f"| uniform attention materialization safe | {_format_report_value(uniform_attention_summary.get('materialization_safe'))} |",
            f"| uniform attention skipped reasons | {_format_report_value(uniform_attention_summary.get('skipped'))} |",
            f"| global MLP generated choices | {_format_report_value(width_filter_summary.get('global_mlp_generated_choice_count'))} |",
            f"| global MLP layer count | {_format_report_value(global_mlp_summary.get('layer_count'))} |",
            f"| global MLP rank count | {_format_report_value(global_mlp_summary.get('rank_count'))} |",
            f"| global MLP skipped reasons | {_format_report_value(global_mlp_summary.get('skipped'))} |",
            f"| layer-local attention enabled | {_format_report_value(report.width_search_parameters.get('layer_local_attention_width_pruning_enabled'))} |",
            f"| layer-local attention availability | {_format_report_value(layer_local_attention_summary.get('availability_status'))} |",
            f"| layer-local attention generated choices | {_format_report_value(width_filter_summary.get('layer_local_attention_generated_choice_count'))} |",
            f"| layer-local attention mode | {_format_report_value(layer_local_attention_summary.get('attention_width_mode'))} |",
            f"| layer-local attention query heads per KV | {_format_report_value(layer_local_attention_summary.get('attention_query_heads_per_kv'))} |",
            f"| layer-local attention materializable units | {_format_report_value(layer_local_attention_summary.get('attention_materializable_unit_count'))} |",
            f"| layer-local attention filtered choices | {_format_report_value(layer_local_attention_summary.get('filtered_choice_count'))} |",
            f"| layer-local attention materialization safe | {_format_report_value(layer_local_attention_summary.get('materialization_safe'))} |",
            f"| layer-local attention skipped reasons | {_format_report_value(layer_local_attention_summary.get('skipped'))} |",
            f"| max groups per trial | {_format_report_value(report.width_search_parameters.get('width_group_max_groups_per_trial'))} |",
            f"| max groups per trial by target | {_format_report_value(report.width_search_parameters.get('width_group_max_groups_per_trial_by_target'))} |",
            f"| raw group choices | {_format_report_value(width_filter_summary.get('raw_choice_count'))} |",
            f"| filtered group choices | {_format_report_value(width_filter_summary.get('filtered_choice_count'))} |",
            f"| excluded group choices | {_format_report_value(width_filter_summary.get('excluded_choice_count'))} |",
            f"| counts by target | {_format_report_value(width_filter_summary.get('filtered_counts_by_target'))} |",
            f"| excluded reasons | {_format_report_value(width_filter_summary.get('excluded_reasons'))} |",
            "",
            "## Attention Width Mode Outcomes",
            "",
            "| Mode | Samples | Passes | Rejects | Pruned | Pass rate | Reject rate | Finalists | Materialized | Best reward | Materialization modes |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in _attention_width_mode_outcome_summary(report):
        lines.append(
            "| {mode} | {samples} | {passes} | {rejects} | {pruned} | {pass_rate} | {reject_rate} | {finalists} | {materialized} | {best_reward} | {materialization_modes} |".format(
                mode=row["mode"],
                samples=_format_report_value(row["sample_count"]),
                passes=_format_report_value(row["pass_count"]),
                rejects=_format_report_value(row["reject_count"]),
                pruned=_format_report_value(row["pruned_count"]),
                pass_rate=_format_report_value(row["pass_rate"]),
                reject_rate=_format_report_value(row["reject_rate"]),
                finalists=_format_report_value(row["finalist_count"]),
                materialized=_format_report_value(row["materialized_count"]),
                best_reward=_format_report_value(row["best_reward"]),
                materialization_modes=_format_report_value(row["materialization_modes"]),
            )
        )
    if not _attention_width_mode_outcome_summary(report):
        lines.append("| | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | |")
    lines.extend(
        [
            "",
            "## Exit Decision",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| exit code | {_format_report_value(exit_decision.get('exit_code'))} |",
            f"| reason | {_format_report_value(exit_decision.get('reason'))} |",
            f"| stop reason | {_format_report_value(exit_decision.get('stop_reason', report.stop_reason))} |",
            f"| success stop reason | {_format_report_value(exit_decision.get('success_stop_reason'))} |",
            f"| classified failures | {_format_report_value(exit_decision.get('classified_failure_count'))} |",
            f"| unclassified failures | {_format_report_value(exit_decision.get('unclassified_failure_count'))} |",
            f"| fail hard on candidate failures | {_format_report_value(report.fail_hard_on_candidate_failures)} |",
            "",
            "## Stage Timing",
            "",
            "| Stage | Count | Total seconds | Mean seconds | P95 seconds |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, stats in (
        ("quality search", timing["quality_search"]),
        ("finalist materialization", timing["finalist_materialization_seconds"]),
        ("KD", timing["kd_seconds"]),
        ("finalist latency benchmark", timing["finalist_latency_benchmark_seconds"]),
        ("finalist tinyBenchmarks", timing["finalist_tinybenchmarks_seconds"]),
    ):
        lines.append(
            f"| {label} | {_format_report_value(stats['count'])} | {_format_report_value(stats['total_seconds'])} | {_format_report_value(stats['mean_seconds'])} | {_format_report_value(stats['p95_seconds'])} |"
        )
    lines.append(f"| total wall clock | 1 | {_format_report_value(timing['total_wall_clock_seconds'])} | | |")
    lines.append("")
    return "\n".join(lines)


def _format_report_value(value: object) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)



def _validate_config(config: QwenMultiObjectiveConfig) -> None:
    if config.trial_count <= 0:
        raise ValueError("trial_count must be positive")
    if not config.tinybenchmarks_tasks:
        raise ValueError("tinybenchmarks_tasks cannot be empty")
    if config.benchmark_iterations <= 0:
        raise ValueError("benchmark_iterations must be positive")
    if config.benchmark_max_new_tokens <= 0:
        raise ValueError("benchmark_max_new_tokens must be positive")
    if config.benchmark_prompt_batch_size <= 0:
        raise ValueError("benchmark_prompt_batch_size must be positive")
    if config.quality_proxy_batch_size <= 0:
        raise ValueError("quality_proxy_batch_size must be positive")
    if config.max_loss_regression < 0.0:
        raise ValueError("max_loss_regression must be non-negative")
    if config.prompt_source not in PROMPT_SOURCES:
        raise ValueError("prompt_source must be one of prompt_file, tinybenchmarks")
    if config.prompt_source == PROMPT_SOURCE_PROMPT_FILE and config.heldout_prompt_file is None:
        raise ValueError("heldout_prompt_file is required when prompt_source=prompt_file")
    if config.prompt_source == PROMPT_SOURCE_TINYBENCHMARKS and not config.tinybenchmarks_split_datasets:
        raise ValueError("tinybenchmarks_split_datasets is required when prompt_source=tinybenchmarks")
    if config.search_benchmark_iterations is not None and config.search_benchmark_iterations <= 0:
        raise ValueError("search_benchmark_iterations must be positive")
    if config.search_benchmark_warmup_iterations is not None and config.search_benchmark_warmup_iterations < 0:
        raise ValueError("search_benchmark_warmup_iterations must be non-negative")
    if config.search_benchmark_max_new_tokens is not None and config.search_benchmark_max_new_tokens <= 0:
        raise ValueError("search_benchmark_max_new_tokens must be positive")
    if config.benchmark_torch_dtype not in BENCHMARK_TORCH_DTYPES:
        raise ValueError(f"benchmark_torch_dtype must be one of {', '.join(BENCHMARK_TORCH_DTYPES)}")
    if config.benchmark_data_sharding_mode not in BENCHMARK_DATA_SHARDING_MODES:
        raise ValueError(f"benchmark_data_sharding_mode must be one of {', '.join(BENCHMARK_DATA_SHARDING_MODES)}")
    _parse_benchmark_isolation_mode(config.benchmark_isolation_mode)
    if config.benchmark_isolation_interval_trials <= 0:
        raise ValueError("benchmark_isolation_interval_trials must be positive")
    if not 0.0 <= config.benchmark_isolation_sample_rate <= 1.0:
        raise ValueError("benchmark_isolation_sample_rate must be in [0.0, 1.0]")
    if config.objective_priority_mode not in OBJECTIVE_PRIORITY_MODES:
        raise ValueError(f"objective_priority_mode must be one of {', '.join(OBJECTIVE_PRIORITY_MODES)}")
    if config.objective_quality_target_retention is not None and config.objective_quality_target_retention <= 0.0:
        raise ValueError("objective_quality_target_retention must be positive when set")
    if config.objective_quality_weight <= 0.0:
        raise ValueError("objective_quality_weight must be positive")
    if config.objective_latency_weight <= 0.0:
        raise ValueError("objective_latency_weight must be positive")
    if config.baseline_reuse_mismatch_policy not in BASELINE_REUSE_MISMATCH_POLICIES:
        raise ValueError(f"baseline_reuse_mismatch_policy must be one of {', '.join(BASELINE_REUSE_MISMATCH_POLICIES)}")
    if config.search_parallelism <= 0:
        raise ValueError("search_parallelism must be positive")
    if config.search_workers_per_gpu <= 0:
        raise ValueError("search_workers_per_gpu must be positive")
    if (
        config.search_space_efficiency_duplicate_pruned_rate_warning < 0.0
        or config.search_space_efficiency_duplicate_pruned_rate_warning > 1.0
    ):
        raise ValueError("search_space_efficiency_duplicate_pruned_rate_warning must be between 0 and 1")
    if config.search_space_efficiency_min_capacity_multiplier <= 0.0:
        raise ValueError("search_space_efficiency_min_capacity_multiplier must be positive")
    if config.baseline_max_parallelism <= 0:
        raise ValueError("baseline_max_parallelism must be positive")
    if config.benchmark_max_parallelism <= 0:
        raise ValueError("benchmark_max_parallelism must be positive")
    if config.finalist_materialization_parallelism <= 0:
        raise ValueError("finalist_materialization_parallelism must be positive")
    _validate_benchmark_gpu_devices(config.search_gpu_devices)
    _validate_benchmark_gpu_devices(config.baseline_gpu_devices)
    _validate_benchmark_gpu_devices(config.benchmark_gpu_devices)
    _validate_benchmark_gpu_devices(config.kd_gpu_devices)
    if config.finalist_top_k < 0:
        raise ValueError("finalist_top_k cannot be negative")
    if config.finalist_selection_mode not in FINALIST_SELECTION_MODES:
        raise ValueError(f"finalist_selection_mode must be one of {', '.join(FINALIST_SELECTION_MODES)}")
    if config.latency_calibration_count < 0:
        raise ValueError("latency_calibration_count cannot be negative")
    if config.latency_calibration_pct_gap_threshold < 0:
        raise ValueError("latency_calibration_pct_gap_threshold cannot be negative")
    if not 0 <= config.latency_calibration_min_relative_gap_aligned_rate <= 1:
        raise ValueError("latency_calibration_min_relative_gap_aligned_rate must be between 0 and 1")
    if not 0 <= config.latency_calibration_min_directional_agreement_rate <= 1:
        raise ValueError("latency_calibration_min_directional_agreement_rate must be between 0 and 1")
    if config.latency_calibration_min_r_squared < 0:
        raise ValueError("latency_calibration_min_r_squared cannot be negative")
    if config.width_materialization_policy not in WIDTH_MATERIALIZATION_POLICIES:
        raise ValueError(f"width_materialization_policy must be one of {', '.join(WIDTH_MATERIALIZATION_POLICIES)}")
    if config.search_space.width_group_search_mode not in WIDTH_GROUP_SEARCH_MODES:
        raise ValueError(f"width_group_search_mode must be one of {', '.join(WIDTH_GROUP_SEARCH_MODES)}")
    if any(count <= 0 for count in config.uniform_attention_heads_removed_per_layer):
        raise ValueError("uniform_attention_heads_removed_per_layer must be positive")
    if config.checkpoint_interval_trials < 0:
        raise ValueError("checkpoint_interval_trials cannot be negative")
    if config.checkpoint_interval_seconds < 0:
        raise ValueError("checkpoint_interval_seconds cannot be negative")
    if config.checkpoint_top_k < 0:
        raise ValueError("checkpoint_top_k cannot be negative")
    if config.checkpoint_retention_limit < 0:
        raise ValueError("checkpoint_retention_limit cannot be negative")
    if config.checkpoint_selection_mode not in CHECKPOINT_SELECTION_MODES:
        raise ValueError(f"checkpoint_selection_mode must be one of {', '.join(CHECKPOINT_SELECTION_MODES)}")
    if (
        config.checkpoint_materialization_enabled
        and config.checkpoint_interval_trials == 0
        and config.checkpoint_interval_seconds == 0
    ):
        raise ValueError("checkpoint materialization requires a trial or seconds interval")
    if config.min_free_disk_gb < 0:
        raise ValueError("min_free_disk_gb cannot be negative")
    if config.adaptive_reject_min_samples <= 0:
        raise ValueError("adaptive_reject_min_samples must be positive")
    if not 0.0 <= config.adaptive_reject_confidence_threshold <= 1.0:
        raise ValueError("adaptive_reject_confidence_threshold must be in [0.0, 1.0]")
    if not 0.0 <= config.adaptive_reject_max_bias_multiplier <= 1.0:
        raise ValueError("adaptive_reject_max_bias_multiplier must be in [0.0, 1.0]")
    if config.adaptive_search_weight_min_samples <= 0:
        raise ValueError("adaptive_search_weight_min_samples must be positive")
    if config.adaptive_search_weight_hard_prune_min_samples <= 0:
        raise ValueError("adaptive_search_weight_hard_prune_min_samples must be positive")
    if not 0.0 <= config.adaptive_search_weight_hard_prune_reject_rate <= 1.0:
        raise ValueError("adaptive_search_weight_hard_prune_reject_rate must be in [0.0, 1.0]")
    if config.adaptive_search_weight_min_weight < 0.0:
        raise ValueError("adaptive_search_weight_min_weight cannot be negative")
    if config.adaptive_search_weight_max_weight < config.adaptive_search_weight_min_weight:
        raise ValueError("adaptive_search_weight_max_weight cannot be less than min weight")
    unknown_adaptive_dimensions = sorted(
        set(config.adaptive_search_weight_dimensions) - set(ADAPTIVE_SEARCH_WEIGHT_DEFAULT_DIMENSIONS)
    )
    if unknown_adaptive_dimensions:
        raise ValueError(f"unknown adaptive_search_weight_dimensions: {','.join(unknown_adaptive_dimensions)}")
    if config.min_duration_seconds is not None and config.min_duration_seconds < 0:
        raise ValueError("min_duration_seconds cannot be negative")
    if config.max_deadline_trials <= 0:
        raise ValueError("max_deadline_trials must be positive")
    if config.search_space.depth_layer_min > config.search_space.depth_layer_max:
        raise ValueError("depth_layer_min cannot exceed depth_layer_max")
    if not config.search_space.depth_layer_counts:
        raise ValueError("depth_layer_counts cannot be empty")
    available_depth_layers = config.search_space.depth_layer_max - config.search_space.depth_layer_min + 1
    if any(count <= 0 for count in config.search_space.depth_layer_counts):
        raise ValueError("depth_layer_counts must be positive")
    if any(count > available_depth_layers for count in config.search_space.depth_layer_counts):
        raise ValueError("depth_layer_counts cannot exceed available depth layer count")
    if not config.search_space.width_keep_ratios:
        raise ValueError("width_keep_ratios cannot be empty")
    if any(ratio <= 0.0 or ratio > 1.0 for ratio in _all_width_keep_ratios(config.search_space)):
        raise ValueError("width_keep_ratios must be in (0.0, 1.0]")
    if not config.search_space.width_targets:
        raise ValueError("width_targets cannot be empty")
    configured_target_ratios = set(config.search_space.width_keep_ratios_by_target)
    unknown_ratio_targets = sorted(configured_target_ratios - set(config.search_space.width_targets))
    if unknown_ratio_targets:
        raise ValueError(f"width_keep_ratios_by_target contains unknown width targets: {unknown_ratio_targets}")
    if config.search_space.width_group_max_groups_per_trial <= 0:
        raise ValueError("width_group_max_groups_per_trial must be positive")
    if config.search_space.width_recipe_bundle_catalog_seed < 0:
        raise ValueError("width_recipe_bundle_catalog_seed cannot be negative")
    if config.search_space.width_recipe_bundle_catalog_target <= 0:
        raise ValueError("width_recipe_bundle_catalog_target must be positive")
    if config.search_space.width_recipe_bundle_catalog_hard_cap <= 0:
        raise ValueError("width_recipe_bundle_catalog_hard_cap must be positive")
    if config.search_space.width_recipe_bundle_catalog_target > config.search_space.width_recipe_bundle_catalog_hard_cap:
        raise ValueError("width_recipe_bundle_catalog_target cannot exceed width_recipe_bundle_catalog_hard_cap")
    if config.search_space.width_recipe_bundle_per_stratum_limit <= 0:
        raise ValueError("width_recipe_bundle_per_stratum_limit must be positive")
    unknown_cap_targets = sorted(
        set(config.search_space.width_group_max_groups_per_trial_by_target) - set(config.search_space.width_targets)
    )
    if unknown_cap_targets:
        raise ValueError(f"width_group_max_groups_per_trial_by_target contains unknown width targets: {unknown_cap_targets}")
    if any(count < 0 for count in config.search_space.width_group_max_groups_per_trial_by_target.values()):
        raise ValueError("width_group_max_groups_per_trial_by_target counts cannot be negative")
    if config.width_group_score_strategy not in ("none", "weight_magnitude"):
        raise ValueError("width_group_score_strategy must be one of none, weight_magnitude")
    if config.width_group_score_top_k_per_bucket is not None and config.width_group_score_top_k_per_bucket <= 0:
        raise ValueError("width_group_score_top_k_per_bucket must be positive when set")
    if config.width_group_discovery_cache_mode not in DISCOVERY_CACHE_MODES:
        raise ValueError(f"width_group_discovery_cache_mode must be one of {', '.join(DISCOVERY_CACHE_MODES)}")
    _parse_discovery_order(config.width_group_discovery_order)
    if (
        config.search_space.width_group_layer_min is not None
        and config.search_space.width_group_layer_max is not None
        and config.search_space.width_group_layer_min > config.search_space.width_group_layer_max
    ):
        raise ValueError("width_group_layer_min cannot exceed width_group_layer_max")
    if config.search_space.width_group_ids and config.search_space.width_group_choices:
        known_group_ids = {choice.group_id for choice in config.search_space.width_group_choices}
        missing = tuple(group_id for group_id in config.search_space.width_group_ids if group_id not in known_group_ids)
        if missing:
            raise ValueError(f"unknown width_group_ids not present in width group choices: {', '.join(missing)}")
    if _structured_width_sampling_enabled(config.search_space):
        if not _structured_width_target_choices(config.search_space):
            raise ValueError("structured width group sampling has no enabled target families")
        if _search_space_size(config.search_space) <= 0:
            raise ValueError("structured width group search space is empty")
        _validate_categorical_width_recipe_contexts(config.search_space)
    if config.materialization_policy not in MATERIALIZATION_POLICIES:
        raise ValueError(f"materialization_policy must be one of {', '.join(MATERIALIZATION_POLICIES)}")
    if config.per_trial_deployment_benchmark_mode not in PER_TRIAL_DEPLOYMENT_BENCHMARK_MODES:
        raise ValueError(
            "per_trial_deployment_benchmark_mode must be one of "
            f"{', '.join(PER_TRIAL_DEPLOYMENT_BENCHMARK_MODES)}"
        )
    if config.per_trial_quality_gate_stage and config.per_trial_quality_gate_stage not in PER_TRIAL_QUALITY_GATE_STAGES:
        raise ValueError(
            "per_trial_quality_gate_stage must be empty or one of "
            f"{', '.join(PER_TRIAL_QUALITY_GATE_STAGES)}"
        )
    if config.deferred_benchmark_objective_latency_source not in DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCES:
        raise ValueError(
            "deferred_benchmark_objective_latency_source must be one of "
            f"{', '.join(DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCES)}"
        )
    if config.per_trial_optimizer_latency_source not in PER_TRIAL_OPTIMIZER_LATENCY_SOURCES:
        raise ValueError(
            "per_trial_optimizer_latency_source must be one of "
            f"{', '.join(PER_TRIAL_OPTIMIZER_LATENCY_SOURCES)}"
        )
    if config.materialized_probe_benchmark_iterations is not None and config.materialized_probe_benchmark_iterations <= 0:
        raise ValueError("materialized_probe_benchmark_iterations must be positive")
    if (
        config.materialized_probe_benchmark_warmup_iterations is not None
        and config.materialized_probe_benchmark_warmup_iterations < 0
    ):
        raise ValueError("materialized_probe_benchmark_warmup_iterations must be non-negative")
    if config.materialized_probe_max_new_tokens is not None and config.materialized_probe_max_new_tokens <= 0:
        raise ValueError("materialized_probe_max_new_tokens must be positive")
    if config.kd_mode not in KD_MODES:
        raise ValueError(f"kd_mode must be one of {', '.join(KD_MODES)}")
    if config.kd_epochs <= 0:
        raise ValueError("kd_epochs must be positive")
    if config.kd_mlflow_log_interval <= 0:
        raise ValueError("kd_mlflow_log_interval must be positive")
    if config.kd_mlflow_log_interval > KD_MLFLOW_LOG_INTERVAL_MAX:
        raise ValueError(f"kd_mlflow_log_interval cannot exceed {KD_MLFLOW_LOG_INTERVAL_MAX}")
    if config.kd_device_strategy not in KD_DEVICE_STRATEGIES:
        raise ValueError(f"kd_device_strategy must be one of {', '.join(KD_DEVICE_STRATEGIES)}")
    if config.kd_optimizer not in KD_OPTIMIZERS:
        raise ValueError(f"kd_optimizer must be one of {', '.join(KD_OPTIMIZERS)}")


def _ensure_min_free_disk(path: Path, min_free_disk_gb: float) -> None:
    free_gb = _free_disk_gb(path)
    if free_gb >= min_free_disk_gb:
        return
    payload = {
        "schema_version": "qwen-disk-guard-failure-v1",
        "path": str(path),
        "free_disk_gb": round(free_gb, 3),
        "min_free_disk_gb": min_free_disk_gb,
        "failure_mode": "free_disk_below_threshold",
    }
    path.mkdir(parents=True, exist_ok=True)
    (path / "qwen-disk-guard-failure.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    raise RuntimeError(
        f"free_disk_below_threshold: {free_gb:.3f} GiB available at {path}; "
        f"requires at least {min_free_disk_gb:.3f} GiB"
    )


def _free_disk_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def _emit_optimizer_stage(stage: str, state: str, config: QwenMultiObjectiveConfig, **fields: object) -> None:
    payload = {
        "event": "qwen_optimizer_stage",
        "run_id": config.run_id,
        "stage": stage,
        "state": state,
        "materialization_policy": config.materialization_policy,
        **fields,
    }
    print(json.dumps(payload, sort_keys=True), file=sys.stderr, flush=True)


def _trial_failure_details(
    config: QwenMultiObjectiveConfig,
    *,
    trial_number: int,
    candidate_id: str,
    params: Mapping[str, object],
    recipe: Mapping[str, object],
    stage: str,
    exc: Exception,
) -> dict[str, object]:
    classification, category = _classify_trial_failure(str(exc), stage=stage)
    pruning = dict(recipe.get("pruning", {}))
    return {
        "schema_version": "qwen-trial-failure-v1",
        "classification": classification,
        "category": category,
        "stage": stage,
        "run_id": config.run_id,
        "trial_number": trial_number,
        "candidate_id": candidate_id,
        "recipe_id": str(params.get("recipe_id", "")),
        "depth_layers": list(_depth_layers_from_params(params)),
        "width_target_family": pruning.get("width_target_family"),
        "width_layer_index": pruning.get("width_layer_index"),
        "width_group_slots_enabled": pruning.get("width_group_slots_enabled"),
        "width_group_slot_count": pruning.get("width_group_slot_count"),
        "width_group_slots": pruning.get("width_group_slots"),
        "width_group_count": pruning.get("width_group_count"),
        "width_group_ids": list(pruning.get("width_group_ids", [])),
        "width_keep_ratio": pruning.get("width_keep_ratio"),
        "width_keep_ratio_source": pruning.get("width_keep_ratio_source"),
        "width_keep_ratio_target_family": pruning.get("width_keep_ratio_target_family"),
        "width_targets": list(pruning.get("width_targets", [])),
        "width_prune_ratio_requested": pruning.get("width_prune_ratio_requested"),
        "width_budget_target_affected_channels": pruning.get("width_budget_target_affected_channels"),
        "width_budget_target_group_count": pruning.get("width_budget_target_group_count"),
        "width_budget_realized_group_count": pruning.get("width_budget_realized_group_count"),
        "width_budget_realized_affected_channels": pruning.get("width_budget_realized_affected_channels"),
        "width_budget_cap_applied": pruning.get("width_budget_cap_applied"),
        "exception_type": type(exc).__name__,
        "exception_message": str(exc),
        "traceback": traceback.format_exc()[-4000:],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _classify_trial_failure(message: str, *, stage: str) -> tuple[str, str]:
    normalized = message.lower()
    if "quality_gate_rejected" in normalized:
        return "quality_gate_rejection", "quality_gate"
    if "accepted_candidate_missing" in normalized:
        return "quality_result_inconsistent", "quality_gate"
    if stage == "quality_search":
        model_optimization_markers = (
            "cuda_unavailable",
            "cuda out of memory",
            "qwen_load_failed",
            "missing_local_model_files",
            "resident_quality_runtime_init_failed",
            "model_load",
            "model load",
            "connection",
            "timeout",
            "timed out",
            "file not found",
            "permission denied",
            "ioerror",
            "oserror",
        )
        pruning_runtime_markers = (
            "mat1 and mat2 shapes",
            "shape mismatch",
            "shapes cannot",
            "size mismatch",
            "sizes must match",
            "dimension mismatch",
            "dimensions must match",
            "index out of bounds",
            "invalid pruning",
            "pruning mask",
            "mask shape",
            "width_group",
            "width group",
            "width-group",
            "tensor surgery",
        )
        if any(marker in normalized for marker in model_optimization_markers):
            return "model_optimization_runtime_failure", "model_optimization_runtime"
        if any(marker in normalized for marker in pruning_runtime_markers):
            return "pruning_runtime_exception", "pruning_runtime"
        return "model_optimization_runtime_failure", "model_optimization_runtime"
    if stage == "materialization" or "materialization_failed" in normalized:
        return "materialization_failure", "materialization"
    if stage == "tinybenchmarks" or "tinybenchmarks" in normalized:
        return "tinybenchmarks_failure", "tinybenchmarks"
    if stage == "kd":
        return "kd_failure", "kd"
    if stage == "benchmark":
        return "benchmark_failure", "benchmark"
    return "trial_runtime_failure", "runtime"


def _trial_status_tags(
    *,
    state: str,
    failure_details: Mapping[str, object] | None = None,
) -> dict[str, str]:
    failed = state.upper() == "FAIL"
    tags = {
        "slm.trial.state": state.upper(),
        "slm.trial.failed": str(failed).lower(),
    }
    if failure_details:
        tags["slm.failure.classification"] = str(failure_details.get("classification", "unknown_failure"))
        tags["slm.failure.category"] = str(failure_details.get("category", "unknown"))
        tags["slm.failure.stage"] = str(failure_details.get("stage", ""))
    return tags


def _summary_run_status(report: QwenMultiObjectiveReport) -> str:
    if report.failed_count > 0:
        return "completed_with_failures"
    return "completed"


def _trial_failure_metrics(details: Mapping[str, object]) -> dict[str, float]:
    classification = str(details.get("classification", "trial_runtime_failure"))
    category = str(details.get("category", "runtime"))
    return {
        "failure.count": 1.0,
        f"failure.classification.{classification}": 1.0,
        f"failure.category.{category}": 1.0,
        "failure.quality_gate_rejection": 1.0 if classification == "quality_gate_rejection" else 0.0,
        "failure.pruning_runtime_exception": 1.0 if classification == "pruning_runtime_exception" else 0.0,
    }


def _emit_trial_failure_event(config: QwenMultiObjectiveConfig, details: Mapping[str, object]) -> None:
    payload = {
        "event": "qwen_trial_failure",
        "run_id": config.run_id,
        "trial_number": details.get("trial_number"),
        "candidate_id": details.get("candidate_id"),
        "recipe_id": details.get("recipe_id"),
        "stage": details.get("stage"),
        "classification": details.get("classification"),
        "category": details.get("category"),
        "width_target_family": details.get("width_target_family"),
        "width_layer_index": details.get("width_layer_index"),
        "width_group_count": details.get("width_group_count"),
        "width_group_ids": details.get("width_group_ids"),
        "width_budget_target_affected_channels": details.get("width_budget_target_affected_channels"),
        "width_budget_realized_affected_channels": details.get("width_budget_realized_affected_channels"),
        "width_budget_cap_applied": details.get("width_budget_cap_applied"),
        "exception_type": details.get("exception_type"),
        "exception_message": details.get("exception_message"),
    }
    print(json.dumps(payload, sort_keys=True), file=sys.stderr, flush=True)
    if details.get("classification") == "pruning_runtime_exception":
        pruning_payload = dict(payload)
        pruning_payload["event"] = "qwen_pruning_runtime_exception"
        print(json.dumps(pruning_payload, sort_keys=True), file=sys.stderr, flush=True)


def _candidate_recipe(
    candidate_id: str,
    params: Mapping[str, object],
    config: QwenMultiObjectiveConfig,
    *,
    architecture: Mapping[str, object] | None = None,
) -> dict[str, object]:
    depth_layers = _depth_layers_from_params(params)
    architecture = architecture or {}
    return {
        "schema_version": "qwen-candidate-recipe-v1",
        "candidate_id": candidate_id,
        "architecture_hash": architecture.get("hash", ""),
        "architecture_hash_suffix": architecture.get("hash_suffix", ""),
        "architecture_descriptor": dict(architecture.get("descriptor", {})),
        "base_model_id": config.model_id,
        "local_files_only": config.local_files_only,
        "materialization_policy": config.materialization_policy,
        "pruning": {
            "depth_layers": list(depth_layers),
            "removed_layer_count": len(depth_layers),
            "width_keep_ratio": float(params["width_keep_ratio"]),
            "width_keep_ratio_source": str(params.get("width_keep_ratio_source", "global")),
            "width_keep_ratio_target_family": params.get("width_keep_ratio_target_family"),
            "width_keep_ratio_by_target": dict(params.get("width_keep_ratio_by_target", {})),
            "width_targets": [str(target) for target in params["width_targets"]],
            "width_structured": bool(params.get("width_structured", False)),
            "width_group_search_mode": str(params.get("width_group_search_mode", "")),
            "width_recipe_bundle_id": params.get("width_recipe_bundle_id"),
            "width_recipe_trait_key": params.get("width_recipe_trait_key"),
            "width_recipe_context": params.get("width_recipe_context"),
            "width_recipe_target_family": params.get("width_recipe_target_family"),
            "width_recipe_layer_bucket": params.get("width_recipe_layer_bucket"),
            "width_recipe_attention_mode": params.get("width_recipe_attention_mode"),
            "width_recipe_score_bucket": params.get("width_recipe_score_bucket"),
            "width_recipe_affected_channel_bucket": params.get("width_recipe_affected_channel_bucket"),
            "width_group_slots_enabled": bool(params.get("width_group_slots_enabled", False)),
            "width_group_slot_count": _optional_int(params.get("width_group_slot_count")),
            "width_group_slots": _width_group_slots_payload(params.get("width_group_slots", ())),
            "width_target_family": params.get("width_target_family"),
            "width_layer_index": params.get("width_layer_index"),
            "width_group_count": params.get("width_group_count", len(tuple(params.get("width_group_ids", ())))),
            "width_group_ids": [str(group_id) for group_id in params.get("width_group_ids", ())],
            "width_prune_ratio_requested": _optional_float(params.get("width_prune_ratio_requested")),
            "width_budget_total_affected_channels": _optional_int(params.get("width_budget_total_affected_channels")),
            "width_budget_target_affected_channels": _optional_int(params.get("width_budget_target_affected_channels")),
            "width_budget_target_group_count": _optional_int(params.get("width_budget_target_group_count")),
            "width_budget_realized_group_count": _optional_int(params.get("width_budget_realized_group_count")),
            "width_budget_realized_affected_channels": _optional_int(params.get("width_budget_realized_affected_channels")),
            "width_budget_group_count_cap": _optional_int(params.get("width_budget_group_count_cap")),
            "width_budget_cap_applied": bool(params.get("width_budget_cap_applied", False)),
            "width_budget_average_group_channels": _optional_float(params.get("width_budget_average_group_channels")),
            "width_group_scores": [score for score in params.get("width_group_scores", ())],
            "width_group_score_ranks": [rank for rank in params.get("width_group_score_ranks", ())],
            "width_pruning_group_map_path": config.width_pruning_group_map_path,
            "width_pruning_group_map_hash": config.width_pruning_group_map_hash,
        },
        "kd": {
            "mode": config.kd_mode,
            "epochs": config.kd_epochs,
            "device_strategy": config.kd_device_strategy,
            "teacher_device": config.kd_teacher_device,
            "student_device": config.kd_student_device,
            "optimizer": config.kd_optimizer,
            "torch_dtype": config.kd_torch_dtype,
        },
        "quality_gate": {
            "max_loss_regression": config.max_loss_regression,
        },
    }


def _select_finalist_trial_numbers(
    trial_results: Sequence[QwenMultiObjectiveTrialResult],
    pareto_numbers: set[int],
    finalist_top_k: int,
    *,
    pareto_finalist_top_k: int | None = None,
    finalist_selection_mode: str = FINALIST_SELECTION_QUALITY_FIRST,
) -> set[int]:
    finalist_numbers = _select_pareto_finalist_trial_numbers(trial_results, pareto_numbers, pareto_finalist_top_k)
    if finalist_top_k == 0:
        return finalist_numbers
    selected_architectures = {
        _architecture_selection_key(trial)
        for trial in trial_results
        if trial.trial_number in finalist_numbers
    }
    extra_ranked = sorted(
        (
            trial
            for trial in trial_results
            if trial.state == "COMPLETE"
            and trial.trial_number not in pareto_numbers
            and _architecture_selection_key(trial) not in selected_architectures
        ),
        key=lambda trial: _finalist_selection_sort_key(trial, finalist_selection_mode),
    )
    extra_selected = 0
    for trial in extra_ranked:
        architecture_key = _architecture_selection_key(trial)
        if architecture_key in selected_architectures:
            continue
        finalist_numbers.add(trial.trial_number)
        selected_architectures.add(architecture_key)
        extra_selected += 1
        if extra_selected >= finalist_top_k:
            break
    return finalist_numbers


def _finalist_selection_sort_key(trial: QwenMultiObjectiveTrialResult, finalist_selection_mode: str) -> tuple[float, ...]:
    quality = _quality_score(trial)
    latency = _selection_latency(trial)
    throughput = _selection_throughput(trial)
    if finalist_selection_mode == FINALIST_SELECTION_LATENCY_FIRST:
        return (latency, -quality, float(trial.trial_number))
    if finalist_selection_mode == FINALIST_SELECTION_THROUGHPUT_FIRST:
        return (-throughput, latency, -quality, float(trial.trial_number))
    if finalist_selection_mode == FINALIST_SELECTION_BALANCED:
        balanced = quality / latency if latency > 0.0 and math.isfinite(latency) else 0.0
        return (-balanced, -quality, latency, float(trial.trial_number))
    return (-quality, latency, float(trial.trial_number))


def _selection_latency(trial: QwenMultiObjectiveTrialResult) -> float:
    latency = _optional_float(trial.metrics.get("deployment.latency_p95_seconds"))
    if latency is None:
        latency = _optional_float(trial.metrics.get("search.latency_p95_seconds"))
    if latency is None:
        latency = _optional_float(trial.latency_p95_seconds)
    if latency is None:
        return float("inf")
    return float(latency)


def _selection_throughput(trial: QwenMultiObjectiveTrialResult) -> float:
    throughput = _optional_float(trial.metrics.get("benchmark.tokens_per_second"))
    if throughput is None:
        throughput = _optional_float(trial.metrics.get("search.tokens_per_second"))
    if throughput is None:
        latency = _selection_latency(trial)
        throughput = 1.0 / latency if latency > 0.0 and math.isfinite(latency) else 0.0
    return float(throughput or 0.0)


def _select_pareto_finalist_trial_numbers(
    trial_results: Sequence[QwenMultiObjectiveTrialResult],
    pareto_numbers: set[int],
    pareto_finalist_top_k: int | None,
) -> set[int]:
    if pareto_finalist_top_k == 0:
        return set()
    by_number = {trial.trial_number: trial for trial in trial_results}
    ranked = sorted(
        (
            by_number[number]
            for number in pareto_numbers
            if number in by_number and by_number[number].state == "COMPLETE"
        ),
        key=lambda trial: (
            -_quality_score(trial),
            trial.latency_p95_seconds,
            trial.trial_number,
        ),
    )
    selected: set[int] = set()
    selected_architectures: set[str] = set()
    for trial in ranked:
        architecture_key = _architecture_selection_key(trial)
        if architecture_key in selected_architectures:
            continue
        selected.add(trial.trial_number)
        selected_architectures.add(architecture_key)
        if pareto_finalist_top_k is not None and pareto_finalist_top_k >= 0 and len(selected) >= pareto_finalist_top_k:
            break
    return selected


def _architecture_selection_key(trial: QwenMultiObjectiveTrialResult) -> str:
    if trial.architecture_hash:
        return f"hash:{trial.architecture_hash}"
    return f"candidate:{trial.candidate_id}"


def _quality_score(trial: QwenMultiObjectiveTrialResult) -> float:
    if "tinybenchmarks.composite_score" in trial.metrics:
        return float(trial.metrics["tinybenchmarks.composite_score"])
    if "quality.proxy_score" in trial.metrics:
        return float(trial.metrics["quality.proxy_score"])
    return float(trial.benchmark_score)


def _latency_calibration_sample_numbers(
    ranked: Sequence[QwenMultiObjectiveTrialResult],
    calibration_count: int,
) -> set[int]:
    finalists = [trial for trial in ranked if trial.finalist_candidate]
    samples = {trial.trial_number for trial in finalists}
    if calibration_count <= len(samples):
        return samples
    non_finalists = [trial for trial in ranked if not trial.finalist_candidate and trial.state == "COMPLETE"]
    samples.update(trial.trial_number for trial in non_finalists[: max(0, calibration_count - len(samples))])
    return samples


def _add_latency_calibration_metrics(
    trials: Sequence[QwenMultiObjectiveTrialResult],
    *,
    enabled: bool,
) -> tuple[QwenMultiObjectiveTrialResult, ...]:
    if not enabled:
        return tuple(trials)
    calibrated = [trial for trial in trials if "deployment.latency_p95_seconds" in trial.metrics]
    correlation = _rank_correlation(
        [float(trial.metrics.get("search.latency_p95_seconds", trial.latency_p95_seconds)) for trial in calibrated],
        [float(trial.metrics["deployment.latency_p95_seconds"]) for trial in calibrated],
    )
    updated: list[QwenMultiObjectiveTrialResult] = []
    for trial in trials:
        metrics = dict(trial.metrics)
        if "deployment.latency_p95_seconds" in metrics:
            proxy_latency = float(metrics.get("search.latency_p95_seconds", trial.latency_p95_seconds))
            deployment_latency = float(metrics["deployment.latency_p95_seconds"])
            error_seconds = deployment_latency - proxy_latency
            metrics["latency.calibration.search_to_deployment_error_seconds"] = error_seconds
            if proxy_latency:
                metrics["latency.calibration.search_to_deployment_error_percent"] = error_seconds / proxy_latency * 100.0
            if correlation is not None:
                metrics["latency.calibration.search_to_deployment_rank_correlation"] = correlation
        updated.append(replace(trial, metrics=metrics))
    return tuple(updated)


def _metrics_with_single_latency_calibration(
    metrics: Mapping[str, float],
    trial_latency_p95_seconds: float,
) -> dict[str, float]:
    updated = dict(metrics)
    if "deployment.latency_p95_seconds" not in updated:
        return updated
    proxy_latency = float(updated.get("search.latency_p95_seconds", trial_latency_p95_seconds))
    deployment_latency = float(updated["deployment.latency_p95_seconds"])
    error_seconds = deployment_latency - proxy_latency
    updated["latency.calibration.search_to_deployment_error_seconds"] = error_seconds
    if proxy_latency:
        updated["latency.calibration.search_to_deployment_error_percent"] = error_seconds / proxy_latency * 100.0
    return updated


def _rank_correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) < 2 or len(right) < 2 or len(left) != len(right):
        return None
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    return _pearson_correlation(left_ranks, right_ranks)


def _pearson_correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) < 2 or len(right) < 2 or len(left) != len(right):
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    left_denominator = sum((x - left_mean) ** 2 for x in left)
    right_denominator = sum((y - right_mean) ** 2 for y in right)
    if math.isclose(left_denominator, 0.0, abs_tol=1e-18) or math.isclose(right_denominator, 0.0, abs_tol=1e-18):
        return None
    return numerator / (left_denominator * right_denominator) ** 0.5


def _linear_fit(left: Sequence[float], right: Sequence[float]) -> dict[str, float | None]:
    if len(left) < 2 or len(right) < 2 or len(left) != len(right):
        return {"slope": None, "intercept": None, "r_squared": None}
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    left_variance = sum((value - left_mean) ** 2 for value in left)
    if math.isclose(left_variance, 0.0, abs_tol=1e-18):
        return {"slope": None, "intercept": None, "r_squared": None}
    covariance = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    slope = covariance / left_variance
    intercept = right_mean - slope * left_mean
    residual_sum = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(left, right))
    total_sum = sum((y - right_mean) ** 2 for y in right)
    r_squared = None if math.isclose(total_sum, 0.0, abs_tol=1e-18) else 1.0 - residual_sum / total_sum
    return {"slope": slope, "intercept": intercept, "r_squared": r_squared}


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _mean_absolute(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(abs(value) for value in values) / len(values)


def _mean_absolute_percentage_error(denominators: Sequence[float], errors: Sequence[float]) -> float | None:
    percentages = [abs(error) / abs(denominator) * 100.0 for denominator, error in zip(denominators, errors) if denominator]
    return _mean(percentages)


def _sign(value: float) -> int:
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def _relative_delta_percent(left: float, right: float) -> float | None:
    denominator = left + right
    if denominator <= 0.0:
        return None
    return (left - right) / denominator * 100.0


def _latency_calibration_interpretation(
    sample_count: int,
    direction_comparable_pair_count: int,
    r_squared: float | None,
    rank_correlation: float | None,
    directional_agreement_rate: float | None,
) -> str:
    if sample_count < 2:
        return "insufficient_samples"
    if sample_count < 3:
        return "direction_only_limited_sample"
    if direction_comparable_pair_count == 0:
        return "weak_non_comparable_tracking"
    if directional_agreement_rate is not None and directional_agreement_rate < 0.8:
        return "weak_directional_agreement"
    if rank_correlation is not None and rank_correlation < 0.7:
        return "weak_rank_tracking"
    if r_squared is not None and r_squared < 0.5:
        return "weak_proportionality"
    if r_squared is not None and r_squared >= 0.8 and (directional_agreement_rate is None or directional_agreement_rate >= 0.9):
        return "strong_proxy_tracking"
    return "moderate_proxy_tracking"


def _latency_calibration_practical_interpretation(
    sample_count: int,
    pair_count: int,
    directional_interpretation: str,
    relative_gap_aligned_rate: float | None,
    near_tie_pair_count: int,
) -> str:
    if sample_count < 2:
        return "insufficient_samples"
    if pair_count == 0 or relative_gap_aligned_rate is None:
        return "insufficient_relative_gap_pairs"
    if relative_gap_aligned_rate >= 0.9:
        if directional_interpretation == "weak_directional_agreement":
            return "relative_gap_aligned_despite_direction_mismatch"
        if near_tie_pair_count:
            return "relative_gap_aligned_with_near_ties"
        return "relative_gap_aligned"
    if relative_gap_aligned_rate >= 0.7:
        return "moderate_relative_gap_alignment"
    return "weak_relative_gap_alignment"


def _average_ranks(values: Sequence[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0 for _ in values]
    index = 0
    while index < len(ordered):
        next_index = index + 1
        while next_index < len(ordered) and ordered[next_index][1] == ordered[index][1]:
            next_index += 1
        average_rank = (index + 1 + next_index) / 2.0
        for original_index, _ in ordered[index:next_index]:
            ranks[original_index] = average_rank
        index = next_index
    return ranks


def _prometheus_metrics(output_dir: Path, report: QwenMultiObjectiveReport) -> str:
    benchmark_isolation_mode = _parse_benchmark_isolation_mode(report.benchmark_isolation_mode)
    summary_metrics = _mlflow_summary_metrics(output_dir, report)
    search_assignments = _search_worker_gpu_assignments(
        QwenMultiObjectiveConfig(
            search_gpu_devices=report.search_gpu_devices,
            search_parallelism=report.search_parallelism,
            search_workers_per_gpu=report.search_workers_per_gpu,
        ),
        report.trial_count,
    )
    search_density = _search_worker_gpu_density(search_assignments)
    width_filter_summary = dict(report.width_search_parameters.get("width_materialization_filter_summary", {}) or {})
    uniform_attention_summary = dict(width_filter_summary.get("uniform_attention_summary", {}) or {})
    global_mlp_summary = dict(width_filter_summary.get("global_mlp_summary", {}) or {})
    layer_local_attention_summary = dict(width_filter_summary.get("layer_local_attention_summary", {}) or {})
    uniform_attention_mode = str(uniform_attention_summary.get("attention_width_mode", "") or "unknown")
    uniform_attention_status = str(uniform_attention_summary.get("availability_status", "") or "unknown")
    layer_local_attention_mode = str(layer_local_attention_summary.get("attention_width_mode", "") or "unknown")
    calibration_summary = dict(_latency_calibration_analysis(report)["summary"])
    calibration_health_status = str(calibration_summary.get("calibration_health_status", "unknown") or "unknown")
    quality_calibration_summary = dict(_quality_calibration_analysis(report)["summary"])
    quality_calibration_health_status = str(
        quality_calibration_summary.get("calibration_health_status", "unknown") or "unknown"
    )
    layer_local_attention_status = str(layer_local_attention_summary.get("availability_status", "") or "unknown")
    quality_proxy_microbatch_count = sum(
        _optional_float(trial.metrics.get("quality.proxy_microbatch_count")) or 0.0 for trial in report.trials
    )
    quality_proxy_skipped_zero_token_microbatch_count = sum(
        _optional_float(trial.metrics.get("quality.proxy_skipped_zero_token_microbatch_count")) or 0.0
        for trial in report.trials
    )
    lines = [
        "# HELP slm_qwen_optimizer_trials Total Qwen optimizer trials in the run.",
        "# TYPE slm_qwen_optimizer_trials gauge",
        f"slm_qwen_optimizer_trials {summary_metrics['summary.trial_count']}",
        "# HELP slm_qwen_optimizer_finalists Qwen optimizer finalist candidates.",
        "# TYPE slm_qwen_optimizer_finalists gauge",
        f"slm_qwen_optimizer_finalists {summary_metrics['summary.finalist_count']}",
        "# HELP slm_qwen_optimizer_objective_priority_mode Optimizer objective priority mode label.",
        "# TYPE slm_qwen_optimizer_objective_priority_mode gauge",
        *[
            (
                f'slm_qwen_optimizer_objective_priority_mode{{mode="{_prometheus_label_value(mode)}"}} '
                f"{1.0 if report.objective_priority_mode == mode else 0.0}"
            )
            for mode in OBJECTIVE_PRIORITY_MODES
        ],
        "# HELP slm_qwen_optimizer_objective_quality_weight Configured optimizer quality objective weight.",
        "# TYPE slm_qwen_optimizer_objective_quality_weight gauge",
        f"slm_qwen_optimizer_objective_quality_weight {summary_metrics['summary.objective_quality_weight']}",
        "# HELP slm_qwen_optimizer_objective_latency_weight Configured optimizer latency objective weight.",
        "# TYPE slm_qwen_optimizer_objective_latency_weight gauge",
        f"slm_qwen_optimizer_objective_latency_weight {summary_metrics['summary.objective_latency_weight']}",
        "# HELP slm_qwen_optimizer_objective_quality_target_retention Configured quality retention target for objective saturation.",
        "# TYPE slm_qwen_optimizer_objective_quality_target_retention gauge",
        f"slm_qwen_optimizer_objective_quality_target_retention {summary_metrics['summary.objective_quality_target_retention']}",
        "# HELP slm_qwen_optimizer_objective_quality_saturated_trials Completed trials whose quality objective was saturated.",
        "# TYPE slm_qwen_optimizer_objective_quality_saturated_trials gauge",
        f"slm_qwen_optimizer_objective_quality_saturated_trials {summary_metrics['summary.objective_quality_saturated_trial_count']}",
        "# HELP slm_qwen_optimizer_materialized Qwen optimizer materialized candidates.",
        "# TYPE slm_qwen_optimizer_materialized gauge",
        f"slm_qwen_optimizer_materialized {summary_metrics['summary.materialized_count']}",
        "# HELP slm_qwen_optimizer_calibrated Qwen optimizer calibrated candidates.",
        "# TYPE slm_qwen_optimizer_calibrated gauge",
        f"slm_qwen_optimizer_calibrated {summary_metrics['summary.calibrated_count']}",
        "# HELP slm_qwen_optimizer_benchmark_isolation_mode Configured per-trial deployment benchmark isolation mode.",
        "# TYPE slm_qwen_optimizer_benchmark_isolation_mode gauge",
        *[
            (
                f'slm_qwen_optimizer_benchmark_isolation_mode{{mode="{_prometheus_label_value(mode)}"}} '
                f"{1.0 if benchmark_isolation_mode == mode else 0.0}"
            )
            for mode in BENCHMARK_ISOLATION_MODES
        ],
        "# HELP slm_qwen_optimizer_per_trial_deployment_benchmark_mode Configured per-trial deployment benchmark mode.",
        "# TYPE slm_qwen_optimizer_per_trial_deployment_benchmark_mode gauge",
        *[
            (
                f'slm_qwen_optimizer_per_trial_deployment_benchmark_mode{{mode="{_prometheus_label_value(mode)}"}} '
                f"{1.0 if report.per_trial_deployment_benchmark_mode == mode else 0.0}"
            )
            for mode in PER_TRIAL_DEPLOYMENT_BENCHMARK_MODES
        ],
        "# HELP slm_qwen_optimizer_per_trial_deployment_benchmark_deferred Per-trial deployment benchmarks deferred to the batch phase.",
        "# TYPE slm_qwen_optimizer_per_trial_deployment_benchmark_deferred gauge",
        "slm_qwen_optimizer_per_trial_deployment_benchmark_deferred "
        f"{summary_metrics['summary.per_trial_deployment_benchmark_deferred_count']}",
        "# HELP slm_qwen_optimizer_per_trial_deployment_benchmark_completed Per-trial deployment benchmarks completed.",
        "# TYPE slm_qwen_optimizer_per_trial_deployment_benchmark_completed gauge",
        "slm_qwen_optimizer_per_trial_deployment_benchmark_completed "
        f"{summary_metrics['summary.per_trial_deployment_benchmark_completed_count']}",
        "# HELP slm_qwen_optimizer_per_trial_deployment_benchmark_failed Per-trial deployment benchmarks failed.",
        "# TYPE slm_qwen_optimizer_per_trial_deployment_benchmark_failed gauge",
        "slm_qwen_optimizer_per_trial_deployment_benchmark_failed "
        f"{summary_metrics['summary.per_trial_deployment_benchmark_failed_count']}",
        "# HELP slm_qwen_optimizer_per_trial_deployment_benchmark_skipped Per-trial deployment benchmarks skipped.",
        "# TYPE slm_qwen_optimizer_per_trial_deployment_benchmark_skipped gauge",
        "slm_qwen_optimizer_per_trial_deployment_benchmark_skipped "
        f"{summary_metrics['summary.per_trial_deployment_benchmark_skipped_count']}",
        "# HELP slm_qwen_optimizer_per_trial_quality_gate_stage Configured per-trial quality gate stage.",
        "# TYPE slm_qwen_optimizer_per_trial_quality_gate_stage gauge",
        *[
            (
                f'slm_qwen_optimizer_per_trial_quality_gate_stage{{stage="{_prometheus_label_value(stage)}"}} '
                f"{1.0 if report.per_trial_quality_gate_stage == stage else 0.0}"
            )
            for stage in PER_TRIAL_QUALITY_GATE_STAGES
        ],
        "# HELP slm_qwen_optimizer_per_trial_masked_proxy_rejections_deferred Masked-proxy quality rejections deferred to materialized quality gates.",
        "# TYPE slm_qwen_optimizer_per_trial_masked_proxy_rejections_deferred gauge",
        "slm_qwen_optimizer_per_trial_masked_proxy_rejections_deferred "
        f"{summary_metrics['summary.per_trial_masked_proxy_rejection_deferred_count']}",
        "# HELP slm_qwen_optimizer_per_trial_materialized_quality_gate_applied Materialized heldout quality gates applied to per-trial candidates.",
        "# TYPE slm_qwen_optimizer_per_trial_materialized_quality_gate_applied gauge",
        "slm_qwen_optimizer_per_trial_materialized_quality_gate_applied "
        f"{summary_metrics['summary.per_trial_materialized_quality_gate_applied_count']}",
        "# HELP slm_qwen_optimizer_per_trial_materialized_quality_gate_rejections Materialized heldout quality-gate rejections.",
        "# TYPE slm_qwen_optimizer_per_trial_materialized_quality_gate_rejections gauge",
        "slm_qwen_optimizer_per_trial_materialized_quality_gate_rejections "
        f"{summary_metrics['summary.per_trial_materialized_quality_gate_rejected_count']}",
        "# HELP slm_qwen_optimizer_per_trial_retention_deleted Local non-retained per-trial materialization directories deleted.",
        "# TYPE slm_qwen_optimizer_per_trial_retention_deleted gauge",
        "slm_qwen_optimizer_per_trial_retention_deleted "
        f"{summary_metrics['summary.per_trial_retention_deleted_count']}",
        "# HELP slm_qwen_optimizer_benchmark_isolation_applied Per-trial deployment benchmark isolation applications.",
        "# TYPE slm_qwen_optimizer_benchmark_isolation_applied gauge",
        f"slm_qwen_optimizer_benchmark_isolation_applied {summary_metrics['summary.benchmark_isolation_applied_count']}",
        "# HELP slm_qwen_optimizer_benchmark_isolation_cache_clear Per-trial deployment cache-clear isolation applications.",
        "# TYPE slm_qwen_optimizer_benchmark_isolation_cache_clear gauge",
        f"slm_qwen_optimizer_benchmark_isolation_cache_clear {summary_metrics['summary.benchmark_isolation_cache_clear_count']}",
        "# HELP slm_qwen_optimizer_benchmark_isolation_full_unload Per-trial deployment full-unload isolation applications.",
        "# TYPE slm_qwen_optimizer_benchmark_isolation_full_unload gauge",
        f"slm_qwen_optimizer_benchmark_isolation_full_unload {summary_metrics['summary.benchmark_isolation_full_unload_count']}",
        "# HELP slm_qwen_optimizer_latency_calibration_weak Weak latency proxy calibration indicator.",
        "# TYPE slm_qwen_optimizer_latency_calibration_weak gauge",
        f"slm_qwen_optimizer_latency_calibration_weak {summary_metrics.get('latency.calibration.weak_calibration', 0.0)}",
        "# HELP slm_qwen_optimizer_latency_calibration_health_warning Latency proxy calibration warning indicator.",
        "# TYPE slm_qwen_optimizer_latency_calibration_health_warning gauge",
        f"slm_qwen_optimizer_latency_calibration_health_warning {summary_metrics.get('latency.calibration.calibration_health_warning', 0.0)}",
        "# HELP slm_qwen_optimizer_latency_calibration_health_status Latency proxy calibration health status label.",
        "# TYPE slm_qwen_optimizer_latency_calibration_health_status gauge",
        f'slm_qwen_optimizer_latency_calibration_health_status{{status="{_prometheus_label_value(calibration_health_status)}"}} 1.0',
        "# HELP slm_qwen_optimizer_latency_calibration_min_relative_gap_aligned_rate Healthy calibration minimum relative-gap aligned rate.",
        "# TYPE slm_qwen_optimizer_latency_calibration_min_relative_gap_aligned_rate gauge",
        f"slm_qwen_optimizer_latency_calibration_min_relative_gap_aligned_rate {summary_metrics.get('latency.calibration.min_relative_gap_aligned_rate', 0.0)}",
        "# HELP slm_qwen_optimizer_latency_calibration_min_directional_agreement_rate Healthy calibration minimum directional agreement rate.",
        "# TYPE slm_qwen_optimizer_latency_calibration_min_directional_agreement_rate gauge",
        f"slm_qwen_optimizer_latency_calibration_min_directional_agreement_rate {summary_metrics.get('latency.calibration.min_directional_agreement_rate', 0.0)}",
        "# HELP slm_qwen_optimizer_latency_calibration_min_r_squared Healthy calibration minimum R-squared.",
        "# TYPE slm_qwen_optimizer_latency_calibration_min_r_squared gauge",
        f"slm_qwen_optimizer_latency_calibration_min_r_squared {summary_metrics.get('latency.calibration.min_r_squared', 0.0)}",
        "# HELP slm_qwen_optimizer_quality_calibration_weak Weak quality proxy ordering calibration indicator.",
        "# TYPE slm_qwen_optimizer_quality_calibration_weak gauge",
        f"slm_qwen_optimizer_quality_calibration_weak {summary_metrics.get('quality.calibration.weak_calibration', 0.0)}",
        "# HELP slm_qwen_optimizer_quality_calibration_health_warning Quality proxy ordering calibration warning indicator.",
        "# TYPE slm_qwen_optimizer_quality_calibration_health_warning gauge",
        "slm_qwen_optimizer_quality_calibration_health_warning "
        f"{summary_metrics.get('quality.calibration.calibration_health_warning', 0.0)}",
        "# HELP slm_qwen_optimizer_quality_calibration_health_status Quality proxy ordering calibration health status label.",
        "# TYPE slm_qwen_optimizer_quality_calibration_health_status gauge",
        "slm_qwen_optimizer_quality_calibration_health_status"
        f'{{status="{_prometheus_label_value(quality_calibration_health_status)}"}} 1.0',
        "# HELP slm_qwen_optimizer_quality_calibration_min_directional_agreement_rate Healthy quality ordering minimum directional agreement rate.",
        "# TYPE slm_qwen_optimizer_quality_calibration_min_directional_agreement_rate gauge",
        "slm_qwen_optimizer_quality_calibration_min_directional_agreement_rate "
        f"{summary_metrics.get('quality.calibration.min_directional_agreement_rate', 0.0)}",
        "# HELP slm_qwen_optimizer_quality_calibration_min_rank_correlation Healthy quality ordering minimum rank correlation.",
        "# TYPE slm_qwen_optimizer_quality_calibration_min_rank_correlation gauge",
        "slm_qwen_optimizer_quality_calibration_min_rank_correlation "
        f"{summary_metrics.get('quality.calibration.min_rank_correlation', 0.0)}",
        "# HELP slm_qwen_optimizer_deployment_confirmed_finalist_ranking_enabled Deployment-confirmed finalist report ranking enabled.",
        "# TYPE slm_qwen_optimizer_deployment_confirmed_finalist_ranking_enabled gauge",
        f"slm_qwen_optimizer_deployment_confirmed_finalist_ranking_enabled {summary_metrics.get('latency.calibration.deployment_confirmed_finalist_ranking_enabled', 0.0)}",
        "# HELP slm_qwen_optimizer_kd_wall_clock_total_seconds Total KD wall-clock seconds across materialized finalists.",
        "# TYPE slm_qwen_optimizer_kd_wall_clock_total_seconds gauge",
        f"slm_qwen_optimizer_kd_wall_clock_total_seconds {summary_metrics['summary.kd.wall_clock_total_seconds']}",
        "# HELP slm_qwen_optimizer_kd_timed_finalists Materialized finalists with KD timing.",
        "# TYPE slm_qwen_optimizer_kd_timed_finalists gauge",
        f"slm_qwen_optimizer_kd_timed_finalists {summary_metrics['summary.kd.timed_finalist_count']}",
        "# HELP slm_qwen_optimizer_failed Qwen optimizer failed trials.",
        "# TYPE slm_qwen_optimizer_failed gauge",
        f"slm_qwen_optimizer_failed {summary_metrics['summary.failed_count']}",
        "# HELP slm_qwen_optimizer_exit_code Qwen optimizer process exit code selected by the report contract.",
        "# TYPE slm_qwen_optimizer_exit_code gauge",
        f"slm_qwen_optimizer_exit_code {summary_metrics['summary.exit_code']}",
        "# HELP slm_qwen_optimizer_exit_classified_failures Classified failed candidates considered by the exit decision.",
        "# TYPE slm_qwen_optimizer_exit_classified_failures gauge",
        f"slm_qwen_optimizer_exit_classified_failures {summary_metrics['summary.exit_classified_failure_count']}",
        "# HELP slm_qwen_optimizer_exit_unclassified_failures Unclassified failed candidates considered by the exit decision.",
        "# TYPE slm_qwen_optimizer_exit_unclassified_failures gauge",
        f"slm_qwen_optimizer_exit_unclassified_failures {summary_metrics['summary.exit_unclassified_failure_count']}",
        "# HELP slm_qwen_optimizer_benchmark_equivalence_equivalent Baseline/finalist benchmark contract equivalence flag.",
        "# TYPE slm_qwen_optimizer_benchmark_equivalence_equivalent gauge",
        f"slm_qwen_optimizer_benchmark_equivalence_equivalent {summary_metrics['summary.benchmark_equivalence_equivalent']}",
        "# HELP slm_qwen_optimizer_benchmark_equivalence_checked_candidates Finalist deployment benchmarks checked against the baseline contract.",
        "# TYPE slm_qwen_optimizer_benchmark_equivalence_checked_candidates gauge",
        f"slm_qwen_optimizer_benchmark_equivalence_checked_candidates {summary_metrics['summary.benchmark_equivalence_checked_candidate_count']}",
        "# HELP slm_qwen_optimizer_benchmark_equivalence_mismatches Finalist deployment benchmark contract mismatches.",
        "# TYPE slm_qwen_optimizer_benchmark_equivalence_mismatches gauge",
        f"slm_qwen_optimizer_benchmark_equivalence_mismatches {summary_metrics['summary.benchmark_equivalence_mismatch_count']}",
        "# HELP slm_qwen_optimizer_benchmark_equivalence_missing_contracts Missing baseline or finalist deployment benchmark contracts.",
        "# TYPE slm_qwen_optimizer_benchmark_equivalence_missing_contracts gauge",
        f"slm_qwen_optimizer_benchmark_equivalence_missing_contracts {summary_metrics['summary.benchmark_equivalence_missing_contract_count']}",
        "# HELP slm_qwen_optimizer_benchmark_equivalence_baseline_parallel_mismatches Parallel baseline worker benchmark contract mismatches.",
        "# TYPE slm_qwen_optimizer_benchmark_equivalence_baseline_parallel_mismatches gauge",
        f"slm_qwen_optimizer_benchmark_equivalence_baseline_parallel_mismatches {summary_metrics['summary.benchmark_equivalence_baseline_parallel_mismatch_count']}",
        "# HELP slm_qwen_optimizer_baseline_reuse_enabled Baseline reuse was requested for this run.",
        "# TYPE slm_qwen_optimizer_baseline_reuse_enabled gauge",
        f"slm_qwen_optimizer_baseline_reuse_enabled {summary_metrics['summary.baseline_reuse_enabled']}",
        "# HELP slm_qwen_optimizer_baseline_reuse_skipped Baseline evaluation was skipped and reused from a source run.",
        "# TYPE slm_qwen_optimizer_baseline_reuse_skipped gauge",
        f"slm_qwen_optimizer_baseline_reuse_skipped {summary_metrics['summary.baseline_reuse_skipped']}",
        "# HELP slm_qwen_optimizer_baseline_reuse_mismatches Baseline reuse compatibility mismatches.",
        "# TYPE slm_qwen_optimizer_baseline_reuse_mismatches gauge",
        f"slm_qwen_optimizer_baseline_reuse_mismatches {summary_metrics['summary.baseline_reuse_mismatch_count']}",
        "# HELP slm_qwen_optimizer_baseline_reuse_warning Baseline reuse proceeded under warning-only mismatch policy.",
        "# TYPE slm_qwen_optimizer_baseline_reuse_warning gauge",
        f"slm_qwen_optimizer_baseline_reuse_warning {summary_metrics['summary.baseline_reuse_warning']}",
        "# HELP slm_qwen_optimizer_pruned Qwen optimizer pruned trials.",
        "# TYPE slm_qwen_optimizer_pruned gauge",
        f"slm_qwen_optimizer_pruned {summary_metrics['summary.pruned_count']}",
        "# HELP slm_qwen_optimizer_benchmark_worker_failed Qwen optimizer benchmark worker failures.",
        "# TYPE slm_qwen_optimizer_benchmark_worker_failed gauge",
        f"slm_qwen_optimizer_benchmark_worker_failed {summary_metrics['summary.benchmark_worker_failed_count']}",
        "# HELP slm_qwen_optimizer_benchmark_data_sharding_split_requested Benchmark prompt data sharding split mode requested.",
        "# TYPE slm_qwen_optimizer_benchmark_data_sharding_split_requested gauge",
        "slm_qwen_optimizer_benchmark_data_sharding_split_requested "
        f"{summary_metrics['summary.benchmark_data_sharding_split_requested']}",
        "# HELP slm_qwen_optimizer_benchmark_data_sharding_effective_count Finalist benchmarks with effective prompt data sharding.",
        "# TYPE slm_qwen_optimizer_benchmark_data_sharding_effective_count gauge",
        "slm_qwen_optimizer_benchmark_data_sharding_effective_count "
        f"{summary_metrics['summary.benchmark_data_sharding_effective_count']}",
        "# HELP slm_qwen_optimizer_finalist_materialization_parallelism_requested Requested finalist materialization worker parallelism.",
        "# TYPE slm_qwen_optimizer_finalist_materialization_parallelism_requested gauge",
        "slm_qwen_optimizer_finalist_materialization_parallelism_requested "
        f"{summary_metrics['summary.finalist_materialization_parallelism_requested']}",
        "# HELP slm_qwen_optimizer_finalist_materialization_parallelism_effective Effective finalist materialization worker parallelism observed in trial metrics.",
        "# TYPE slm_qwen_optimizer_finalist_materialization_parallelism_effective gauge",
        "slm_qwen_optimizer_finalist_materialization_parallelism_effective "
        f"{summary_metrics['summary.finalist_materialization_parallelism_effective']}",
        "# HELP slm_qwen_optimizer_materialization_worker_failed Qwen optimizer materialization worker failures.",
        "# TYPE slm_qwen_optimizer_materialization_worker_failed gauge",
        f"slm_qwen_optimizer_materialization_worker_failed {summary_metrics['summary.materialization_worker_failed_count']}",
        "# HELP slm_qwen_optimizer_kd_gpu_devices Configured KD GPU device count.",
        "# TYPE slm_qwen_optimizer_kd_gpu_devices gauge",
        f"slm_qwen_optimizer_kd_gpu_devices {summary_metrics['summary.kd_gpu_device_count']}",
        "# HELP slm_qwen_optimizer_search_parallelism Effective Qwen optimizer concurrent search workers.",
        "# TYPE slm_qwen_optimizer_search_parallelism gauge",
        f"slm_qwen_optimizer_search_parallelism {summary_metrics['summary.search_parallelism']}",
        "# HELP slm_qwen_optimizer_search_workers_per_gpu Configured Qwen optimizer search workers per GPU.",
        "# TYPE slm_qwen_optimizer_search_workers_per_gpu gauge",
        f"slm_qwen_optimizer_search_workers_per_gpu {summary_metrics['summary.search_workers_per_gpu']}",
        "# HELP slm_qwen_optimizer_search_worker_gpu_density Effective Qwen optimizer search workers assigned per GPU.",
        "# TYPE slm_qwen_optimizer_search_worker_gpu_density gauge",
        *[
            f'slm_qwen_optimizer_search_worker_gpu_density{{gpu_device="{_prometheus_label_value(device)}"}} {count}'
            for device, count in sorted(search_density.items())
        ],
        "# HELP slm_qwen_optimizer_search_worker_gpu_assignment Qwen optimizer search worker to GPU assignment.",
        "# TYPE slm_qwen_optimizer_search_worker_gpu_assignment gauge",
        *[
            f'slm_qwen_optimizer_search_worker_gpu_assignment{{worker_index="{index}",gpu_device="{_prometheus_label_value(device)}"}} 1.0'
            for index, device in enumerate(search_assignments)
        ],
        "# HELP slm_qwen_optimizer_quality_gate_rejections Qwen optimizer quality-gate rejections.",
        "# TYPE slm_qwen_optimizer_quality_gate_rejections gauge",
        f"slm_qwen_optimizer_quality_gate_rejections {summary_metrics['summary.quality_gate_rejection_count']}",
        "# HELP slm_qwen_optimizer_quality_proxy_microbatches_total Quality-proxy microbatches evaluated across trials.",
        "# TYPE slm_qwen_optimizer_quality_proxy_microbatches_total gauge",
        f"slm_qwen_optimizer_quality_proxy_microbatches_total {quality_proxy_microbatch_count}",
        "# HELP slm_qwen_optimizer_quality_proxy_skipped_zero_token_microbatches_total Quality-proxy microbatches skipped because shifted labels had zero valid tokens.",
        "# TYPE slm_qwen_optimizer_quality_proxy_skipped_zero_token_microbatches_total gauge",
        "slm_qwen_optimizer_quality_proxy_skipped_zero_token_microbatches_total "
        f"{quality_proxy_skipped_zero_token_microbatch_count}",
        "# HELP slm_qwen_optimizer_trial_quality_proxy_microbatches Quality-proxy microbatches evaluated for a trial.",
        "# TYPE slm_qwen_optimizer_trial_quality_proxy_microbatches gauge",
        "# HELP slm_qwen_optimizer_trial_quality_proxy_skipped_zero_token_microbatches Quality-proxy microbatches skipped for a trial because shifted labels had zero valid tokens.",
        "# TYPE slm_qwen_optimizer_trial_quality_proxy_skipped_zero_token_microbatches gauge",
        "# HELP slm_qwen_optimizer_search_trial_throughput_per_minute Search trials evaluated per minute across active workers.",
        "# TYPE slm_qwen_optimizer_search_trial_throughput_per_minute gauge",
        f"slm_qwen_optimizer_search_trial_throughput_per_minute {summary_metrics['summary.search_trial_throughput_per_minute']}",
        "# HELP slm_qwen_optimizer_search_completed_trial_throughput_per_minute Completed search trials per minute across active workers.",
        "# TYPE slm_qwen_optimizer_search_completed_trial_throughput_per_minute gauge",
        f"slm_qwen_optimizer_search_completed_trial_throughput_per_minute {summary_metrics['summary.search_completed_trial_throughput_per_minute']}",
        "# HELP slm_qwen_optimizer_search_worker_wall_clock_seconds Search worker active wall-clock seconds.",
        "# TYPE slm_qwen_optimizer_search_worker_wall_clock_seconds gauge",
        f"slm_qwen_optimizer_search_worker_wall_clock_seconds {summary_metrics['summary.search_worker_wall_clock_total_seconds']}",
        "# HELP slm_qwen_optimizer_search_worker_utilization_ratio Search worker active time divided by available worker time.",
        "# TYPE slm_qwen_optimizer_search_worker_utilization_ratio gauge",
        f"slm_qwen_optimizer_search_worker_utilization_ratio {summary_metrics['summary.search_worker_utilization_ratio']}",
        "# HELP slm_qwen_optimizer_search_latency_skipped_total Search candidates whose latency benchmark was intentionally skipped.",
        "# TYPE slm_qwen_optimizer_search_latency_skipped_total gauge",
        f"slm_qwen_optimizer_search_latency_skipped_total {summary_metrics['summary.search_latency_skipped_count']}",
        "# HELP slm_qwen_optimizer_per_trial_optimizer_latency_source Configured latency source used for per-trial deferred optimizer feedback.",
        "# TYPE slm_qwen_optimizer_per_trial_optimizer_latency_source gauge",
        "slm_qwen_optimizer_per_trial_optimizer_latency_source"
        f'{{source="{_prometheus_label_value(report.per_trial_optimizer_latency_source)}"}} 1.0',
        "# HELP slm_qwen_optimizer_per_trial_materialized_probe_ran Materialized latency probes started during per-trial search.",
        "# TYPE slm_qwen_optimizer_per_trial_materialized_probe_ran gauge",
        "slm_qwen_optimizer_per_trial_materialized_probe_ran "
        f"{summary_metrics['summary.per_trial_materialized_probe_ran_count']}",
        "# HELP slm_qwen_optimizer_per_trial_materialized_probe_completed Materialized latency probes completed during per-trial search.",
        "# TYPE slm_qwen_optimizer_per_trial_materialized_probe_completed gauge",
        "slm_qwen_optimizer_per_trial_materialized_probe_completed "
        f"{summary_metrics['summary.per_trial_materialized_probe_completed_count']}",
        "# HELP slm_qwen_optimizer_per_trial_materialized_probe_failed Materialized latency probes failed during per-trial search.",
        "# TYPE slm_qwen_optimizer_per_trial_materialized_probe_failed gauge",
        "slm_qwen_optimizer_per_trial_materialized_probe_failed "
        f"{summary_metrics['summary.per_trial_materialized_probe_failed_count']}",
        "# HELP slm_qwen_optimizer_search_active_workers Search workers that processed at least one timed trial.",
        "# TYPE slm_qwen_optimizer_search_active_workers gauge",
        f"slm_qwen_optimizer_search_active_workers {summary_metrics['summary.search_active_worker_count']}",
        "# HELP slm_qwen_optimizer_search_active_gpus Search GPUs that processed at least one timed trial.",
        "# TYPE slm_qwen_optimizer_search_active_gpus gauge",
        f"slm_qwen_optimizer_search_active_gpus {summary_metrics['summary.search_active_gpu_count']}",
        "# HELP slm_qwen_optimizer_search_gpu_worker_density Search worker count assigned per GPU.",
        "# TYPE slm_qwen_optimizer_search_gpu_worker_density gauge",
        "# HELP slm_qwen_optimizer_search_gpu_trials Search trial count by GPU.",
        "# TYPE slm_qwen_optimizer_search_gpu_trials gauge",
        "# HELP slm_qwen_optimizer_search_worker_trials Search trial count by worker and GPU.",
        "# TYPE slm_qwen_optimizer_search_worker_trials gauge",
        "# HELP slm_qwen_optimizer_search_worker_throughput_per_minute Search trial throughput by worker and GPU.",
        "# TYPE slm_qwen_optimizer_search_worker_throughput_per_minute gauge",
        "# HELP slm_qwen_optimizer_uniform_attention_generated_choices Uniform all-layer attention width choices generated.",
        "# TYPE slm_qwen_optimizer_uniform_attention_generated_choices gauge",
        f"slm_qwen_optimizer_uniform_attention_generated_choices {summary_metrics['summary.uniform_attention_generated_choice_count']}",
        "# HELP slm_qwen_optimizer_uniform_attention_filtered_choices Uniform all-layer attention head-count choices filtered before search.",
        "# TYPE slm_qwen_optimizer_uniform_attention_filtered_choices gauge",
        f"slm_qwen_optimizer_uniform_attention_filtered_choices {summary_metrics['summary.uniform_attention_filtered_choice_count']}",
        "# HELP slm_qwen_optimizer_uniform_attention_materialization_safe Uniform attention choices are pre-filtered materialization-safe.",
        "# TYPE slm_qwen_optimizer_uniform_attention_materialization_safe gauge",
        f"slm_qwen_optimizer_uniform_attention_materialization_safe {summary_metrics['summary.uniform_attention_materialization_safe']}",
        "# HELP slm_qwen_optimizer_uniform_attention_samples Uniform all-layer attention sampled trials.",
        "# TYPE slm_qwen_optimizer_uniform_attention_samples gauge",
        f"slm_qwen_optimizer_uniform_attention_samples {summary_metrics['summary.uniform_attention_sample_count']}",
        "# HELP slm_qwen_optimizer_uniform_attention_passes Uniform all-layer attention completed trials.",
        "# TYPE slm_qwen_optimizer_uniform_attention_passes gauge",
        f"slm_qwen_optimizer_uniform_attention_passes {summary_metrics['summary.uniform_attention_pass_count']}",
        "# HELP slm_qwen_optimizer_uniform_attention_rejects Uniform all-layer attention quality-gate rejected trials.",
        "# TYPE slm_qwen_optimizer_uniform_attention_rejects gauge",
        f"slm_qwen_optimizer_uniform_attention_rejects {summary_metrics['summary.uniform_attention_reject_count']}",
        "# HELP slm_qwen_optimizer_uniform_attention_finalists Uniform all-layer attention finalist trials.",
        "# TYPE slm_qwen_optimizer_uniform_attention_finalists gauge",
        f"slm_qwen_optimizer_uniform_attention_finalists {summary_metrics['summary.uniform_attention_finalist_count']}",
        "# HELP slm_qwen_optimizer_uniform_attention_materialized Uniform all-layer attention materialized finalist trials.",
        "# TYPE slm_qwen_optimizer_uniform_attention_materialized gauge",
        f"slm_qwen_optimizer_uniform_attention_materialized {summary_metrics['summary.uniform_attention_materialized_count']}",
        "# HELP slm_qwen_optimizer_uniform_attention_query_heads_per_kv Query heads per KV unit used by uniform attention width pruning.",
        "# TYPE slm_qwen_optimizer_uniform_attention_query_heads_per_kv gauge",
        f"slm_qwen_optimizer_uniform_attention_query_heads_per_kv {summary_metrics['summary.uniform_attention_query_heads_per_kv']}",
        "# HELP slm_qwen_optimizer_uniform_attention_materializable_units Materializable attention units available for uniform attention width pruning.",
        "# TYPE slm_qwen_optimizer_uniform_attention_materializable_units gauge",
        f"slm_qwen_optimizer_uniform_attention_materializable_units {summary_metrics['summary.uniform_attention_materializable_unit_count']}",
        "# HELP slm_qwen_optimizer_uniform_attention_width_mode Uniform attention width pruning mode selected from discovered groups.",
        "# TYPE slm_qwen_optimizer_uniform_attention_width_mode gauge",
        f'slm_qwen_optimizer_uniform_attention_width_mode{{mode="{_prometheus_label_value(uniform_attention_mode)}"}} 1.0',
        "# HELP slm_qwen_optimizer_uniform_attention_availability_status Uniform attention search availability status.",
        "# TYPE slm_qwen_optimizer_uniform_attention_availability_status gauge",
        f'slm_qwen_optimizer_uniform_attention_availability_status{{status="{_prometheus_label_value(uniform_attention_status)}"}} 1.0',
        "# HELP slm_qwen_optimizer_uniform_attention_skipped_reasons Uniform attention width choices skipped by reason.",
        "# TYPE slm_qwen_optimizer_uniform_attention_skipped_reasons gauge",
        "# HELP slm_qwen_optimizer_global_mlp_generated_choices Global all-layer MLP width choices generated.",
        "# TYPE slm_qwen_optimizer_global_mlp_generated_choices gauge",
        f"slm_qwen_optimizer_global_mlp_generated_choices {summary_metrics['summary.global_mlp_generated_choice_count']}",
        "# HELP slm_qwen_optimizer_global_mlp_layer_count Layers covered by global all-layer MLP width choices.",
        "# TYPE slm_qwen_optimizer_global_mlp_layer_count gauge",
        f"slm_qwen_optimizer_global_mlp_layer_count {summary_metrics['summary.global_mlp_layer_count']}",
        "# HELP slm_qwen_optimizer_global_mlp_rank_count Rank positions available for global all-layer MLP width choices.",
        "# TYPE slm_qwen_optimizer_global_mlp_rank_count gauge",
        f"slm_qwen_optimizer_global_mlp_rank_count {summary_metrics['summary.global_mlp_rank_count']}",
        "# HELP slm_qwen_optimizer_global_mlp_skipped_reasons Global MLP width choices skipped by reason.",
        "# TYPE slm_qwen_optimizer_global_mlp_skipped_reasons gauge",
        "# HELP slm_qwen_optimizer_layer_local_attention_generated_choices Layer-local attention width choices generated.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_generated_choices gauge",
        f"slm_qwen_optimizer_layer_local_attention_generated_choices {summary_metrics['summary.layer_local_attention_generated_choice_count']}",
        "# HELP slm_qwen_optimizer_layer_local_attention_filtered_choices Layer-local attention choices filtered before search.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_filtered_choices gauge",
        f"slm_qwen_optimizer_layer_local_attention_filtered_choices {summary_metrics['summary.layer_local_attention_filtered_choice_count']}",
        "# HELP slm_qwen_optimizer_layer_local_attention_materialization_safe Layer-local attention choices are pre-filtered materialization-safe.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_materialization_safe gauge",
        f"slm_qwen_optimizer_layer_local_attention_materialization_safe {summary_metrics['summary.layer_local_attention_materialization_safe']}",
        "# HELP slm_qwen_optimizer_layer_local_attention_samples Layer-local attention sampled trials.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_samples gauge",
        f"slm_qwen_optimizer_layer_local_attention_samples {summary_metrics['summary.layer_local_attention_sample_count']}",
        "# HELP slm_qwen_optimizer_layer_local_attention_passes Layer-local attention completed trials.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_passes gauge",
        f"slm_qwen_optimizer_layer_local_attention_passes {summary_metrics['summary.layer_local_attention_pass_count']}",
        "# HELP slm_qwen_optimizer_layer_local_attention_rejects Layer-local attention quality-gate rejected trials.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_rejects gauge",
        f"slm_qwen_optimizer_layer_local_attention_rejects {summary_metrics['summary.layer_local_attention_reject_count']}",
        "# HELP slm_qwen_optimizer_layer_local_attention_finalists Layer-local attention finalist trials.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_finalists gauge",
        f"slm_qwen_optimizer_layer_local_attention_finalists {summary_metrics['summary.layer_local_attention_finalist_count']}",
        "# HELP slm_qwen_optimizer_layer_local_attention_materialized Layer-local attention materialized finalist trials.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_materialized gauge",
        f"slm_qwen_optimizer_layer_local_attention_materialized {summary_metrics['summary.layer_local_attention_materialized_count']}",
        "# HELP slm_qwen_optimizer_layer_local_attention_query_heads_per_kv Query heads per KV unit used by layer-local attention width pruning.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_query_heads_per_kv gauge",
        f"slm_qwen_optimizer_layer_local_attention_query_heads_per_kv {summary_metrics['summary.layer_local_attention_query_heads_per_kv']}",
        "# HELP slm_qwen_optimizer_layer_local_attention_materializable_units Materializable attention units available for layer-local attention width pruning.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_materializable_units gauge",
        f"slm_qwen_optimizer_layer_local_attention_materializable_units {summary_metrics['summary.layer_local_attention_materializable_unit_count']}",
        "# HELP slm_qwen_optimizer_layer_local_attention_width_mode Layer-local attention width pruning mode selected from discovered groups.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_width_mode gauge",
        f'slm_qwen_optimizer_layer_local_attention_width_mode{{mode="{_prometheus_label_value(layer_local_attention_mode)}"}} 1.0',
        "# HELP slm_qwen_optimizer_layer_local_attention_availability_status Layer-local attention search availability status.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_availability_status gauge",
        f'slm_qwen_optimizer_layer_local_attention_availability_status{{status="{_prometheus_label_value(layer_local_attention_status)}"}} 1.0',
        "# HELP slm_qwen_optimizer_layer_local_attention_skipped_reasons Layer-local attention width choices skipped by reason.",
        "# TYPE slm_qwen_optimizer_layer_local_attention_skipped_reasons gauge",
        "# HELP slm_qwen_optimizer_attention_width_mode_samples Attention width sampled trials by mode.",
        "# TYPE slm_qwen_optimizer_attention_width_mode_samples gauge",
        "# HELP slm_qwen_optimizer_attention_width_mode_passes Attention width completed trials by mode.",
        "# TYPE slm_qwen_optimizer_attention_width_mode_passes gauge",
        "# HELP slm_qwen_optimizer_attention_width_mode_rejects Attention width quality-gate rejected trials by mode.",
        "# TYPE slm_qwen_optimizer_attention_width_mode_rejects gauge",
        "# HELP slm_qwen_optimizer_attention_width_mode_pruned Attention width pruned trials by mode.",
        "# TYPE slm_qwen_optimizer_attention_width_mode_pruned gauge",
        "# HELP slm_qwen_optimizer_attention_width_mode_pass_rate Attention width pass rate by mode.",
        "# TYPE slm_qwen_optimizer_attention_width_mode_pass_rate gauge",
        "# HELP slm_qwen_optimizer_attention_width_mode_reject_rate Attention width quality-gate reject rate by mode.",
        "# TYPE slm_qwen_optimizer_attention_width_mode_reject_rate gauge",
        "# HELP slm_qwen_optimizer_attention_width_mode_best_reward Attention width best adaptive reward by mode.",
        "# TYPE slm_qwen_optimizer_attention_width_mode_best_reward gauge",
        "# HELP slm_qwen_optimizer_attention_width_mode_finalists Attention width finalist count by mode.",
        "# TYPE slm_qwen_optimizer_attention_width_mode_finalists gauge",
        "# HELP slm_qwen_optimizer_attention_width_mode_materialized Attention width materialized finalist count by mode.",
        "# TYPE slm_qwen_optimizer_attention_width_mode_materialized gauge",
        "# HELP slm_qwen_optimizer_pruning_runtime_exceptions Qwen optimizer pruning runtime exceptions.",
        "# TYPE slm_qwen_optimizer_pruning_runtime_exceptions gauge",
        f"slm_qwen_optimizer_pruning_runtime_exceptions {summary_metrics['summary.pruning_runtime_exception_count']}",
        "# HELP slm_qwen_optimizer_trial_failure_classifications Qwen optimizer failures by normalized classification.",
        "# TYPE slm_qwen_optimizer_trial_failure_classifications gauge",
        "# HELP slm_qwen_optimizer_unique_candidates Unique Qwen optimizer recipes sampled in the run.",
        "# TYPE slm_qwen_optimizer_unique_candidates gauge",
        f"slm_qwen_optimizer_unique_candidates {summary_metrics['summary.unique_candidate_count']}",
        "# HELP slm_qwen_optimizer_duplicate_candidates Duplicate Qwen optimizer recipes sampled in the run.",
        "# TYPE slm_qwen_optimizer_duplicate_candidates gauge",
        f"slm_qwen_optimizer_duplicate_candidates {summary_metrics['summary.duplicate_candidate_count']}",
        "# HELP slm_qwen_optimizer_duplicate_pruned Duplicate Qwen optimizer recipes pruned before evaluation.",
        "# TYPE slm_qwen_optimizer_duplicate_pruned gauge",
        f"slm_qwen_optimizer_duplicate_pruned {summary_metrics['summary.duplicate_pruned_count']}",
        "# HELP slm_qwen_optimizer_unique_candidate_rate Unique recipe share among sampled Qwen optimizer recipes.",
        "# TYPE slm_qwen_optimizer_unique_candidate_rate gauge",
        f"slm_qwen_optimizer_unique_candidate_rate {summary_metrics['summary.unique_candidate_rate']}",
        "# HELP slm_qwen_optimizer_duplicate_candidate_rate Duplicate recipe share among sampled Qwen optimizer recipes.",
        "# TYPE slm_qwen_optimizer_duplicate_candidate_rate gauge",
        f"slm_qwen_optimizer_duplicate_candidate_rate {summary_metrics['summary.duplicate_candidate_rate']}",
        "# HELP slm_qwen_optimizer_duplicate_pruned_rate Duplicate-pruned recipe share among sampled Qwen optimizer recipes.",
        "# TYPE slm_qwen_optimizer_duplicate_pruned_rate gauge",
        f"slm_qwen_optimizer_duplicate_pruned_rate {summary_metrics['summary.duplicate_pruned_rate']}",
        "# HELP slm_qwen_optimizer_completed_unique_candidate_rate Completed trial count divided by unique sampled recipes.",
        "# TYPE slm_qwen_optimizer_completed_unique_candidate_rate gauge",
        f"slm_qwen_optimizer_completed_unique_candidate_rate {summary_metrics['summary.completed_unique_candidate_rate']}",
        "# HELP slm_qwen_optimizer_estimated_search_space_size Estimated effective Qwen optimizer recipe count.",
        "# TYPE slm_qwen_optimizer_estimated_search_space_size gauge",
        f"slm_qwen_optimizer_estimated_search_space_size {summary_metrics['summary.estimated_search_space_size']}",
        "# HELP slm_qwen_optimizer_search_space_efficiency_warning Search-space efficiency warning flag.",
        "# TYPE slm_qwen_optimizer_search_space_efficiency_warning gauge",
        f"slm_qwen_optimizer_search_space_efficiency_warning {summary_metrics['summary.search_space_efficiency_warning']}",
        "# HELP slm_qwen_optimizer_search_space_efficiency_strict Search-space efficiency strict preflight flag.",
        "# TYPE slm_qwen_optimizer_search_space_efficiency_strict gauge",
        f"slm_qwen_optimizer_search_space_efficiency_strict {summary_metrics['summary.search_space_efficiency_strict']}",
        "# HELP slm_qwen_optimizer_checkpoints Qwen optimizer checkpoint materialization attempts.",
        "# TYPE slm_qwen_optimizer_checkpoints gauge",
        f"slm_qwen_optimizer_checkpoints {summary_metrics['summary.checkpoint_count']}",
        "# HELP slm_qwen_optimizer_checkpoints_retained Retained Qwen optimizer checkpoint materializations.",
        "# TYPE slm_qwen_optimizer_checkpoints_retained gauge",
        f"slm_qwen_optimizer_checkpoints_retained {summary_metrics['summary.checkpoint_retained_count']}",
        "# HELP slm_qwen_optimizer_actual_duration_seconds Qwen optimizer run wall-clock duration.",
        "# TYPE slm_qwen_optimizer_actual_duration_seconds gauge",
        f"slm_qwen_optimizer_actual_duration_seconds {summary_metrics['summary.actual_duration_seconds']}",
        "# HELP slm_qwen_optimizer_disk_free_gb Free disk space at the run output path.",
        "# TYPE slm_qwen_optimizer_disk_free_gb gauge",
        f"slm_qwen_optimizer_disk_free_gb {summary_metrics['disk.free_gb']}",
        "# HELP slm_qwen_optimizer_min_free_disk_gb Configured minimum free disk threshold.",
        "# TYPE slm_qwen_optimizer_min_free_disk_gb gauge",
        f"slm_qwen_optimizer_min_free_disk_gb {summary_metrics['disk.min_free_gb']}",
        "# HELP slm_qwen_optimizer_adaptive_reject_learning_enabled Adaptive reject learning enabled flag.",
        "# TYPE slm_qwen_optimizer_adaptive_reject_learning_enabled gauge",
        f"slm_qwen_optimizer_adaptive_reject_learning_enabled {summary_metrics['adaptive.reject_learning.enabled']}",
        "# HELP slm_qwen_optimizer_adaptive_reject_pruning_enabled Adaptive reject hard-pruning enabled flag.",
        "# TYPE slm_qwen_optimizer_adaptive_reject_pruning_enabled gauge",
        f"slm_qwen_optimizer_adaptive_reject_pruning_enabled {summary_metrics['adaptive.reject_learning.pruning_enabled']}",
        "# HELP slm_qwen_optimizer_adaptive_reject_quality_gate_rejections Quality-gate rejects observed by adaptive learning.",
        "# TYPE slm_qwen_optimizer_adaptive_reject_quality_gate_rejections gauge",
        f"slm_qwen_optimizer_adaptive_reject_quality_gate_rejections {summary_metrics['adaptive.reject_learning.total_quality_gate_rejections']}",
        "# HELP slm_qwen_optimizer_adaptive_reject_biased_regions Regions down-weighted by adaptive reject learning.",
        "# TYPE slm_qwen_optimizer_adaptive_reject_biased_regions gauge",
        f"slm_qwen_optimizer_adaptive_reject_biased_regions {summary_metrics['adaptive.reject_learning.biased_region_count']}",
        "# HELP slm_qwen_optimizer_adaptive_reject_pruned_regions Regions hard-pruned by adaptive reject learning.",
        "# TYPE slm_qwen_optimizer_adaptive_reject_pruned_regions gauge",
        f"slm_qwen_optimizer_adaptive_reject_pruned_regions {summary_metrics['adaptive.reject_learning.pruned_region_count']}",
        "# HELP slm_qwen_optimizer_adaptive_reject_region_samples Adaptive reject learning samples by region.",
        "# TYPE slm_qwen_optimizer_adaptive_reject_region_samples gauge",
        "# HELP slm_qwen_optimizer_adaptive_reject_region_rejects Adaptive reject learning quality-gate rejects by region.",
        "# TYPE slm_qwen_optimizer_adaptive_reject_region_rejects gauge",
        "# HELP slm_qwen_optimizer_adaptive_reject_region_reject_rate Adaptive reject learning reject rate by region.",
        "# TYPE slm_qwen_optimizer_adaptive_reject_region_reject_rate gauge",
        "# HELP slm_qwen_optimizer_adaptive_reject_region_action Adaptive reject learning action by region and action label.",
        "# TYPE slm_qwen_optimizer_adaptive_reject_region_action gauge",
        "# HELP slm_qwen_optimizer_adaptive_search_weights_enabled Adaptive search weights enabled flag.",
        "# TYPE slm_qwen_optimizer_adaptive_search_weights_enabled gauge",
        f"slm_qwen_optimizer_adaptive_search_weights_enabled {summary_metrics['adaptive.search_weights.enabled']}",
        "# HELP slm_qwen_optimizer_adaptive_search_weight_regions Adaptive search weight observed region count.",
        "# TYPE slm_qwen_optimizer_adaptive_search_weight_regions gauge",
        f"slm_qwen_optimizer_adaptive_search_weight_regions {summary_metrics['adaptive.search_weights.observed_region_count']}",
        "# HELP slm_qwen_optimizer_adaptive_search_weight_damped_regions Adaptive search weight damped region count.",
        "# TYPE slm_qwen_optimizer_adaptive_search_weight_damped_regions gauge",
        f"slm_qwen_optimizer_adaptive_search_weight_damped_regions {summary_metrics['adaptive.search_weights.damped_region_count']}",
        "# HELP slm_qwen_optimizer_adaptive_search_weight_boosted_regions Adaptive search weight boosted region count.",
        "# TYPE slm_qwen_optimizer_adaptive_search_weight_boosted_regions gauge",
        f"slm_qwen_optimizer_adaptive_search_weight_boosted_regions {summary_metrics['adaptive.search_weights.boosted_region_count']}",
        "# HELP slm_qwen_optimizer_adaptive_search_region_current_weight Adaptive search current sampling weight by region.",
        "# TYPE slm_qwen_optimizer_adaptive_search_region_current_weight gauge",
        "# HELP slm_qwen_optimizer_adaptive_search_region_reject_rate Adaptive search reject rate by region.",
        "# TYPE slm_qwen_optimizer_adaptive_search_region_reject_rate gauge",
        "# HELP slm_qwen_optimizer_adaptive_search_region_pass_rate Adaptive search pass rate by region.",
        "# TYPE slm_qwen_optimizer_adaptive_search_region_pass_rate gauge",
        "# HELP slm_qwen_optimizer_adaptive_search_region_best_reward Adaptive search best observed reward by region.",
        "# TYPE slm_qwen_optimizer_adaptive_search_region_best_reward gauge",
        "# HELP slm_qwen_optimizer_adaptive_search_region_action Adaptive search action by region and action label.",
        "# TYPE slm_qwen_optimizer_adaptive_search_region_action gauge",
        "# HELP slm_qwen_optimizer_generation_latency_seconds Generation-complete inference latency by source, quantile, and token budget.",
        "# TYPE slm_qwen_optimizer_generation_latency_seconds gauge",
        "# HELP slm_qwen_optimizer_generation_throughput_tokens_per_second Generation throughput by source and token budget.",
        "# TYPE slm_qwen_optimizer_generation_throughput_tokens_per_second gauge",
        "# HELP slm_qwen_optimizer_generation_gpu_memory_megabytes Generation benchmark GPU memory by source, scope, and token budget.",
        "# TYPE slm_qwen_optimizer_generation_gpu_memory_megabytes gauge",
        "# HELP slm_qwen_optimizer_generation_latency_context Generation latency context marker with max-token, benchmark iteration, and warmup iteration labels.",
        "# TYPE slm_qwen_optimizer_generation_latency_context gauge",
    ]
    uniform_skipped_reasons = dict(uniform_attention_summary.get("skipped", {}) or {})
    for reason, count in sorted(uniform_skipped_reasons.items()):
        labels = f'reason="{_prometheus_label_value(str(reason))}"'
        lines.append(f"slm_qwen_optimizer_uniform_attention_skipped_reasons{{{labels}}} {float(count or 0)}")
    global_mlp_skipped_reasons = dict(global_mlp_summary.get("skipped", {}) or {})
    for reason, count in sorted(global_mlp_skipped_reasons.items()):
        labels = f'reason="{_prometheus_label_value(str(reason))}"'
        lines.append(f"slm_qwen_optimizer_global_mlp_skipped_reasons{{{labels}}} {float(count or 0)}")
    layer_local_skipped_reasons = dict(layer_local_attention_summary.get("skipped", {}) or {})
    for reason, count in sorted(layer_local_skipped_reasons.items()):
        labels = f'reason="{_prometheus_label_value(str(reason))}"'
        lines.append(f"slm_qwen_optimizer_layer_local_attention_skipped_reasons{{{labels}}} {float(count or 0)}")
    for row in _attention_width_mode_outcome_summary(report):
        labels = f'mode="{_prometheus_label_value(str(row["mode"]))}"'
        lines.extend(
            [
                f"slm_qwen_optimizer_attention_width_mode_samples{{{labels}}} {float(row['sample_count'])}",
                f"slm_qwen_optimizer_attention_width_mode_passes{{{labels}}} {float(row['pass_count'])}",
                f"slm_qwen_optimizer_attention_width_mode_rejects{{{labels}}} {float(row['reject_count'])}",
                f"slm_qwen_optimizer_attention_width_mode_pruned{{{labels}}} {float(row['pruned_count'])}",
                f"slm_qwen_optimizer_attention_width_mode_pass_rate{{{labels}}} {float(row['pass_rate'])}",
                f"slm_qwen_optimizer_attention_width_mode_reject_rate{{{labels}}} {float(row['reject_rate'])}",
                f"slm_qwen_optimizer_attention_width_mode_best_reward{{{labels}}} {float(row['best_reward'])}",
                f"slm_qwen_optimizer_attention_width_mode_finalists{{{labels}}} {float(row['finalist_count'])}",
                f"slm_qwen_optimizer_attention_width_mode_materialized{{{labels}}} {float(row['materialized_count'])}",
            ]
        )
    for row in _adaptive_reject_distribution_rows(report):
        labels = (
            f'dimension="{_prometheus_label_value(str(row["dimension"]))}",'
            f'region="{_prometheus_label_value(str(row["region"]))}"'
        )
        action_labels = f'{labels},action="{_prometheus_label_value(str(row["action"]))}"'
        lines.extend(
            [
                f"slm_qwen_optimizer_adaptive_reject_region_samples{{{labels}}} {float(row['sample_count'])}",
                f"slm_qwen_optimizer_adaptive_reject_region_rejects{{{labels}}} {float(row['reject_count'])}",
                f"slm_qwen_optimizer_adaptive_reject_region_reject_rate{{{labels}}} {float(row['reject_rate'])}",
                f"slm_qwen_optimizer_adaptive_reject_region_action{{{action_labels}}} 1.0",
            ]
        )
    for row in _adaptive_search_weight_rows(report):
        labels = (
            f'dimension="{_prometheus_label_value(str(row["dimension"]))}",'
            f'region="{_prometheus_label_value(str(row["region"]))}"'
        )
        action_labels = f'{labels},action="{_prometheus_label_value(str(row["action"]))}"'
        lines.extend(
            [
                f"slm_qwen_optimizer_adaptive_search_region_current_weight{{{labels}}} {float(row['current_weight'])}",
                f"slm_qwen_optimizer_adaptive_search_region_reject_rate{{{labels}}} {float(row['reject_rate'])}",
                f"slm_qwen_optimizer_adaptive_search_region_pass_rate{{{labels}}} {float(row['pass_rate'])}",
                f"slm_qwen_optimizer_adaptive_search_region_best_reward{{{labels}}} {float(row['best_reward'])}",
                f"slm_qwen_optimizer_adaptive_search_region_action{{{action_labels}}} 1.0",
            ]
        )
    for row in _search_worker_density_rows(report):
        labels = f'gpu_device="{_prometheus_label_value(str(row["gpu_device"]))}"'
        lines.extend(
            [
                f"slm_qwen_optimizer_search_gpu_worker_density{{{labels}}} {float(row['worker_density'])}",
                f"slm_qwen_optimizer_search_gpu_trials{{{labels}}} {float(row['trial_count'])}",
            ]
        )
    for row in _search_worker_utilization_rows(report):
        labels = (
            f'worker_index="{_prometheus_label_value(str(row["worker_index"]))}",'
            f'gpu_device="{_prometheus_label_value(str(row["gpu_device"]))}"'
        )
        lines.extend(
            [
                f"slm_qwen_optimizer_search_worker_trials{{{labels}}} {float(row['trial_count'])}",
                f"slm_qwen_optimizer_search_worker_wall_clock_seconds{{{labels}}} {float(row['worker_wall_clock_seconds'])}",
                f"slm_qwen_optimizer_search_worker_throughput_per_minute{{{labels}}} {float(row['throughput_per_minute'])}",
            ]
        )
    classification_counts: dict[tuple[str, str], int] = {}
    for trial in report.trials:
        if not trial.failure_details:
            continue
        classification = str(trial.failure_details.get("classification", "trial_runtime_failure"))
        category = str(trial.failure_details.get("category", "runtime"))
        classification_counts[(classification, category)] = classification_counts.get((classification, category), 0) + 1
    for (classification, category), count in sorted(classification_counts.items()):
        labels = (
            f'classification="{_prometheus_label_value(classification)}",'
            f'category="{_prometheus_label_value(category)}"'
        )
        lines.append(f"slm_qwen_optimizer_trial_failure_classifications{{{labels}}} {float(count)}")
    for row in _generation_latency_rows(report):
        trial_number = "" if row["trial_number"] is None else str(row["trial_number"])
        max_tokens = "" if row["max_tokens"] is None else str(row["max_tokens"])
        iterations = "" if row["benchmark_iterations"] is None else str(row["benchmark_iterations"])
        warmup_iterations = (
            "" if row["benchmark_warmup_iterations"] is None else str(row["benchmark_warmup_iterations"])
        )
        generated_tokens = "" if row["generated_tokens"] is None else str(row["generated_tokens"])
        latency_semantics = str(row.get("latency_semantics", "generation_complete") or "generation_complete")
        labels = (
            f'latency_source="{_prometheus_label_value(str(row["latency_source"]))}",'
            f'latency_semantics="{_prometheus_label_value(latency_semantics)}",'
            f'quantile="{_prometheus_label_value(str(row["quantile"]))}",'
            f'max_tokens="{_prometheus_label_value(max_tokens)}",'
            f'benchmark_iterations="{_prometheus_label_value(iterations)}",'
            f'benchmark_warmup_iterations="{_prometheus_label_value(warmup_iterations)}",'
            f'generated_tokens="{_prometheus_label_value(generated_tokens)}",'
            f'candidate_id="{_prometheus_label_value(str(row["candidate_id"]))}",'
            f'trial_number="{_prometheus_label_value(trial_number)}"'
        )
        context_labels = (
            f'latency_source="{_prometheus_label_value(str(row["latency_source"]))}",'
            f'latency_semantics="{_prometheus_label_value(latency_semantics)}",'
            f'quantile="{_prometheus_label_value(str(row["quantile"]))}",'
            f'max_tokens="{_prometheus_label_value(max_tokens)}",'
            f'benchmark_iterations="{_prometheus_label_value(iterations)}",'
            f'benchmark_warmup_iterations="{_prometheus_label_value(warmup_iterations)}",'
            f'generated_tokens="{_prometheus_label_value(generated_tokens)}",'
            f'candidate_id="{_prometheus_label_value(str(row["candidate_id"]))}",'
            f'trial_number="{_prometheus_label_value(trial_number)}"'
        )
        lines.append(
            f"slm_qwen_optimizer_generation_latency_seconds{{{labels}}} "
            f"{float(row['generation_latency_seconds'])}"
        )
        if row["tokens_per_second"] is not None:
            lines.append(
                f"slm_qwen_optimizer_generation_throughput_tokens_per_second{{{labels}}} "
                f"{float(row['tokens_per_second'])}"
            )
        context_value = float(row["max_tokens"]) if row["max_tokens"] is not None else 0.0
        lines.append(f"slm_qwen_optimizer_generation_latency_context{{{context_labels}}} {context_value}")
    for row in _generation_memory_rows(report):
        trial_number = "" if row["trial_number"] is None else str(row["trial_number"])
        max_tokens = "" if row["max_tokens"] is None else str(row["max_tokens"])
        iterations = "" if row["benchmark_iterations"] is None else str(row["benchmark_iterations"])
        warmup_iterations = (
            "" if row["benchmark_warmup_iterations"] is None else str(row["benchmark_warmup_iterations"])
        )
        labels = (
            f'latency_source="{_prometheus_label_value(str(row["latency_source"]))}",'
            f'memory_scope="{_prometheus_label_value(str(row["memory_scope"]))}",'
            f'max_tokens="{_prometheus_label_value(max_tokens)}",'
            f'benchmark_iterations="{_prometheus_label_value(iterations)}",'
            f'benchmark_warmup_iterations="{_prometheus_label_value(warmup_iterations)}",'
            f'candidate_id="{_prometheus_label_value(str(row["candidate_id"]))}",'
            f'trial_number="{_prometheus_label_value(trial_number)}"'
        )
        lines.append(
            f"slm_qwen_optimizer_generation_gpu_memory_megabytes{{{labels}}} "
            f"{float(row['memory_megabytes'])}"
        )
    for trial in report.trials:
        failure_classification = str(trial.failure_details.get("classification", ""))
        failure_category = str(trial.failure_details.get("category", ""))
        labels = (
            f'candidate_id="{_prometheus_label_value(trial.candidate_id)}",'
            f'trial_number="{trial.trial_number}",'
            f'failure_classification="{_prometheus_label_value(failure_classification)}",'
            f'failure_category="{_prometheus_label_value(failure_category)}"'
        )
        lines.extend(
            [
                f"slm_qwen_optimizer_trial_finalist{{{labels}}} {1.0 if trial.finalist_candidate else 0.0}",
                f"slm_qwen_optimizer_trial_materialized{{{labels}}} {1.0 if trial.materialized else 0.0}",
                f"slm_qwen_optimizer_trial_calibrated{{{labels}}} {1.0 if 'deployment.latency_p95_seconds' in trial.metrics else 0.0}",
                f"slm_qwen_optimizer_trial_benchmark_isolation_applied{{{labels}}} "
                f"{float(trial.metrics.get('benchmark.isolation.applied', 0.0))}",
                f"slm_qwen_optimizer_trial_checkpoint_materialized{{{labels}}} "
                f"{float(trial.metrics.get('checkpoint.materialized', 0.0))}",
                f"slm_qwen_optimizer_trial_quality_proxy_microbatches{{{labels}}} "
                f"{float(trial.metrics.get('quality.proxy_microbatch_count', 0.0))}",
                f"slm_qwen_optimizer_trial_quality_proxy_skipped_zero_token_microbatches{{{labels}}} "
                f"{float(trial.metrics.get('quality.proxy_skipped_zero_token_microbatch_count', 0.0))}",
            ]
        )
    return "\n".join(lines) + "\n"


def _objective_latency_source(metrics: Mapping[str, float]) -> str:
    if metrics.get("objective.latency_source.deployment") == 1.0:
        return "deployment"
    if metrics.get("objective.latency_source.search_masked") == 1.0:
        return "search_masked"
    return "unknown"


def _width_materialization_label(metrics: Mapping[str, float]) -> str:
    if metrics.get("materialization.width_structural_tensor_surgery") == 1.0:
        return "structural_tensor_surgery"
    if metrics.get("materialization.width_dense_fallback") == 1.0:
        return "dense_mask_fallback"
    return ""


def _latency_claim_ready_label(metrics: Mapping[str, float]) -> bool:
    return metrics.get("materialization.latency_claim_ready") == 1.0


def _prometheus_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


if __name__ == "__main__":
    raise SystemExit(main())
