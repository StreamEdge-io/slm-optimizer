#!/usr/bin/env bash
set -euo pipefail

run_id="${SLM_QWEN_MULTI_RUN_ID:-issue-142-qwen-multi-objective}"
root="${SLM_QWEN_MULTI_ROOT:-/tmp/slm-optimizer-issue-142-qwen-multi-objective}"
experiment="${SLM_QWEN_MULTI_EXPERIMENT:-issue-142-qwen-multi-objective}"
study_name="${SLM_QWEN_MULTI_STUDY:-issue-142-qwen-multi-objective}"
optuna_storage_url="${SLM_QWEN_OPTUNA_STORAGE_URL:-}"
replay_enabled="${SLM_QWEN_REPLAY_ENABLED:-0}"
replay_source_priority="${SLM_QWEN_REPLAY_SOURCE_PRIORITY:-mlflow_then_job_dir}"
replay_source_job_dir="${SLM_QWEN_REPLAY_SOURCE_JOB_DIR:-}"
replay_source_mlflow_run_id="${SLM_QWEN_REPLAY_SOURCE_MLFLOW_RUN_ID:-}"
replay_selection_mode="${SLM_QWEN_REPLAY_SELECTION_MODE:-}"
replay_trial_numbers="${SLM_QWEN_REPLAY_TRIAL_NUMBERS:-}"
replay_strict_source_config="${SLM_QWEN_REPLAY_STRICT_SOURCE_CONFIG:-0}"
trial_count="${SLM_QWEN_MULTI_TRIALS:-2}"
tasks="${SLM_QWEN_TINYBENCH_TASKS:-tinyBenchmarks}"
device="${SLM_QWEN_MULTI_DEVICE:-cuda}"
benchmark_iterations="${SLM_QWEN_BENCHMARK_ITERATIONS:-3}"
benchmark_tokens="${SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS:-16}"
benchmark_isolation_mode="${SLM_QWEN_BENCHMARK_ISOLATION_MODE:-none}"
benchmark_isolation_interval_trials="${SLM_QWEN_BENCHMARK_ISOLATION_INTERVAL_TRIALS:-1}"
benchmark_isolation_sample_rate="${SLM_QWEN_BENCHMARK_ISOLATION_SAMPLE_RATE:-1.0}"
skip_baseline_benchmark="${SLM_QWEN_SKIP_BASELINE_BENCHMARK:-0}"
baseline_reuse_source_job="${SLM_QWEN_BASELINE_REUSE_SOURCE_JOB:-}"
baseline_reuse_source_dir="${SLM_QWEN_BASELINE_REUSE_SOURCE_DIR:-}"
baseline_reuse_mismatch_policy="${SLM_QWEN_BASELINE_REUSE_MISMATCH_POLICY:-fail}"
search_benchmark_iterations="${SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS:-$benchmark_iterations}"
search_benchmark_warmup_iterations="${SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS:-1}"
search_benchmark_tokens="${SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS:-$benchmark_tokens}"
per_trial_optimizer_latency_source="${SLM_QWEN_PER_TRIAL_OPTIMIZER_LATENCY_SOURCE:-search_proxy}"
materialized_probe_benchmark_iterations="${SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_ITERATIONS:-$search_benchmark_iterations}"
materialized_probe_benchmark_warmup_iterations="${SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_WARMUP_ITERATIONS:-$search_benchmark_warmup_iterations}"
materialized_probe_max_new_tokens="${SLM_QWEN_MATERIALIZED_PROBE_MAX_NEW_TOKENS:-$search_benchmark_tokens}"
baseline_gpu_devices="${SLM_QWEN_BASELINE_GPU_DEVICES:-}"
baseline_max_parallelism="${SLM_QWEN_BASELINE_MAX_PARALLELISM:-2}"
benchmark_gpu_devices="${SLM_QWEN_BENCHMARK_GPU_DEVICES:-}"
benchmark_max_parallelism="${SLM_QWEN_BENCHMARK_MAX_PARALLELISM:-2}"
materialization_policy="${SLM_QWEN_MATERIALIZATION_POLICY:-lean}"
kd_mode="${SLM_QWEN_KD_MODE:-qwen-teacher-student}"
kd_epochs="${SLM_QWEN_KD_EPOCHS:-100}"
kd_device_strategy="${SLM_QWEN_KD_DEVICE_STRATEGY:-auto}"
kd_teacher_device="${SLM_QWEN_KD_TEACHER_DEVICE:-}"
kd_student_device="${SLM_QWEN_KD_STUDENT_DEVICE:-}"
kd_optimizer="${SLM_QWEN_KD_OPTIMIZER:-sgd}"
kd_torch_dtype="${SLM_QWEN_KD_TORCH_DTYPE:-auto}"
kd_allow_high_memory="${SLM_QWEN_KD_ALLOW_HIGH_MEMORY:-0}"
kd_mlflow_log_interval="${SLM_QWEN_KD_MLFLOW_LOG_INTERVAL:-1}"
kd_gpu_devices="${SLM_QWEN_KD_GPU_DEVICES:-}"
finalist_materialization_parallelism="${SLM_QWEN_FINALIST_MATERIALIZATION_PARALLELISM:-1}"
finalist_top_k="${SLM_QWEN_FINALIST_TOP_K:-3}"
latency_calibration_count="${SLM_QWEN_LATENCY_CALIBRATION_COUNT:-3}"
latency_calibration_pct_gap_threshold="${SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD:-2.0}"
latency_calibration_min_relative_gap_aligned_rate="${SLM_QWEN_LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE:-0.5}"
latency_calibration_min_directional_agreement_rate="${SLM_QWEN_LATENCY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE:-0.6}"
latency_calibration_min_r_squared="${SLM_QWEN_LATENCY_CALIBRATION_MIN_R_SQUARED:-0.25}"
enable_deployment_confirmed_finalist_ranking="${SLM_QWEN_ENABLE_DEPLOYMENT_CONFIRMED_FINALIST_RANKING:-0}"
enable_checkpoint_materialization="${SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION:-0}"
checkpoint_interval_trials="${SLM_QWEN_CHECKPOINT_INTERVAL_TRIALS:-0}"
checkpoint_interval_seconds="${SLM_QWEN_CHECKPOINT_INTERVAL_SECONDS:-0}"
checkpoint_top_k="${SLM_QWEN_CHECKPOINT_TOP_K:-1}"
checkpoint_retention_limit="${SLM_QWEN_CHECKPOINT_RETENTION_LIMIT:-1}"
checkpoint_selection_mode="${SLM_QWEN_CHECKPOINT_SELECTION_MODE:-best_so_far}"
checkpoint_tinybenchmarks="${SLM_QWEN_CHECKPOINT_TINYBENCHMARKS:-1}"
min_free_disk_gb="${SLM_QWEN_MIN_FREE_DISK_GB:-50}"
run_until="${SLM_QWEN_RUN_UNTIL:-}"
min_duration_seconds="${SLM_QWEN_MIN_DURATION_SECONDS:-}"
max_deadline_trials="${SLM_QWEN_MAX_DEADLINE_TRIALS:-100000}"
fail_hard_on_candidate_failures="${SLM_QWEN_FAIL_HARD_ON_CANDIDATE_FAILURES:-0}"
min_cuda_compute_capability="${SLM_QWEN_MIN_CUDA_COMPUTE_CAPABILITY:-7.0}"
tinybench_limit="${SLM_QWEN_TINYBENCH_LIMIT:-}"
tinybench_generation_max_tokens="${SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS:-}"
width_keep_ratios="${SLM_QWEN_WIDTH_KEEP_RATIOS:-1.0}"
width_keep_ratios_by_target="${SLM_QWEN_WIDTH_KEEP_RATIOS_BY_TARGET:-}"
width_targets="${SLM_QWEN_WIDTH_TARGETS:-self_attn,mlp}"
width_group_layer_min="${SLM_QWEN_WIDTH_GROUP_LAYER_MIN:-}"
width_group_layer_max="${SLM_QWEN_WIDTH_GROUP_LAYER_MAX:-}"
width_group_targets="${SLM_QWEN_WIDTH_GROUP_TARGETS:-}"
width_group_max_groups_per_trial="${SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL:-1}"
width_group_max_groups_per_trial_by_target="${SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET:-}"
width_group_slots_enabled="${SLM_QWEN_WIDTH_GROUP_SLOTS_ENABLED:-0}"
width_group_search_mode="${SLM_QWEN_WIDTH_GROUP_SEARCH_MODE:-structured}"
width_recipe_bundle_catalog_seed="${SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_SEED:-1347}"
width_recipe_bundle_catalog_target="${SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_TARGET:-5000}"
width_recipe_bundle_catalog_hard_cap="${SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP:-50000}"
width_recipe_bundle_per_stratum_limit="${SLM_QWEN_WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT:-32}"
width_recipe_bundle_ranked_selection_enabled="${SLM_QWEN_WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED:-1}"
strict_search_space_efficiency="${SLM_QWEN_STRICT_SEARCH_SPACE_EFFICIENCY:-0}"
search_space_efficiency_duplicate_pruned_rate_warning="${SLM_QWEN_SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING:-0.20}"
search_space_efficiency_min_capacity_multiplier="${SLM_QWEN_SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER:-2.0}"
width_group_score_strategy="${SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY:-none}"
width_group_score_top_k_per_bucket="${SLM_QWEN_WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET:-}"
width_group_discovery_cache_mode="${SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_MODE:-auto}"
width_group_discovery_order="${SLM_QWEN_WIDTH_GROUP_DISCOVERY_ORDER:-cache,cuda,cpu}"
width_group_discovery_cache_dir="${SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_DIR:-}"
width_materialization_policy="${SLM_QWEN_WIDTH_MATERIALIZATION_POLICY:-hf_structural}"
uniform_attention_width_pruning_enabled="${SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED:-0}"
uniform_attention_heads_removed_per_layer="${SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER:-1}"
layer_local_attention_width_pruning_enabled="${SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED:-0}"
objective_priority_mode="${SLM_QWEN_OBJECTIVE_PRIORITY_MODE:-pareto}"
objective_quality_target_retention="${SLM_QWEN_OBJECTIVE_QUALITY_TARGET_RETENTION:-}"
objective_quality_weight="${SLM_QWEN_OBJECTIVE_QUALITY_WEIGHT:-1.0}"
objective_latency_weight="${SLM_QWEN_OBJECTIVE_LATENCY_WEIGHT:-1.0}"
heldout_prompt_file="${SLM_QWEN_HELDOUT_PROMPT_FILE:-}"
namespace="${K3S_MLFLOW_NAMESPACE:-mlflow}"
secret_name="${K3S_MLFLOW_SECRET_NAME:-mlflow-stack-secrets}"
mlflow_port="${K3S_MLFLOW_PORT:-15000}"
minio_port="${K3S_MINIO_PORT:-19000}"

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"

usage() {
  cat <<USAGE
Usage: scripts/k3s/run-qwen-multi-objective-toaster.sh

Run Qwen/Qwen2-1.5B multi-objective optimization on toaster.

Environment:
  SLM_QWEN_MULTI_RUN_ID              Run ID. Default: issue-142-qwen-multi-objective
  SLM_QWEN_MULTI_ROOT                Evidence/output root under /tmp.
  SLM_QWEN_MULTI_EXPERIMENT          MLflow experiment name.
  SLM_QWEN_MULTI_STUDY               Optuna study name.
  SLM_QWEN_REPLAY_ENABLED            Set to 1 to run materialization replay instead of search.
  SLM_QWEN_REPLAY_SOURCE_PRIORITY    mlflow_then_job_dir, job_dir_then_mlflow, mlflow_only, or job_dir_only.
  SLM_QWEN_REPLAY_SOURCE_JOB_DIR     Completed job output directory containing qwen-multi-objective-report.json.
  SLM_QWEN_REPLAY_SOURCE_MLFLOW_RUN_ID Completed MLflow summary run id containing qwen-multi-objective-report.json.
  SLM_QWEN_REPLAY_SELECTION_MODE     explicit or heuristic. Defaults from replay trial numbers.
  SLM_QWEN_REPLAY_TRIAL_NUMBERS      Comma-separated completed trial numbers for explicit replay.
  SLM_QWEN_REPLAY_STRICT_SOURCE_CONFIG Set to 1 to fail on missing/invalid source config.
  SLM_QWEN_OPTUNA_STORAGE_URL        Optional Optuna storage URL. Defaults to in-memory study.
  SLM_QWEN_MULTI_TRIALS              Trial count. Default: 2
  SLM_QWEN_HELDOUT_PROMPT_FILE       Required .txt/.json held-out prompt file for lean quality search.
  SLM_QWEN_TINYBENCH_TASKS           tinyBenchmarks task group/list. Default: tinyBenchmarks
  SLM_QWEN_TINYBENCH_LIMIT           Optional lm-eval limit for quick smoke.
  SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS Optional max generated tokens for tinyBenchmarks generate_until tasks.
  SLM_QWEN_WIDTH_KEEP_RATIOS         Comma-separated width keep ratios. Default: 1.0
  SLM_QWEN_WIDTH_KEEP_RATIOS_BY_TARGET Optional target-specific ratios, e.g. self_attn=0.95,0.99;mlp=0.90,0.95
  SLM_QWEN_WIDTH_TARGETS             Comma-separated width targets. Default: self_attn,mlp
  SLM_QWEN_WIDTH_GROUP_LAYER_MIN     Optional structured width-group minimum layer.
  SLM_QWEN_WIDTH_GROUP_LAYER_MAX     Optional structured width-group maximum layer.
  SLM_QWEN_WIDTH_GROUP_TARGETS       Optional structured width-group target-family constraint.
  SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL Maximum structured width groups per trial. Default: 1
  SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET Optional target caps, e.g. mlp=2;self_attn=0
  SLM_QWEN_WIDTH_GROUP_SLOTS_ENABLED Set to 1 to enable multi-slot structured group selection.
  SLM_QWEN_WIDTH_GROUP_SEARCH_MODE structured or prefiltered_categorical_bundles. Default: structured
  SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_SEED Deterministic recipe-bundle catalog seed. Default: 1347
  SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_TARGET Target recipe-bundle catalog size. Default: 5000
  SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP Hard recipe-bundle catalog cap. Default: 50000
  SLM_QWEN_WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT Maximum retained choices per catalog stratum. Default: 32
  SLM_QWEN_WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED Set to 0 to disable score-rank ordering in catalog strata.
  SLM_QWEN_STRICT_SEARCH_SPACE_EFFICIENCY Set to 1 to fail preflight on search-space efficiency warnings. Default: 0
  SLM_QWEN_SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING Duplicate-pruned warning threshold. Default: 0.20
  SLM_QWEN_SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER Minimum estimated capacity multiple vs trial count. Default: 2.0
  SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY Width-group scoring strategy: none or weight_magnitude. Default: none
  SLM_QWEN_WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET Optional top-k scored groups retained per target/layer bucket.
  SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_MODE auto, disabled, or overwrite. Default: auto
  SLM_QWEN_WIDTH_GROUP_DISCOVERY_ORDER Discovery priority order. Default: cache,cuda,cpu
  SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_DIR Optional persistent discovery cache directory override.
  SLM_QWEN_WIDTH_MATERIALIZATION_POLICY hf_structural or search_safe. Default: hf_structural
  SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED Set to 1 to expose uniform all-layer attention-head pruning. Default: 0
  SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER Comma-separated uniform head counts. Default: 1
  SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED Set to 1 to expose layer-local complete-KV-unit attention choices. Default: 0
  SLM_QWEN_OBJECTIVE_PRIORITY_MODE   pareto or quality_saturated_latency. Default: pareto
  SLM_QWEN_OBJECTIVE_QUALITY_TARGET_RETENTION Optional baseline-relative retention target for objective saturation.
  SLM_QWEN_OBJECTIVE_QUALITY_WEIGHT  Positive quality objective multiplier. Default: 1.0
  SLM_QWEN_OBJECTIVE_LATENCY_WEIGHT  Positive latency objective multiplier. Default: 1.0
  SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK Set to 1 for smoke-only dense width artifact materialization.
  SLM_QWEN_BENCHMARK_ITERATIONS      Latency benchmark iterations. Default: 3
  SLM_QWEN_BENCHMARK_ISOLATION_MODE  Per-trial deployment isolation: none, cache_clear, or full_unload. Default: none
  SLM_QWEN_BENCHMARK_ISOLATION_INTERVAL_TRIALS Apply isolation every N per-trial deployment benchmarks. Default: 1
  SLM_QWEN_BENCHMARK_ISOLATION_SAMPLE_RATE Deterministic isolation sample rate from 0.0 to 1.0. Default: 1.0
  SLM_QWEN_SKIP_BASELINE_BENCHMARK   Set to 1 to reuse a verified previous baseline instead of measuring a new baseline. Default: 0
  SLM_QWEN_BASELINE_REUSE_SOURCE_JOB Optional source job name recorded as baseline reuse provenance.
  SLM_QWEN_BASELINE_REUSE_SOURCE_DIR Previous job result directory containing baseline/qwen-baseline-report.json.
  SLM_QWEN_BASELINE_REUSE_MISMATCH_POLICY fail or warn when source compatibility does not match. Default: fail
  SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS Search proxy latency iterations. Default: SLM_QWEN_BENCHMARK_ITERATIONS
  SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS Search proxy latency warmup iterations. Default: 1
  SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS Search proxy latency max_new_tokens. Default: SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS
  SLM_QWEN_BASELINE_GPU_DEVICES      Optional comma-separated GPU IDs for parallel baseline accuracy/latency benchmarking.
  SLM_QWEN_BASELINE_MAX_PARALLELISM  Max concurrent baseline workers. Default: 2
  SLM_QWEN_BENCHMARK_GPU_DEVICES     Optional comma-separated GPU IDs for parallel finalist benchmarking.
  SLM_QWEN_BENCHMARK_MAX_PARALLELISM Max concurrent benchmark workers. Default: 2
  SLM_QWEN_MATERIALIZATION_POLICY    lean or per-trial. Default: lean
  SLM_QWEN_PER_TRIAL_OPTIMIZER_LATENCY_SOURCE Per-trial deferred optimizer latency source: search_proxy or materialized_probe. Default: search_proxy
  SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_ITERATIONS Materialized latency probe iterations. Default: SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS
  SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_WARMUP_ITERATIONS Materialized latency probe warmup iterations. Default: SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS
  SLM_QWEN_MATERIALIZED_PROBE_MAX_NEW_TOKENS Materialized latency probe max_new_tokens. Default: SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS
  SLM_QWEN_KD_MODE                   qwen-teacher-student, primitive, or disabled. Default: qwen-teacher-student
  SLM_QWEN_KD_EPOCHS                 KD epochs for materialized finalists. Default: 100
  SLM_QWEN_KD_DEVICE_STRATEGY        auto, single, or split. Default: auto
  SLM_QWEN_KD_TEACHER_DEVICE         Optional explicit teacher device, for example cuda:0
  SLM_QWEN_KD_STUDENT_DEVICE         Optional explicit student device, for example cuda:1
  SLM_QWEN_KD_OPTIMIZER              sgd or adamw. Default: sgd
  SLM_QWEN_KD_TORCH_DTYPE            auto, default, float16, bfloat16, or float32. Default: auto
  SLM_QWEN_KD_ALLOW_HIGH_MEMORY      Set to 1 to allow high-memory single-GPU KD modes.
  SLM_QWEN_KD_MLFLOW_LOG_INTERVAL    Log KD loss to MLflow every N epochs and always final epoch. Default: 1
  SLM_QWEN_KD_GPU_DEVICES            Optional comma-separated GPU IDs visible to each finalist materialization/KD worker.
  SLM_QWEN_FINALIST_MATERIALIZATION_PARALLELISM Max concurrent finalist materialization/KD workers. Default: 1
  SLM_QWEN_FINALIST_TOP_K            Additional top quality finalists. Default: 3
  SLM_QWEN_LATENCY_CALIBRATION_COUNT Calibration sample count. Default: 3
  SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD Relative calibration pair-gap threshold in percentage points. Default: 2.0
  SLM_QWEN_LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE Minimum healthy relative-gap aligned rate. Default: 0.5
  SLM_QWEN_LATENCY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE Minimum healthy directional agreement rate. Default: 0.6
  SLM_QWEN_LATENCY_CALIBRATION_MIN_R_SQUARED Minimum healthy R-squared. Default: 0.25
  SLM_QWEN_ENABLE_DEPLOYMENT_CONFIRMED_FINALIST_RANKING Set to 1 to reorder finalist report rows by deployment benchmarks when calibration is weak.
  SLM_QWEN_DISABLE_LATENCY_CALIBRATION Set to 1 to disable non-finalist calibration.
  SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION Set to 1 to enable periodic checkpoint materialization.
  SLM_QWEN_CHECKPOINT_INTERVAL_TRIALS Completed-trial interval for checkpoints. Default: 0
  SLM_QWEN_CHECKPOINT_INTERVAL_SECONDS Wall-clock interval for checkpoints. Default: 0
  SLM_QWEN_CHECKPOINT_TOP_K          Current top-K candidates to materialize per checkpoint. Default: 1
  SLM_QWEN_CHECKPOINT_RETENTION_LIMIT Local checkpoint generations to retain. Default: 1
  SLM_QWEN_CHECKPOINT_SELECTION_MODE best_so_far or interval_aligned. Default: best_so_far
  SLM_QWEN_CHECKPOINT_TINYBENCHMARKS Set to 0 to skip tinyBenchmarks for checkpoint materializations. Default: 1
  SLM_QWEN_MIN_FREE_DISK_GB          Minimum free disk guard in GiB. Default: 50
  SLM_QWEN_RUN_UNTIL                 Optional ISO-8601 or epoch deadline for soak mode.
  SLM_QWEN_MIN_DURATION_SECONDS      Optional minimum runtime for soak mode.
  SLM_QWEN_MAX_DEADLINE_TRIALS       Safety cap for deadline/min-duration mode. Default: 100000
  SLM_QWEN_FAIL_HARD_ON_CANDIDATE_FAILURES Set to 1 to fail when any candidate fails.
  SLM_QWEN_MIN_CUDA_COMPUTE_CAPABILITY Minimum visible GPU SM capability. Default: 7.0
  SLM_QWEN_INSTALL_BENCHMARK_DEPS    Set to 1 to install optional deps with pip if missing.
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

decode_secret_key() {
  local key="$1"
  kubectl -n "$namespace" get secret "$secret_name" -o "jsonpath={.data.${key}}" | base64 -d
}

wait_for_url() {
  local url="$1"
  local name="$2"
  for _ in $(seq 1 60); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      echo "$name is reachable at $url"
      return 0
    fi
    sleep 2
  done
  echo "$name did not become reachable at $url" >&2
  return 1
}

print_and_validate_cuda_devices() {
  if [[ "$device" == "cpu" ]]; then
    return 0
  fi
  if [[ "$device" != "cuda" && "$device" != "auto" ]]; then
    echo "Unsupported device mode for CUDA preflight: $device" >&2
    return 1
  fi
  SLM_QWEN_MULTI_DEVICE="$device" \
  SLM_QWEN_MIN_CUDA_COMPUTE_CAPABILITY="$min_cuda_compute_capability" \
  python3 - <<'PY'
import os
import sys

try:
    import torch
except Exception as exc:
    print(f"CUDA preflight skipped: torch import failed: {exc}", file=sys.stderr)
    raise

device_mode = os.environ["SLM_QWEN_MULTI_DEVICE"]
try:
    minimum_parts = os.environ["SLM_QWEN_MIN_CUDA_COMPUTE_CAPABILITY"].split(".")
    if len(minimum_parts) != 2:
        raise ValueError
    minimum = tuple(int(part) for part in minimum_parts)
except ValueError:
    print("CUDA preflight failed: SLM_QWEN_MIN_CUDA_COMPUTE_CAPABILITY must look like 7.0", file=sys.stderr)
    sys.exit(1)

if not torch.cuda.is_available():
    if device_mode == "auto":
        print("CUDA preflight skipped: device=auto and no CUDA device is available")
        sys.exit(0)
    print("CUDA preflight failed: device=cuda but torch.cuda.is_available() is false", file=sys.stderr)
    sys.exit(1)

unsupported = []
print("Visible CUDA devices:")
for index in range(torch.cuda.device_count()):
    name = torch.cuda.get_device_name(index)
    capability = torch.cuda.get_device_capability(index)
    print(f"  cuda:{index} {name} sm_{capability[0]}{capability[1]}")
    if capability < minimum:
        unsupported.append(f"cuda:{index} {name} sm_{capability[0]}{capability[1]}")

if unsupported:
    print(
        "CUDA preflight failed: visible GPU below required compute capability "
        + f"sm_{minimum[0]}{minimum[1]}: "
        + "; ".join(unsupported),
        file=sys.stderr,
    )
    sys.exit(1)
PY
}

mkdir -p "$root"

if ! python3 - <<'PY'
import importlib.util
import sys
missing = [name for name in ("optuna", "lm_eval") if importlib.util.find_spec(name) is None]
if missing:
    print(",".join(missing))
    sys.exit(1)
PY
then
  if [[ "${SLM_QWEN_INSTALL_BENCHMARK_DEPS:-0}" == "1" ]]; then
    python3 -m pip install \
      'optuna>=3.6' \
      'psycopg[binary]>=3.1' \
      'lm_eval[hf]>=0.4.0' \
      'datasets>=2.18' \
      'evaluate>=0.4' \
      'tinyBenchmarks @ git+https://github.com/felipemaiapolo/tinyBenchmarks.git' \
      'boto3>=1.34' \
      'mlflow>=2.17,<3'
  else
    echo "Missing benchmark dependencies. Install with:" >&2
    echo "  python3 -m pip install 'optuna>=3.6' 'psycopg[binary]>=3.1' 'lm_eval[hf]>=0.4.0' 'datasets>=2.18' 'evaluate>=0.4' 'tinyBenchmarks @ git+https://github.com/felipemaiapolo/tinyBenchmarks.git'" >&2
    echo "or rerun with SLM_QWEN_INSTALL_BENCHMARK_DEPS=1." >&2
    exit 1
  fi
fi

print_and_validate_cuda_devices

mlflow_log="$(mktemp)"
minio_log="$(mktemp)"
kubectl -n "$namespace" port-forward svc/mlflow "$mlflow_port:5000" >"$mlflow_log" 2>&1 &
mlflow_pid="$!"
kubectl -n "$namespace" port-forward svc/minio "$minio_port:9000" >"$minio_log" 2>&1 &
minio_pid="$!"
trap 'kill "$mlflow_pid" "$minio_pid" >/dev/null 2>&1 || true; rm -f "$mlflow_log" "$minio_log"' EXIT

wait_for_url "http://127.0.0.1:$mlflow_port/health" "MLflow"
wait_for_url "http://127.0.0.1:$minio_port/minio/health/ready" "MinIO"

export MLFLOW_S3_ENDPOINT_URL="http://127.0.0.1:$minio_port"
export AWS_ACCESS_KEY_ID
export AWS_SECRET_ACCESS_KEY
AWS_ACCESS_KEY_ID="$(decode_secret_key minio-access-key-id)"
AWS_SECRET_ACCESS_KEY="$(decode_secret_key minio-secret-access-key)"

args=(
  -m slm_optimizer.optimization.qwen_multi_objective
  --run-id "$run_id"
  --output-dir "$root"
  --device "$device"
  --trial-count "$trial_count"
  --study-name "$study_name"
  --tinybenchmarks-tasks "$tasks"
  --width-keep-ratios "$width_keep_ratios"
  --width-keep-ratios-by-target "$width_keep_ratios_by_target"
  --width-targets "$width_targets"
  --width-group-max-groups-per-trial "$width_group_max_groups_per_trial"
  --width-group-search-mode "$width_group_search_mode"
  --width-recipe-bundle-catalog-seed "$width_recipe_bundle_catalog_seed"
  --width-recipe-bundle-catalog-target "$width_recipe_bundle_catalog_target"
  --width-recipe-bundle-catalog-hard-cap "$width_recipe_bundle_catalog_hard_cap"
  --width-recipe-bundle-per-stratum-limit "$width_recipe_bundle_per_stratum_limit"
  --width-materialization-policy "$width_materialization_policy"
  --search-space-efficiency-duplicate-pruned-rate-warning "$search_space_efficiency_duplicate_pruned_rate_warning"
  --search-space-efficiency-min-capacity-multiplier "$search_space_efficiency_min_capacity_multiplier"
  --uniform-attention-heads-removed-per-layer "$uniform_attention_heads_removed_per_layer"
  --width-group-score-strategy "$width_group_score_strategy"
  --width-group-discovery-cache-mode "$width_group_discovery_cache_mode"
  --width-group-discovery-order "$width_group_discovery_order"
  --benchmark-iterations "$benchmark_iterations"
  --benchmark-max-new-tokens "$benchmark_tokens"
  --benchmark-isolation-mode "$benchmark_isolation_mode"
  --benchmark-isolation-interval-trials "$benchmark_isolation_interval_trials"
  --benchmark-isolation-sample-rate "$benchmark_isolation_sample_rate"
  --baseline-reuse-mismatch-policy "$baseline_reuse_mismatch_policy"
  --search-benchmark-iterations "$search_benchmark_iterations"
  --search-benchmark-warmup-iterations "$search_benchmark_warmup_iterations"
  --search-benchmark-max-new-tokens "$search_benchmark_tokens"
  --per-trial-optimizer-latency-source "$per_trial_optimizer_latency_source"
  --materialized-probe-benchmark-iterations "$materialized_probe_benchmark_iterations"
  --materialized-probe-benchmark-warmup-iterations "$materialized_probe_benchmark_warmup_iterations"
  --materialized-probe-max-new-tokens "$materialized_probe_max_new_tokens"
  --baseline-max-parallelism "$baseline_max_parallelism"
  --benchmark-max-parallelism "$benchmark_max_parallelism"
  --materialization-policy "$materialization_policy"
  --objective-priority-mode "$objective_priority_mode"
  --objective-quality-weight "$objective_quality_weight"
  --objective-latency-weight "$objective_latency_weight"
  --kd-mode "$kd_mode"
  --kd-epochs "$kd_epochs"
  --kd-device-strategy "$kd_device_strategy"
  --kd-optimizer "$kd_optimizer"
  --kd-torch-dtype "$kd_torch_dtype"
  --kd-mlflow-log-interval "$kd_mlflow_log_interval"
  --finalist-materialization-parallelism "$finalist_materialization_parallelism"
  --finalist-top-k "$finalist_top_k"
  --latency-calibration-count "$latency_calibration_count"
  --latency-calibration-pct-gap-threshold "$latency_calibration_pct_gap_threshold"
  --latency-calibration-min-relative-gap-aligned-rate "$latency_calibration_min_relative_gap_aligned_rate"
  --latency-calibration-min-directional-agreement-rate "$latency_calibration_min_directional_agreement_rate"
  --latency-calibration-min-r-squared "$latency_calibration_min_r_squared"
  --checkpoint-interval-trials "$checkpoint_interval_trials"
  --checkpoint-interval-seconds "$checkpoint_interval_seconds"
  --checkpoint-top-k "$checkpoint_top_k"
  --checkpoint-retention-limit "$checkpoint_retention_limit"
  --checkpoint-selection-mode "$checkpoint_selection_mode"
  --min-free-disk-gb "$min_free_disk_gb"
  --max-deadline-trials "$max_deadline_trials"
  --mlflow-tracking-uri "http://127.0.0.1:$mlflow_port"
  --mlflow-experiment-name "$experiment"
)

if [[ -n "$kd_teacher_device" ]]; then
  args+=(--kd-teacher-device "$kd_teacher_device")
fi

if [[ -n "$objective_quality_target_retention" ]]; then
  args+=(--objective-quality-target-retention "$objective_quality_target_retention")
fi

if [[ -n "$heldout_prompt_file" ]]; then
  args+=(--heldout-prompt-file "$heldout_prompt_file")
fi

if [[ -n "$kd_student_device" ]]; then
  args+=(--kd-student-device "$kd_student_device")
fi

if [[ -n "$kd_gpu_devices" ]]; then
  args+=(--kd-gpu-devices "$kd_gpu_devices")
fi

if [[ "$kd_allow_high_memory" == "1" ]]; then
  args+=(--kd-allow-high-memory)
fi

if [[ "${SLM_QWEN_DISABLE_LATENCY_CALIBRATION:-0}" == "1" ]]; then
  args+=(--disable-latency-calibration)
fi

if [[ "$enable_deployment_confirmed_finalist_ranking" == "1" ]]; then
  args+=(--enable-deployment-confirmed-finalist-ranking)
fi

if [[ -n "$baseline_gpu_devices" ]]; then
  args+=(--baseline-gpu-devices "$baseline_gpu_devices")
fi

if [[ -n "$benchmark_gpu_devices" ]]; then
  args+=(--benchmark-gpu-devices "$benchmark_gpu_devices")
fi

if [[ "$skip_baseline_benchmark" == "1" ]]; then
  args+=(--skip-baseline-benchmark)
fi
if [[ -n "$baseline_reuse_source_job" ]]; then
  args+=(--baseline-reuse-source-job "$baseline_reuse_source_job")
fi
if [[ -n "$baseline_reuse_source_dir" ]]; then
  args+=(--baseline-reuse-source-dir "$baseline_reuse_source_dir")
fi

if [[ "$enable_checkpoint_materialization" == "1" ]]; then
  args+=(--enable-checkpoint-materialization)
fi
if [[ "$checkpoint_tinybenchmarks" == "0" ]]; then
  args+=(--disable-checkpoint-tinybenchmarks)
fi

if [[ "${SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK:-0}" == "1" ]]; then
  args+=(--allow-width-dense-fallback)
fi

if [[ -n "$tinybench_limit" ]]; then
  args+=(--tinybenchmarks-limit "$tinybench_limit")
fi

if [[ "$replay_enabled" == "1" || -n "$replay_source_job_dir" || -n "$replay_source_mlflow_run_id" || -n "$replay_trial_numbers" ]]; then
  args+=(--enable-replay-materialization --replay-source-priority "$replay_source_priority")
fi

if [[ -n "$replay_source_job_dir" ]]; then
  args+=(--replay-source-job-dir "$replay_source_job_dir")
fi

if [[ -n "$replay_source_mlflow_run_id" ]]; then
  args+=(--replay-source-mlflow-run-id "$replay_source_mlflow_run_id")
fi

if [[ -n "$replay_selection_mode" ]]; then
  args+=(--replay-selection-mode "$replay_selection_mode")
fi

if [[ -n "$replay_trial_numbers" ]]; then
  args+=(--replay-trial-numbers "$replay_trial_numbers")
fi

if [[ "$replay_strict_source_config" == "1" ]]; then
  args+=(--replay-strict-source-config)
fi

if [[ -n "$tinybench_generation_max_tokens" ]]; then
  args+=(--tinybenchmarks-generation-max-tokens "$tinybench_generation_max_tokens")
fi

if [[ -n "$width_group_layer_min" ]]; then
  args+=(--width-group-layer-min "$width_group_layer_min")
fi

if [[ -n "$width_group_layer_max" ]]; then
  args+=(--width-group-layer-max "$width_group_layer_max")
fi

if [[ -n "$width_group_targets" ]]; then
  args+=(--width-group-targets "$width_group_targets")
fi

if [[ -n "$width_group_max_groups_per_trial_by_target" ]]; then
  args+=(--width-group-max-groups-per-trial-by-target "$width_group_max_groups_per_trial_by_target")
fi

if [[ -n "$width_group_score_top_k_per_bucket" ]]; then
  args+=(--width-group-score-top-k-per-bucket "$width_group_score_top_k_per_bucket")
fi

if [[ -n "$width_group_discovery_cache_dir" ]]; then
  args+=(--width-group-discovery-cache-dir "$width_group_discovery_cache_dir")
fi

if [[ "$width_group_slots_enabled" == "1" ]]; then
  args+=(--enable-width-group-slots)
fi

if [[ "$width_recipe_bundle_ranked_selection_enabled" == "0" ]]; then
  args+=(--disable-width-recipe-bundle-ranked-selection)
fi

if [[ "$uniform_attention_width_pruning_enabled" == "1" ]]; then
  args+=(--enable-uniform-attention-width-pruning)
fi

if [[ "$layer_local_attention_width_pruning_enabled" == "1" ]]; then
  args+=(--enable-layer-local-attention-width-pruning)
fi

if [[ -n "$run_until" ]]; then
  args+=(--run-until "$run_until")
fi

if [[ -n "$min_duration_seconds" ]]; then
  args+=(--min-duration-seconds "$min_duration_seconds")
fi

if [[ "$fail_hard_on_candidate_failures" == "1" ]]; then
  args+=(--fail-hard-on-candidate-failures)
fi

if [[ "$strict_search_space_efficiency" == "1" ]]; then
  args+=(--strict-search-space-efficiency)
fi

if [[ -n "$optuna_storage_url" ]]; then
  args+=(--optuna-storage-url "$optuna_storage_url")
fi

PYTHONPATH=src python3 "${args[@]}"

echo "Qwen multi-objective report: $root/qwen-multi-objective-report.json"
