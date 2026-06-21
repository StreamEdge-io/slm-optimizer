#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
manifest="${K3S_QWEN_MULTI_OBJECTIVE_JOB_TEMPLATE:-$repo_root/infra/k3s/orchestrator/qwen-multi-objective-job.yaml}"
namespace="${K3S_QWEN_MULTI_OBJECTIVE_NAMESPACE:-slm-training}"
job_name="${K3S_QWEN_MULTI_OBJECTIVE_JOB_NAME:-qwen-multi-objective-width-random-short-soak}"
image="${K3S_QWEN_MULTI_OBJECTIVE_IMAGE:-slm-optimizer:local}"
image_pull_policy="${K3S_QWEN_MULTI_OBJECTIVE_IMAGE_PULL_POLICY:-IfNotPresent}"
timeout="${K3S_QWEN_MULTI_OBJECTIVE_TIMEOUT:-7200s}"
mlflow_secret_name="${K3S_MLFLOW_SECRET_NAME:-mlflow-stack-secrets}"
mlflow_tracking_uri="${K3S_MLFLOW_TRACKING_URI:-http://mlflow.mlflow.svc.cluster.local:5000}"
mlflow_s3_endpoint_url="${K3S_MLFLOW_S3_ENDPOINT_URL:-http://minio.mlflow.svc.cluster.local:9000}"

run_id="${SLM_QWEN_MULTI_RUN_ID:-width-random-k3s-short-soak}"
run_until="${SLM_QWEN_RUN_UNTIL:-}"
min_duration_seconds="${SLM_QWEN_MIN_DURATION_SECONDS:-}"
experiment="${SLM_QWEN_MULTI_EXPERIMENT:-$job_name}"
host_output_root="${K3S_QWEN_MULTI_OBJECTIVE_HOST_OUTPUT_ROOT:-/home/streamedge/projects/slm-platform/job-results}"
output_timestamp="$(date -u +%Y%m%d%H%M%S)"
if [[ -n "${SLM_QWEN_MULTI_ROOT:-}" ]]; then
  output_root="$SLM_QWEN_MULTI_ROOT"
else
  output_root="$host_output_root/$experiment.$output_timestamp"
fi
study="${SLM_QWEN_MULTI_STUDY:-$run_id}"
trial_count="${SLM_QWEN_MULTI_TRIALS:-2}"
replay_enabled="${SLM_QWEN_REPLAY_ENABLED:-0}"
replay_source_priority="${SLM_QWEN_REPLAY_SOURCE_PRIORITY:-mlflow_then_job_dir}"
replay_source_job_dir="${SLM_QWEN_REPLAY_SOURCE_JOB_DIR:-}"
replay_source_mlflow_run_id="${SLM_QWEN_REPLAY_SOURCE_MLFLOW_RUN_ID:-}"
replay_selection_mode="${SLM_QWEN_REPLAY_SELECTION_MODE:-}"
replay_trial_numbers="${SLM_QWEN_REPLAY_TRIAL_NUMBERS:-}"
replay_strict_source_config="${SLM_QWEN_REPLAY_STRICT_SOURCE_CONFIG:-0}"
tinybench_tasks="${SLM_QWEN_TINYBENCH_TASKS:-tinyBenchmarks}"
tinybench_generation_max_tokens="${SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS:-}"
width_keep_ratios="${SLM_QWEN_WIDTH_KEEP_RATIOS:-0.95}"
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
depth_layer_min="${SLM_QWEN_DEPTH_LAYER_MIN:-20}"
depth_layer_max="${SLM_QWEN_DEPTH_LAYER_MAX:-26}"
depth_layer_counts="${SLM_QWEN_DEPTH_LAYER_COUNTS:-1,2}"
materialization_policy="${SLM_QWEN_MATERIALIZATION_POLICY:-lean}"
per_trial_kd_enabled="${SLM_QWEN_PER_TRIAL_KD_ENABLED:-0}"
per_trial_tinybenchmarks_enabled="${SLM_QWEN_PER_TRIAL_TINYBENCHMARKS_ENABLED:-0}"
per_trial_deployment_benchmark_mode="${SLM_QWEN_PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE:-deferred}"
per_trial_quality_gate_stage="${SLM_QWEN_PER_TRIAL_QUALITY_GATE_STAGE:-}"
deferred_benchmark_objective_latency_source="${SLM_QWEN_DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE:-search_proxy}"
per_trial_optimizer_latency_source="${SLM_QWEN_PER_TRIAL_OPTIMIZER_LATENCY_SOURCE:-search_proxy}"
objective_priority_mode="${SLM_QWEN_OBJECTIVE_PRIORITY_MODE:-pareto}"
objective_quality_target_retention="${SLM_QWEN_OBJECTIVE_QUALITY_TARGET_RETENTION:-}"
objective_quality_weight="${SLM_QWEN_OBJECTIVE_QUALITY_WEIGHT:-1.0}"
objective_latency_weight="${SLM_QWEN_OBJECTIVE_LATENCY_WEIGHT:-1.0}"
max_loss_regression="${SLM_QWEN_MAX_LOSS_REGRESSION:-0.05}"
heldout_prompt_file="${SLM_QWEN_HELDOUT_PROMPT_FILE:-}"
prompt_source="${SLM_QWEN_PROMPT_SOURCE:-}"
kd_prompt_file="${SLM_QWEN_KD_PROMPT_FILE:-}"
benchmark_prompt_file="${SLM_QWEN_BENCHMARK_PROMPT_FILE:-}"
tinybenchmarks_split_datasets="${SLM_QWEN_TINYBENCHMARK_SPLIT_DATASETS:-}"
tinybenchmarks_split_dataset_weights="${SLM_QWEN_TINYBENCHMARK_SPLIT_DATASET_WEIGHTS:-}"
tinybenchmarks_split_ratios="${SLM_QWEN_TINYBENCHMARK_SPLIT_RATIOS:-}"
tinybenchmarks_split_seed="${SLM_QWEN_TINYBENCHMARK_SPLIT_SEED:-1729}"
tinybenchmarks_split_version="${SLM_QWEN_TINYBENCHMARK_SPLIT_VERSION:-v1}"
tinybenchmarks_split_source_file="${SLM_QWEN_TINYBENCHMARK_SPLIT_SOURCE_FILE:-}"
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
finalist_top_k="${SLM_QWEN_FINALIST_TOP_K:-2}"
finalist_selection_mode="${SLM_QWEN_FINALIST_SELECTION_MODE:-quality_first}"
pareto_finalist_top_k="${SLM_QWEN_PARETO_FINALIST_TOP_K:-}"
latency_calibration_count="${SLM_QWEN_LATENCY_CALIBRATION_COUNT:-2}"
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
allow_width_dense_fallback="${SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK:-0}"
disable_latency_calibration="${SLM_QWEN_DISABLE_LATENCY_CALIBRATION:-0}"
benchmark_iterations="${SLM_QWEN_BENCHMARK_ITERATIONS:-2}"
benchmark_max_new_tokens="${SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS:-16}"
benchmark_prompt_batch_size="${SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE:-1}"
quality_proxy_batch_size="${SLM_QWEN_QUALITY_PROXY_BATCH_SIZE:-8}"
benchmark_torch_dtype="${SLM_QWEN_BENCHMARK_TORCH_DTYPE:-auto}"
benchmark_isolation_mode="${SLM_QWEN_BENCHMARK_ISOLATION_MODE:-none}"
benchmark_isolation_interval_trials="${SLM_QWEN_BENCHMARK_ISOLATION_INTERVAL_TRIALS:-1}"
benchmark_isolation_sample_rate="${SLM_QWEN_BENCHMARK_ISOLATION_SAMPLE_RATE:-1.0}"
save_baseline_artifact="${SLM_QWEN_SAVE_BASELINE_ARTIFACT:-0}"
skip_baseline_benchmark="${SLM_QWEN_SKIP_BASELINE_BENCHMARK:-0}"
baseline_reuse_source_job="${SLM_QWEN_BASELINE_REUSE_SOURCE_JOB:-}"
baseline_reuse_source_dir="${SLM_QWEN_BASELINE_REUSE_SOURCE_DIR:-}"
baseline_reuse_mismatch_policy="${SLM_QWEN_BASELINE_REUSE_MISMATCH_POLICY:-fail}"
search_benchmark_iterations="${SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS:-$benchmark_iterations}"
search_benchmark_warmup_iterations="${SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS:-1}"
search_benchmark_max_new_tokens="${SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS:-$benchmark_max_new_tokens}"
materialized_probe_benchmark_iterations="${SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_ITERATIONS:-$search_benchmark_iterations}"
materialized_probe_benchmark_warmup_iterations="${SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_WARMUP_ITERATIONS:-$search_benchmark_warmup_iterations}"
materialized_probe_max_new_tokens="${SLM_QWEN_MATERIALIZED_PROBE_MAX_NEW_TOKENS:-$search_benchmark_max_new_tokens}"
search_gpu_devices="${SLM_QWEN_SEARCH_GPU_DEVICES:-}"
search_parallelism="${SLM_QWEN_SEARCH_PARALLELISM:-}"
search_workers_per_gpu="${SLM_QWEN_SEARCH_WORKERS_PER_GPU:-1}"
baseline_gpu_devices="${SLM_QWEN_BASELINE_GPU_DEVICES:-}"
baseline_max_parallelism="${SLM_QWEN_BASELINE_MAX_PARALLELISM:-}"
benchmark_gpu_devices="${SLM_QWEN_BENCHMARK_GPU_DEVICES:-}"
benchmark_max_parallelism="${SLM_QWEN_BENCHMARK_MAX_PARALLELISM:-}"
min_free_disk_gb="${SLM_QWEN_MIN_FREE_DISK_GB:-50}"
max_deadline_trials="${SLM_QWEN_MAX_DEADLINE_TRIALS:-100000}"
fail_hard_on_candidate_failures="${SLM_QWEN_FAIL_HARD_ON_CANDIDATE_FAILURES:-0}"
adaptive_reject_learning_enabled="${SLM_QWEN_ADAPTIVE_REJECT_LEARNING_ENABLED:-1}"
adaptive_reject_pruning_enabled="${SLM_QWEN_ADAPTIVE_REJECT_PRUNING_ENABLED:-0}"
adaptive_reject_min_samples="${SLM_QWEN_ADAPTIVE_REJECT_MIN_SAMPLES:-50}"
adaptive_reject_confidence_threshold="${SLM_QWEN_ADAPTIVE_REJECT_CONFIDENCE_THRESHOLD:-0.85}"
adaptive_reject_max_bias_multiplier="${SLM_QWEN_ADAPTIVE_REJECT_MAX_BIAS_MULTIPLIER:-0.5}"
adaptive_search_weights_enabled="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHTS_ENABLED:-1}"
adaptive_search_weight_min_samples="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_SAMPLES:-50}"
adaptive_search_weight_reward_weight="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REWARD_WEIGHT:-1.0}"
adaptive_search_weight_reject_weight="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REJECT_WEIGHT:-0.75}"
adaptive_search_weight_exploration_weight="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_EXPLORATION_WEIGHT:-0.5}"
adaptive_search_weight_coverage_weight="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_COVERAGE_WEIGHT:-0.75}"
adaptive_search_weight_min_weight="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_WEIGHT:-0.20}"
adaptive_search_weight_max_weight="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MAX_WEIGHT:-2.50}"
adaptive_search_weight_hard_pruning_enabled="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNING_ENABLED:-0}"
adaptive_search_weight_hard_prune_min_samples="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_MIN_SAMPLES:-200}"
adaptive_search_weight_hard_prune_reject_rate="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_REJECT_RATE:-0.95}"
adaptive_search_weight_dimensions="${SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_DIMENSIONS:-depth_removed_count,depth_bucket,depth_layer,width_keep_ratio,width_target_family,width_group_layer}"
min_cuda_compute_capability="${SLM_QWEN_MIN_CUDA_COMPUTE_CAPABILITY:-7.0}"
gpu_count="${K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT:-2}"
cpu_request="${K3S_QWEN_MULTI_OBJECTIVE_CPU_REQUEST:-4}"
cpu_limit="${K3S_QWEN_MULTI_OBJECTIVE_CPU_LIMIT:-16}"
memory_request="${K3S_QWEN_MULTI_OBJECTIVE_MEMORY_REQUEST:-32Gi}"
memory_limit="${K3S_QWEN_MULTI_OBJECTIVE_MEMORY_LIMIT:-96Gi}"
active_deadline_buffer_seconds="${K3S_QWEN_ACTIVE_DEADLINE_BUFFER_SECONDS:-1800}"
active_deadline_seconds="${K3S_QWEN_MULTI_OBJECTIVE_ACTIVE_DEADLINE_SECONDS:-}"
lifecycle_validate="${K3S_QWEN_LIFECYCLE_VALIDATE:-1}"
lifecycle_validation_script="${K3S_QWEN_LIFECYCLE_VALIDATION_SCRIPT:-$repo_root/scripts/k3s/validate-qwen-multi-objective-soak-lifecycle-toaster.sh}"

container_gpu_ordinals() {
  local count="$1"
  local ordinals=()
  local i
  for ((i = 0; i < count; i++)); do
    ordinals+=("$i")
  done
  local IFS=,
  printf '%s' "${ordinals[*]}"
}

validate_k3s_gpu_devices() {
  local devices="$1"
  local count="$2"
  local variable_name="$3"
  local device

  [[ -z "$devices" ]] && return 0
  IFS=, read -r -a parsed_devices <<< "$devices"
  for device in "${parsed_devices[@]}"; do
    device="${device//[[:space:]]/}"
    [[ -z "$device" ]] && continue
    if [[ "$device" =~ ^[0-9]+$ ]] && ((device >= count)); then
      echo "invalid $variable_name=$devices for a k3s pod requesting $count GPU(s)" >&2
      echo "use container-visible CUDA ordinals, for example: $(container_gpu_ordinals "$count")" >&2
      echo "toaster host physical GPUs 1,2 are remapped inside the pod; do not pass host physical GPU IDs here" >&2
      exit 1
    fi
  done
}

validate_k3s_benchmark_gpu_devices() {
  validate_k3s_gpu_devices "$1" "$2" SLM_QWEN_BENCHMARK_GPU_DEVICES
}

validate_k3s_kd_gpu_devices() {
  validate_k3s_gpu_devices "$1" "$2" SLM_QWEN_KD_GPU_DEVICES
}

validate_k3s_search_gpu_devices() {
  validate_k3s_gpu_devices "$1" "$2" SLM_QWEN_SEARCH_GPU_DEVICES
}

validate_k3s_baseline_gpu_devices() {
  validate_k3s_gpu_devices "$1" "$2" SLM_QWEN_BASELINE_GPU_DEVICES
}

usage() {
  cat <<USAGE
Usage: scripts/k3s/run-qwen-multi-objective-job-toaster.sh

Launch the Qwen multi-objective short soak as a toaster k3s GPU Job.

Environment:
  K3S_QWEN_MULTI_OBJECTIVE_IMAGE       Job image. Default: slm-optimizer:local
  K3S_QWEN_MULTI_OBJECTIVE_NAMESPACE   Job namespace. Default: slm-training
  K3S_QWEN_MULTI_OBJECTIVE_JOB_NAME    Job name. Default: qwen-multi-objective-width-random-short-soak
  K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT   Requested GPUs. Default: 2
  K3S_QWEN_MULTI_OBJECTIVE_TIMEOUT     Wait timeout. Default: 7200s
  K3S_MLFLOW_SECRET_NAME               Same-namespace Secret with MinIO keys. Default: mlflow-stack-secrets
  K3S_MLFLOW_TRACKING_URI              In-cluster MLflow URI. Default: http://mlflow.mlflow.svc.cluster.local:5000
  K3S_MLFLOW_S3_ENDPOINT_URL           In-cluster MinIO URI. Default: http://minio.mlflow.svc.cluster.local:9000
  K3S_QWEN_MULTI_OBJECTIVE_CPU_REQUEST CPU request. Default: 4
  K3S_QWEN_MULTI_OBJECTIVE_CPU_LIMIT   CPU limit. Default: 16
  K3S_QWEN_MULTI_OBJECTIVE_MEMORY_REQUEST Memory request. Default: 32Gi
  K3S_QWEN_MULTI_OBJECTIVE_MEMORY_LIMIT Memory limit. Default: 96Gi
  K3S_QWEN_MULTI_OBJECTIVE_ACTIVE_DEADLINE_SECONDS Override Job activeDeadlineSeconds.
  K3S_QWEN_ACTIVE_DEADLINE_BUFFER_SECONDS Buffer added to deadline/min-duration active deadline. Default: 1800
  K3S_QWEN_MULTI_OBJECTIVE_HOST_OUTPUT_ROOT Persistent host output root for long soaks. Default: /home/streamedge/projects/slm-platform/job-results
  K3S_QWEN_LIFECYCLE_VALIDATE          Run post-job lifecycle validation. Default: 1
  K3S_QWEN_LIFECYCLE_EVIDENCE_DIR      Evidence output directory for lifecycle validation.
  SLM_QWEN_MULTI_TRIALS                Trial count. Default: 2
  SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS Optional max generated tokens for tinyBenchmarks generate_until tasks.
  SLM_QWEN_RUN_UNTIL                   Optional ISO-8601 or epoch deadline for long soak mode.
  SLM_QWEN_MIN_DURATION_SECONDS        Optional minimum runtime for long soak mode.
  SLM_QWEN_MAX_DEADLINE_TRIALS         Safety cap for deadline/min-duration mode. Default: 100000
  SLM_QWEN_FAIL_HARD_ON_CANDIDATE_FAILURES Set to 1 to fail the Job when any candidate fails.
  SLM_QWEN_ADAPTIVE_REJECT_LEARNING_ENABLED Set to 0 to disable adaptive learning from quality-gate rejects. Default: 1
  SLM_QWEN_ADAPTIVE_REJECT_PRUNING_ENABLED Set to 1 to hard-prune high-confidence reject regions. Default: 0
  SLM_QWEN_ADAPTIVE_REJECT_MIN_SAMPLES Minimum region samples before bias/prune action. Default: 50
  SLM_QWEN_ADAPTIVE_REJECT_CONFIDENCE_THRESHOLD Reject-rate threshold before action. Default: 0.85
  SLM_QWEN_ADAPTIVE_REJECT_MAX_BIAS_MULTIPLIER Objective multiplier for risky regions in bias-only mode. Default: 0.5
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHTS_ENABLED Set to 0 to disable adaptive depth/width search weights. Default: 1
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_SAMPLES Minimum region samples before reject damping applies. Default: 50
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REWARD_WEIGHT Reward contribution to region weights. Default: 1.0
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REJECT_WEIGHT Reject-rate contribution to region weights. Default: 0.75
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_EXPLORATION_WEIGHT Low-sample exploration contribution. Default: 0.5
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_COVERAGE_WEIGHT Underrepresented bucket recovery pressure. Default: 0.75
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_WEIGHT Minimum soft sampling weight. Default: 0.20
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MAX_WEIGHT Maximum soft sampling weight. Default: 2.50
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNING_ENABLED Set to 1 to allow hard pruning. Default: 0
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_MIN_SAMPLES Samples required before hard pruning. Default: 200
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_REJECT_RATE Reject rate required before hard pruning. Default: 0.95
  SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_DIMENSIONS Comma-separated adaptive dimensions. Default: depth_removed_count,depth_bucket,depth_layer,width_keep_ratio,width_target_family,width_group_layer
  SLM_QWEN_MAX_LOSS_REGRESSION        Max accepted search-time loss/perplexity regression. Default: 0.05
  SLM_QWEN_FINALIST_SELECTION_MODE    Extra top-k finalist ranking: quality_first, latency_first, throughput_first, or balanced. Default: quality_first
  SLM_QWEN_KD_MODE                     qwen-teacher-student, primitive, or disabled. Default: qwen-teacher-student
  SLM_QWEN_KD_EPOCHS                   KD epochs for materialized finalists. Default: 100
  SLM_QWEN_KD_DEVICE_STRATEGY          auto, single, or split. Default: auto
  SLM_QWEN_KD_TEACHER_DEVICE           Optional explicit teacher device, for example cuda:0
  SLM_QWEN_KD_STUDENT_DEVICE           Optional explicit student device, for example cuda:1
  SLM_QWEN_KD_OPTIMIZER                sgd or adamw. Default: sgd
  SLM_QWEN_KD_TORCH_DTYPE              auto, default, float16, bfloat16, or float32. Default: auto
  SLM_QWEN_KD_ALLOW_HIGH_MEMORY        Set to 1 to allow high-memory single-GPU KD modes.
  SLM_QWEN_KD_MLFLOW_LOG_INTERVAL      Log KD loss to MLflow every N epochs and always final epoch. Default: 1
  SLM_QWEN_KD_GPU_DEVICES              Optional comma-separated in-pod CUDA ordinals visible to each finalist materialization/KD worker.
  SLM_QWEN_FINALIST_MATERIALIZATION_PARALLELISM Max concurrent finalist materialization/KD workers. Default: 1
  SLM_QWEN_SEARCH_GPU_DEVICES          Comma-separated in-pod CUDA ordinals for parallel search workers. Default: derived from requested GPU count
  SLM_QWEN_SEARCH_PARALLELISM          Max concurrent search trials. Default: requested GPU count
  SLM_QWEN_SEARCH_WORKERS_PER_GPU      Max search workers assigned to each configured GPU. Default: 1
  SLM_QWEN_BASELINE_GPU_DEVICES        Optional comma-separated in-pod CUDA ordinals for parallel baseline accuracy/latency workers.
  SLM_QWEN_BASELINE_MAX_PARALLELISM    Max concurrent baseline workers. Default: requested GPU count
  SLM_QWEN_BENCHMARK_GPU_DEVICES       Optional comma-separated in-pod CUDA ordinals for parallel finalist benchmarking.
  SLM_QWEN_BENCHMARK_TORCH_DTYPE       Baseline/deployment benchmark model dtype: auto, default, float16, bfloat16, or float32. Default: auto
  SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE Prompt microbatch size for Qwen generation benchmarks. Default: 1
  SLM_QWEN_QUALITY_PROXY_BATCH_SIZE    Prompt microbatch size for quality-proxy heldout loss. Default: 8
  SLM_QWEN_BENCHMARK_ISOLATION_MODE    Per-trial deployment isolation: none, cache_clear, or full_unload. Default: none
  SLM_QWEN_BENCHMARK_ISOLATION_INTERVAL_TRIALS Apply isolation every N per-trial deployment benchmarks. Default: 1
  SLM_QWEN_BENCHMARK_ISOLATION_SAMPLE_RATE Deterministic isolation sample rate from 0.0 to 1.0. Default: 1.0
  SLM_QWEN_SAVE_BASELINE_ARTIFACT      Set to 1 to persist a local copy of the baseline model artifact before benchmarking. Default: 0
  SLM_QWEN_SKIP_BASELINE_BENCHMARK     Set to 1 to reuse a verified previous baseline instead of measuring a new baseline. Default: 0
  SLM_QWEN_BASELINE_REUSE_SOURCE_JOB   Optional source job name recorded as baseline reuse provenance.
  SLM_QWEN_BASELINE_REUSE_SOURCE_DIR   Previous job result directory containing baseline/qwen-baseline-report.json.
  SLM_QWEN_BASELINE_REUSE_MISMATCH_POLICY fail or warn when source compatibility does not match. Default: fail
  SLM_QWEN_BENCHMARK_MAX_PARALLELISM   Max concurrent benchmark workers. Default: requested GPU count
  SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS Search proxy latency iterations. Default: SLM_QWEN_BENCHMARK_ITERATIONS
  SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS Search proxy latency warmup iterations. Default: 1
  SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS Search proxy latency max_new_tokens. Default: SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS
  SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION Set to 1 for periodic checkpoint finalist materialization.
  SLM_QWEN_CHECKPOINT_INTERVAL_TRIALS  Completed-trial interval for checkpoints. Default: 0
  SLM_QWEN_CHECKPOINT_INTERVAL_SECONDS Wall-clock interval for checkpoints. Default: 0
  SLM_QWEN_CHECKPOINT_TOP_K            Current top-K candidates to materialize per checkpoint. Default: 1
  SLM_QWEN_CHECKPOINT_RETENTION_LIMIT  Local checkpoint generations to retain. Default: 1
  SLM_QWEN_CHECKPOINT_SELECTION_MODE   best_so_far or interval_aligned. Default: best_so_far
  SLM_QWEN_CHECKPOINT_TINYBENCHMARKS   Set to 0 to skip tinyBenchmarks for checkpoint materializations. Default: 1
  SLM_QWEN_PARETO_FINALIST_TOP_K       Optional cap for retained Pareto finalists. Unset keeps all.
  SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD Relative calibration pair-gap threshold in percentage points. Default: 2.0
  SLM_QWEN_LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE Minimum healthy relative-gap aligned rate. Default: 0.5
  SLM_QWEN_LATENCY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE Minimum healthy directional agreement rate. Default: 0.6
  SLM_QWEN_LATENCY_CALIBRATION_MIN_R_SQUARED Minimum healthy R-squared. Default: 0.25
  SLM_QWEN_ENABLE_DEPLOYMENT_CONFIRMED_FINALIST_RANKING Set to 1 to reorder finalist report rows by deployment benchmarks when calibration is weak.
  SLM_QWEN_WIDTH_KEEP_RATIOS           Width keep ratios. Default: 0.95
  SLM_QWEN_WIDTH_KEEP_RATIOS_BY_TARGET Optional target-specific ratios, e.g. self_attn=0.95,0.99;mlp=0.90,0.95
  SLM_QWEN_WIDTH_TARGETS               Width targets. Default: self_attn,mlp
  SLM_QWEN_WIDTH_GROUP_LAYER_MIN       Optional structured width-group minimum layer.
  SLM_QWEN_WIDTH_GROUP_LAYER_MAX       Optional structured width-group maximum layer.
  SLM_QWEN_WIDTH_GROUP_TARGETS         Optional structured width-group target-family constraint.
  SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL Maximum structured width groups per trial. Default: 1
  SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET Optional target caps, e.g. mlp=2;self_attn=0
  SLM_QWEN_WIDTH_GROUP_SLOTS_ENABLED   Set to 1 to enable multi-slot structured group selection.
  SLM_QWEN_WIDTH_GROUP_SEARCH_MODE     structured or prefiltered_categorical_bundles. Default: structured
  SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_SEED Deterministic recipe-bundle catalog seed. Default: 1347
  SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_TARGET Target recipe-bundle catalog size. Default: 5000
  SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP Hard recipe-bundle catalog cap. Default: 50000
  SLM_QWEN_WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT Maximum retained choices per catalog stratum. Default: 32
  SLM_QWEN_WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED Set to 0 to disable score-rank ordering in catalog strata.
  SLM_QWEN_STRICT_SEARCH_SPACE_EFFICIENCY Set to 1 to fail preflight on search-space efficiency warnings. Default: 0
  SLM_QWEN_SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING Duplicate-pruned warning threshold. Default: 0.20
  SLM_QWEN_SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER Minimum estimated capacity multiple vs trial count. Default: 2.0
  SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY  Width-group scoring strategy: none or weight_magnitude. Default: none
  SLM_QWEN_WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET Optional top-k scored groups retained per target/layer bucket.
  SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_MODE auto, disabled, or overwrite. Default: auto
  SLM_QWEN_WIDTH_GROUP_DISCOVERY_ORDER Discovery priority order. Default: cache,cuda,cpu
  SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_DIR Optional persistent discovery cache directory override.
  SLM_QWEN_WIDTH_MATERIALIZATION_POLICY hf_structural or search_safe. Default: hf_structural
  SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED Set to 1 to expose uniform all-layer attention-head pruning. Default: 0
  SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER Comma-separated uniform head counts. Default: 1
  SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED Set to 1 to expose layer-local complete-KV-unit attention choices. Default: 0
  SLM_QWEN_DEPTH_LAYER_MIN              Optional depth layer minimum index.
  SLM_QWEN_DEPTH_LAYER_MAX              Optional depth layer maximum index.
  SLM_QWEN_DEPTH_LAYER_COUNTS           Optional comma-separated depth removal window sizes (e.g. 1,2).
  SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK  Dense fallback for smoke materialization. Default: 0
  SLM_QWEN_PER_TRIAL_KD_ENABLED        Set to 1 to run KD for accepted per-trial candidates. Default: 0
  SLM_QWEN_PER_TRIAL_TINYBENCHMARKS_ENABLED Set to 1 to run tinyBenchmarks for accepted per-trial candidates. Default: 0
  SLM_QWEN_PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE Per-trial deployment benchmark mode: deferred, inline, disabled. Default: deferred
  SLM_QWEN_PER_TRIAL_QUALITY_GATE_STAGE Per-trial quality gate stage: masked_proxy, post_materialization, post_kd_materialized, disabled. Default: policy-aware
  SLM_QWEN_DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE Objective latency source while deferred: search_proxy or placeholder. Default: search_proxy
  SLM_QWEN_PER_TRIAL_OPTIMIZER_LATENCY_SOURCE Per-trial deferred optimizer latency source: search_proxy or materialized_probe. Default: search_proxy
  SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_ITERATIONS Materialized latency probe iterations. Default: SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS
  SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_WARMUP_ITERATIONS Materialized latency probe warmup iterations. Default: SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS
  SLM_QWEN_MATERIALIZED_PROBE_MAX_NEW_TOKENS Materialized latency probe max_new_tokens. Default: SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ -z "$search_gpu_devices" && "$gpu_count" =~ ^[0-9]+$ ]]; then
  search_gpu_devices="$(container_gpu_ordinals "$gpu_count")"
fi
if [[ -z "$search_parallelism" && "$gpu_count" =~ ^[0-9]+$ ]]; then
  search_parallelism="$gpu_count"
fi
if [[ -z "$search_parallelism" ]]; then
  search_parallelism="1"
fi
if [[ -z "$baseline_max_parallelism" && "$gpu_count" =~ ^[0-9]+$ ]]; then
  baseline_max_parallelism="$gpu_count"
fi
if [[ -z "$baseline_max_parallelism" ]]; then
  baseline_max_parallelism="1"
fi
if [[ -z "$benchmark_max_parallelism" && "$gpu_count" =~ ^[0-9]+$ ]]; then
  benchmark_max_parallelism="$gpu_count"
fi
if [[ -z "$benchmark_max_parallelism" ]]; then
  benchmark_max_parallelism="1"
fi

if [[ -z "$benchmark_gpu_devices" && "$gpu_count" =~ ^[0-9]+$ && "$benchmark_max_parallelism" =~ ^[0-9]+$ ]] &&
  ((gpu_count > 1 && benchmark_max_parallelism > 1)); then
  benchmark_gpu_devices="$(container_gpu_ordinals "$gpu_count")"
fi
if [[ -z "$baseline_gpu_devices" && "$gpu_count" =~ ^[0-9]+$ && "$baseline_max_parallelism" =~ ^[0-9]+$ ]] &&
  ((gpu_count > 1 && baseline_max_parallelism > 1)); then
  baseline_gpu_devices="$(container_gpu_ordinals "$gpu_count")"
fi
if [[ "$gpu_count" =~ ^[0-9]+$ ]]; then
  validate_k3s_search_gpu_devices "$search_gpu_devices" "$gpu_count"
  validate_k3s_baseline_gpu_devices "$baseline_gpu_devices" "$gpu_count"
  validate_k3s_benchmark_gpu_devices "$benchmark_gpu_devices" "$gpu_count"
  validate_k3s_kd_gpu_devices "$kd_gpu_devices" "$gpu_count"
fi

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
fi

if [[ ! -f "$manifest" ]]; then
  echo "missing manifest template: $manifest" >&2
  exit 1
fi

kubectl create namespace "$namespace" --dry-run=client -o yaml | kubectl apply -f -

if ! kubectl get secret -n "$namespace" "$mlflow_secret_name" >/dev/null 2>&1; then
  echo "missing same-namespace MLflow client Secret: $namespace/$mlflow_secret_name" >&2
  echo "run scripts/k3s/deploy-mlflow-stack-toaster.sh from 12.11 to sync MinIO client keys into $namespace" >&2
  exit 1
fi

for key in minio-access-key-id minio-secret-access-key; do
  if [[ "$(kubectl get secret -n "$namespace" "$mlflow_secret_name" -o "go-template={{ if index .data \"$key\" }}present{{ end }}")" != "present" ]]; then
    echo "missing key $key in Secret $namespace/$mlflow_secret_name" >&2
    echo "run scripts/k3s/deploy-mlflow-stack-toaster.sh from 12.11 to refresh the MLflow client Secret" >&2
    exit 1
  fi
done

if [[ -z "$active_deadline_seconds" && ( -n "$run_until" || -n "$min_duration_seconds" ) ]]; then
  active_deadline_seconds="$(
    SLM_QWEN_RUN_UNTIL="$run_until" \
    SLM_QWEN_MIN_DURATION_SECONDS="$min_duration_seconds" \
    K3S_QWEN_ACTIVE_DEADLINE_BUFFER_SECONDS="$active_deadline_buffer_seconds" \
    python3 - <<'PY'
from __future__ import annotations

import datetime as dt
import os

durations: list[float] = []
run_until = os.environ.get("SLM_QWEN_RUN_UNTIL", "")
if run_until:
    now = dt.datetime.now(dt.timezone.utc)
    try:
        target = dt.datetime.fromtimestamp(float(run_until), tz=dt.timezone.utc)
    except ValueError:
        value = run_until[:-1] + "+00:00" if run_until.endswith("Z") else run_until
        target = dt.datetime.fromisoformat(value)
        if target.tzinfo is None:
            target = target.replace(tzinfo=dt.timezone.utc)
        else:
            target = target.astimezone(dt.timezone.utc)
    durations.append(max(0.0, (target - now).total_seconds()))
min_duration = os.environ.get("SLM_QWEN_MIN_DURATION_SECONDS", "")
if min_duration:
    durations.append(float(min_duration))
buffer_seconds = int(float(os.environ["K3S_QWEN_ACTIVE_DEADLINE_BUFFER_SECONDS"]))
print(max(60, int(max(durations) + buffer_seconds)))
PY
  )"
fi

active_deadline_seconds_block=""
if [[ -n "$active_deadline_seconds" ]]; then
  active_deadline_seconds_block="activeDeadlineSeconds: $active_deadline_seconds"
fi

rendered="$(mktemp)"
cleanup() {
  rm -f "$rendered"
}
trap cleanup EXIT

sed \
  -e "s|__ACTIVE_DEADLINE_SECONDS_BLOCK__|$active_deadline_seconds_block|g" \
  -e "s|__NAMESPACE__|$namespace|g" \
  -e "s|__JOB_NAME__|$job_name|g" \
  -e "s|__IMAGE__|$image|g" \
  -e "s|__IMAGE_PULL_POLICY__|$image_pull_policy|g" \
  -e "s|__MLFLOW_SECRET_NAME__|$mlflow_secret_name|g" \
  -e "s|__MLFLOW_TRACKING_URI__|$mlflow_tracking_uri|g" \
  -e "s|__MLFLOW_S3_ENDPOINT_URL__|$mlflow_s3_endpoint_url|g" \
  -e "s|__RUN_ID__|$run_id|g" \
  -e "s|__OUTPUT_ROOT__|$output_root|g" \
  -e "s|__EXPERIMENT__|$experiment|g" \
  -e "s|__STUDY__|$study|g" \
  -e "s|__TRIAL_COUNT__|$trial_count|g" \
  -e "s|__REPLAY_ENABLED__|$replay_enabled|g" \
  -e "s|__REPLAY_SOURCE_PRIORITY__|$replay_source_priority|g" \
  -e "s|__REPLAY_SOURCE_JOB_DIR__|$replay_source_job_dir|g" \
  -e "s|__REPLAY_SOURCE_MLFLOW_RUN_ID__|$replay_source_mlflow_run_id|g" \
  -e "s|__REPLAY_SELECTION_MODE__|$replay_selection_mode|g" \
  -e "s|__REPLAY_TRIAL_NUMBERS__|$replay_trial_numbers|g" \
  -e "s|__REPLAY_STRICT_SOURCE_CONFIG__|$replay_strict_source_config|g" \
  -e "s|__TINYBENCH_TASKS__|$tinybench_tasks|g" \
  -e "s|__TINYBENCH_GENERATION_MAX_TOKENS__|$tinybench_generation_max_tokens|g" \
  -e "s|__WIDTH_KEEP_RATIOS__|$width_keep_ratios|g" \
  -e "s|__WIDTH_KEEP_RATIOS_BY_TARGET__|$width_keep_ratios_by_target|g" \
  -e "s|__WIDTH_TARGETS__|$width_targets|g" \
  -e "s|__WIDTH_GROUP_LAYER_MIN__|$width_group_layer_min|g" \
  -e "s|__WIDTH_GROUP_LAYER_MAX__|$width_group_layer_max|g" \
  -e "s|__WIDTH_GROUP_TARGETS__|$width_group_targets|g" \
  -e "s|__WIDTH_GROUP_MAX_GROUPS_PER_TRIAL__|$width_group_max_groups_per_trial|g" \
  -e "s|__WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET__|$width_group_max_groups_per_trial_by_target|g" \
  -e "s|__WIDTH_GROUP_SLOTS_ENABLED__|$width_group_slots_enabled|g" \
  -e "s|__WIDTH_GROUP_SEARCH_MODE__|$width_group_search_mode|g" \
  -e "s|__WIDTH_RECIPE_BUNDLE_CATALOG_SEED__|$width_recipe_bundle_catalog_seed|g" \
  -e "s|__WIDTH_RECIPE_BUNDLE_CATALOG_TARGET__|$width_recipe_bundle_catalog_target|g" \
  -e "s|__WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP__|$width_recipe_bundle_catalog_hard_cap|g" \
  -e "s|__WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT__|$width_recipe_bundle_per_stratum_limit|g" \
  -e "s|__WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED__|$width_recipe_bundle_ranked_selection_enabled|g" \
  -e "s|__STRICT_SEARCH_SPACE_EFFICIENCY__|$strict_search_space_efficiency|g" \
  -e "s|__SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING__|$search_space_efficiency_duplicate_pruned_rate_warning|g" \
  -e "s|__SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER__|$search_space_efficiency_min_capacity_multiplier|g" \
  -e "s|__WIDTH_GROUP_SCORE_STRATEGY__|$width_group_score_strategy|g" \
  -e "s|__WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET__|$width_group_score_top_k_per_bucket|g" \
  -e "s|__WIDTH_GROUP_DISCOVERY_CACHE_MODE__|$width_group_discovery_cache_mode|g" \
  -e "s|__WIDTH_GROUP_DISCOVERY_ORDER__|$width_group_discovery_order|g" \
  -e "s|__WIDTH_GROUP_DISCOVERY_CACHE_DIR__|$width_group_discovery_cache_dir|g" \
  -e "s|__WIDTH_MATERIALIZATION_POLICY__|$width_materialization_policy|g" \
  -e "s|__UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED__|$uniform_attention_width_pruning_enabled|g" \
  -e "s|__UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER__|$uniform_attention_heads_removed_per_layer|g" \
  -e "s|__LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED__|$layer_local_attention_width_pruning_enabled|g" \
  -e "s|__DEPTH_LAYER_MIN__|$depth_layer_min|g" \
  -e "s|__DEPTH_LAYER_MAX__|$depth_layer_max|g" \
  -e "s|__DEPTH_LAYER_COUNTS__|$depth_layer_counts|g" \
  -e "s|__MATERIALIZATION_POLICY__|$materialization_policy|g" \
  -e "s|__PER_TRIAL_KD_ENABLED__|$per_trial_kd_enabled|g" \
  -e "s|__PER_TRIAL_TINYBENCHMARKS_ENABLED__|$per_trial_tinybenchmarks_enabled|g" \
  -e "s|__PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE__|$per_trial_deployment_benchmark_mode|g" \
  -e "s|__PER_TRIAL_QUALITY_GATE_STAGE__|$per_trial_quality_gate_stage|g" \
  -e "s|__DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE__|$deferred_benchmark_objective_latency_source|g" \
  -e "s|__PER_TRIAL_OPTIMIZER_LATENCY_SOURCE__|$per_trial_optimizer_latency_source|g" \
  -e "s|__MATERIALIZED_PROBE_BENCHMARK_ITERATIONS__|$materialized_probe_benchmark_iterations|g" \
  -e "s|__MATERIALIZED_PROBE_BENCHMARK_WARMUP_ITERATIONS__|$materialized_probe_benchmark_warmup_iterations|g" \
  -e "s|__MATERIALIZED_PROBE_MAX_NEW_TOKENS__|$materialized_probe_max_new_tokens|g" \
  -e "s|__OBJECTIVE_PRIORITY_MODE__|$objective_priority_mode|g" \
  -e "s|__OBJECTIVE_QUALITY_TARGET_RETENTION__|$objective_quality_target_retention|g" \
  -e "s|__OBJECTIVE_QUALITY_WEIGHT__|$objective_quality_weight|g" \
  -e "s|__OBJECTIVE_LATENCY_WEIGHT__|$objective_latency_weight|g" \
  -e "s|__MAX_LOSS_REGRESSION__|$max_loss_regression|g" \
  -e "s|__HELDOUT_PROMPT_FILE__|$heldout_prompt_file|g" \
  -e "s|__PROMPT_SOURCE__|$prompt_source|g" \
  -e "s|__KD_PROMPT_FILE__|$kd_prompt_file|g" \
  -e "s|__BENCHMARK_PROMPT_FILE__|$benchmark_prompt_file|g" \
  -e "s|__TINYBENCHMARKS_SPLIT_DATASETS__|$tinybenchmarks_split_datasets|g" \
  -e "s|__TINYBENCHMARKS_SPLIT_DATASET_WEIGHTS__|$tinybenchmarks_split_dataset_weights|g" \
  -e "s|__TINYBENCHMARKS_SPLIT_RATIOS__|$tinybenchmarks_split_ratios|g" \
  -e "s|__TINYBENCHMARKS_SPLIT_SEED__|$tinybenchmarks_split_seed|g" \
  -e "s|__TINYBENCHMARKS_SPLIT_VERSION__|$tinybenchmarks_split_version|g" \
  -e "s|__TINYBENCHMARKS_SPLIT_SOURCE_FILE__|$tinybenchmarks_split_source_file|g" \
  -e "s|__KD_MODE__|$kd_mode|g" \
  -e "s|__KD_EPOCHS__|$kd_epochs|g" \
  -e "s|__KD_DEVICE_STRATEGY__|$kd_device_strategy|g" \
  -e "s|__KD_TEACHER_DEVICE__|$kd_teacher_device|g" \
  -e "s|__KD_STUDENT_DEVICE__|$kd_student_device|g" \
  -e "s|__KD_OPTIMIZER__|$kd_optimizer|g" \
  -e "s|__KD_TORCH_DTYPE__|$kd_torch_dtype|g" \
  -e "s|__KD_ALLOW_HIGH_MEMORY__|$kd_allow_high_memory|g" \
  -e "s|__KD_MLFLOW_LOG_INTERVAL__|$kd_mlflow_log_interval|g" \
  -e "s|__KD_GPU_DEVICES__|$kd_gpu_devices|g" \
  -e "s|__FINALIST_MATERIALIZATION_PARALLELISM__|$finalist_materialization_parallelism|g" \
  -e "s|__FINALIST_TOP_K__|$finalist_top_k|g" \
  -e "s|__FINALIST_SELECTION_MODE__|$finalist_selection_mode|g" \
  -e "s|__PARETO_FINALIST_TOP_K__|$pareto_finalist_top_k|g" \
  -e "s|__LATENCY_CALIBRATION_COUNT__|$latency_calibration_count|g" \
  -e "s|__LATENCY_CALIBRATION_PCT_GAP_THRESHOLD__|$latency_calibration_pct_gap_threshold|g" \
  -e "s|__LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE__|$latency_calibration_min_relative_gap_aligned_rate|g" \
  -e "s|__LATENCY_CALIBRATION_MIN_DIRECTIONAL_AGREEMENT_RATE__|$latency_calibration_min_directional_agreement_rate|g" \
  -e "s|__LATENCY_CALIBRATION_MIN_R_SQUARED__|$latency_calibration_min_r_squared|g" \
  -e "s|__ENABLE_DEPLOYMENT_CONFIRMED_FINALIST_RANKING__|$enable_deployment_confirmed_finalist_ranking|g" \
  -e "s|__ENABLE_CHECKPOINT_MATERIALIZATION__|$enable_checkpoint_materialization|g" \
  -e "s|__CHECKPOINT_INTERVAL_TRIALS__|$checkpoint_interval_trials|g" \
  -e "s|__CHECKPOINT_INTERVAL_SECONDS__|$checkpoint_interval_seconds|g" \
  -e "s|__CHECKPOINT_TOP_K__|$checkpoint_top_k|g" \
  -e "s|__CHECKPOINT_RETENTION_LIMIT__|$checkpoint_retention_limit|g" \
  -e "s|__CHECKPOINT_SELECTION_MODE__|$checkpoint_selection_mode|g" \
  -e "s|__CHECKPOINT_TINYBENCHMARKS__|$checkpoint_tinybenchmarks|g" \
  -e "s|__ALLOW_WIDTH_DENSE_FALLBACK__|$allow_width_dense_fallback|g" \
  -e "s|__DISABLE_LATENCY_CALIBRATION__|$disable_latency_calibration|g" \
  -e "s|__BENCHMARK_ITERATIONS__|$benchmark_iterations|g" \
  -e "s|__BENCHMARK_MAX_NEW_TOKENS__|$benchmark_max_new_tokens|g" \
  -e "s|__BENCHMARK_PROMPT_BATCH_SIZE__|$benchmark_prompt_batch_size|g" \
  -e "s|__QUALITY_PROXY_BATCH_SIZE__|$quality_proxy_batch_size|g" \
  -e "s|__BENCHMARK_TORCH_DTYPE__|$benchmark_torch_dtype|g" \
  -e "s|__BENCHMARK_ISOLATION_MODE__|$benchmark_isolation_mode|g" \
  -e "s|__BENCHMARK_ISOLATION_INTERVAL_TRIALS__|$benchmark_isolation_interval_trials|g" \
  -e "s|__BENCHMARK_ISOLATION_SAMPLE_RATE__|$benchmark_isolation_sample_rate|g" \
  -e "s|__SAVE_BASELINE_ARTIFACT__|$save_baseline_artifact|g" \
  -e "s|__SKIP_BASELINE_BENCHMARK__|$skip_baseline_benchmark|g" \
  -e "s|__BASELINE_REUSE_SOURCE_JOB__|$baseline_reuse_source_job|g" \
  -e "s|__BASELINE_REUSE_SOURCE_DIR__|$baseline_reuse_source_dir|g" \
  -e "s|__BASELINE_REUSE_MISMATCH_POLICY__|$baseline_reuse_mismatch_policy|g" \
  -e "s|__SEARCH_BENCHMARK_ITERATIONS__|$search_benchmark_iterations|g" \
  -e "s|__SEARCH_BENCHMARK_WARMUP_ITERATIONS__|$search_benchmark_warmup_iterations|g" \
  -e "s|__SEARCH_BENCHMARK_MAX_NEW_TOKENS__|$search_benchmark_max_new_tokens|g" \
  -e "s|__SEARCH_GPU_DEVICES__|$search_gpu_devices|g" \
  -e "s|__SEARCH_PARALLELISM__|$search_parallelism|g" \
  -e "s|__SEARCH_WORKERS_PER_GPU__|$search_workers_per_gpu|g" \
  -e "s|__BASELINE_GPU_DEVICES__|$baseline_gpu_devices|g" \
  -e "s|__BASELINE_MAX_PARALLELISM__|$baseline_max_parallelism|g" \
  -e "s|__BENCHMARK_GPU_DEVICES__|$benchmark_gpu_devices|g" \
  -e "s|__BENCHMARK_MAX_PARALLELISM__|$benchmark_max_parallelism|g" \
  -e "s|__MIN_FREE_DISK_GB__|$min_free_disk_gb|g" \
  -e "s|__RUN_UNTIL__|$run_until|g" \
  -e "s|__MIN_DURATION_SECONDS__|$min_duration_seconds|g" \
  -e "s|__MAX_DEADLINE_TRIALS__|$max_deadline_trials|g" \
  -e "s|__FAIL_HARD_ON_CANDIDATE_FAILURES__|$fail_hard_on_candidate_failures|g" \
  -e "s|__ADAPTIVE_REJECT_LEARNING_ENABLED__|$adaptive_reject_learning_enabled|g" \
  -e "s|__ADAPTIVE_REJECT_PRUNING_ENABLED__|$adaptive_reject_pruning_enabled|g" \
  -e "s|__ADAPTIVE_REJECT_MIN_SAMPLES__|$adaptive_reject_min_samples|g" \
  -e "s|__ADAPTIVE_REJECT_CONFIDENCE_THRESHOLD__|$adaptive_reject_confidence_threshold|g" \
  -e "s|__ADAPTIVE_REJECT_MAX_BIAS_MULTIPLIER__|$adaptive_reject_max_bias_multiplier|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHTS_ENABLED__|$adaptive_search_weights_enabled|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHT_MIN_SAMPLES__|$adaptive_search_weight_min_samples|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHT_REWARD_WEIGHT__|$adaptive_search_weight_reward_weight|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHT_REJECT_WEIGHT__|$adaptive_search_weight_reject_weight|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHT_EXPLORATION_WEIGHT__|$adaptive_search_weight_exploration_weight|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHT_COVERAGE_WEIGHT__|$adaptive_search_weight_coverage_weight|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHT_MIN_WEIGHT__|$adaptive_search_weight_min_weight|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHT_MAX_WEIGHT__|$adaptive_search_weight_max_weight|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNING_ENABLED__|$adaptive_search_weight_hard_pruning_enabled|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_MIN_SAMPLES__|$adaptive_search_weight_hard_prune_min_samples|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_REJECT_RATE__|$adaptive_search_weight_hard_prune_reject_rate|g" \
  -e "s|__ADAPTIVE_SEARCH_WEIGHT_DIMENSIONS__|$adaptive_search_weight_dimensions|g" \
  -e "s|__MIN_CUDA_COMPUTE_CAPABILITY__|$min_cuda_compute_capability|g" \
  -e "s|__GPU_COUNT__|$gpu_count|g" \
  -e "s|__CPU_REQUEST__|$cpu_request|g" \
  -e "s|__CPU_LIMIT__|$cpu_limit|g" \
  -e "s|__MEMORY_REQUEST__|$memory_request|g" \
  -e "s|__MEMORY_LIMIT__|$memory_limit|g" \
  -e "s|__HOST_OUTPUT_ROOT__|$host_output_root|g" \
  "$manifest" > "$rendered"

echo "Launching k3s Qwen multi-objective Job $namespace/$job_name"
kubectl delete job -n "$namespace" "$job_name" --ignore-not-found --wait=true
kubectl apply --dry-run=server -f "$rendered" >/dev/null
kubectl apply -f "$rendered"

if ! kubectl wait -n "$namespace" --for=condition=complete "job/$job_name" --timeout="$timeout"; then
  echo "Job did not complete successfully; describing pod state and recent logs." >&2
  kubectl describe -n "$namespace" "job/$job_name" >&2 || true
  kubectl get pods -n "$namespace" -l job-name="$job_name" -o wide >&2 || true
  kubectl logs -n "$namespace" "job/$job_name" --all-containers --tail=-1 >&2 || true
  exit 1
fi

kubectl logs -n "$namespace" "job/$job_name" --all-containers --tail=-1
if [[ "$lifecycle_validate" == "1" ]]; then
  "$lifecycle_validation_script"
fi
echo "Completed k3s Qwen multi-objective Job $namespace/$job_name"
