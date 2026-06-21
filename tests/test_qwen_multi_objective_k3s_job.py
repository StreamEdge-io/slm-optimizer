import os
import subprocess
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
JOB_TEMPLATE = REPO_ROOT / "infra/k3s/orchestrator/qwen-multi-objective-job.yaml"
LAUNCH_SCRIPT = REPO_ROOT / "scripts/k3s/run-qwen-multi-objective-job-toaster.sh"
LIFECYCLE_VALIDATION_SCRIPT = REPO_ROOT / "scripts/k3s/validate-qwen-multi-objective-soak-lifecycle-toaster.sh"


class QwenMultiObjectiveK3sJobTests(unittest.TestCase):
    def test_job_template_runs_optimizer_as_gpu_pod(self):
        manifest = JOB_TEMPLATE.read_text(encoding="utf-8")

        self.assertIn("kind: Job", manifest)
        self.assertIn("runtimeClassName: nvidia", manifest)
        self.assertIn('nvidia.com/gpu.present: "true"', manifest)
        self.assertIn('nvidia.com/gpu: "__GPU_COUNT__"', manifest)
        self.assertIn("python3 - <<'PY'", manifest)
        self.assertIn("python3 -m slm_optimizer.optimization.qwen_multi_objective", manifest)
        self.assertNotIn(" python -m slm_optimizer.optimization.qwen_multi_objective", manifest)
        self.assertIn("--job-name", manifest)
        self.assertIn("--width-keep-ratios", manifest)
        self.assertIn("--width-keep-ratios-by-target", manifest)
        self.assertIn("--width-targets", manifest)
        self.assertIn("--width-group-max-groups-per-trial", manifest)
        self.assertIn("--width-group-layer-min", manifest)
        self.assertIn("--width-group-layer-max", manifest)
        self.assertIn("--width-group-targets", manifest)
        self.assertIn("--enable-width-group-slots", manifest)
        self.assertIn("--width-group-search-mode", manifest)
        self.assertIn("--width-recipe-bundle-catalog-seed", manifest)
        self.assertIn("--width-recipe-bundle-catalog-target", manifest)
        self.assertIn("--width-recipe-bundle-catalog-hard-cap", manifest)
        self.assertIn("--width-recipe-bundle-per-stratum-limit", manifest)
        self.assertIn("--disable-width-recipe-bundle-ranked-selection", manifest)
        self.assertIn("--width-group-score-strategy", manifest)
        self.assertIn("--width-group-score-top-k-per-bucket", manifest)
        self.assertIn("--width-group-discovery-cache-mode", manifest)
        self.assertIn("--width-group-discovery-order", manifest)
        self.assertIn("--width-group-discovery-cache-dir", manifest)
        self.assertIn("--allow-width-dense-fallback", manifest)
        self.assertIn("--enable-layer-local-attention-width-pruning", manifest)
        self.assertIn("--search-gpu-devices", manifest)
        self.assertIn("--search-parallelism", manifest)
        self.assertIn("--search-workers-per-gpu", manifest)
        self.assertIn("--baseline-gpu-devices", manifest)
        self.assertIn("--baseline-max-parallelism", manifest)
        self.assertIn("--benchmark-gpu-devices", manifest)
        self.assertIn("--benchmark-max-parallelism", manifest)
        self.assertIn("--max-loss-regression", manifest)
        self.assertIn("--finalist-selection-mode", manifest)
        self.assertIn("--kd-mode", manifest)
        self.assertIn("--kd-epochs", manifest)
        self.assertIn("--kd-device-strategy", manifest)
        self.assertIn("--kd-teacher-device", manifest)
        self.assertIn("--kd-student-device", manifest)
        self.assertIn("--kd-optimizer", manifest)
        self.assertIn("--kd-torch-dtype", manifest)
        self.assertIn("--kd-allow-high-memory", manifest)
        self.assertIn("--kd-mlflow-log-interval", manifest)
        self.assertIn("--per-trial-kd-enabled", manifest)
        self.assertIn("--per-trial-tinybenchmarks-enabled", manifest)
        self.assertIn("--per-trial-deployment-benchmark-mode", manifest)
        self.assertIn("--per-trial-quality-gate-stage", manifest)
        self.assertIn("--deferred-benchmark-objective-latency-source", manifest)
        self.assertIn("--kd-gpu-devices", manifest)
        self.assertIn("--finalist-materialization-parallelism", manifest)
        self.assertIn("SLM_QWEN_KD_MODE", manifest)
        self.assertIn("SLM_QWEN_KD_EPOCHS", manifest)
        self.assertIn("SLM_QWEN_KD_DEVICE_STRATEGY", manifest)
        self.assertIn("SLM_QWEN_KD_TEACHER_DEVICE", manifest)
        self.assertIn("SLM_QWEN_KD_STUDENT_DEVICE", manifest)
        self.assertIn("SLM_QWEN_KD_OPTIMIZER", manifest)
        self.assertIn("SLM_QWEN_KD_TORCH_DTYPE", manifest)
        self.assertIn("SLM_QWEN_KD_ALLOW_HIGH_MEMORY", manifest)
        self.assertIn("SLM_QWEN_KD_MLFLOW_LOG_INTERVAL", manifest)
        self.assertIn("SLM_QWEN_PER_TRIAL_KD_ENABLED", manifest)
        self.assertIn("SLM_QWEN_PER_TRIAL_TINYBENCHMARKS_ENABLED", manifest)
        self.assertIn("SLM_QWEN_PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE", manifest)
        self.assertIn("SLM_QWEN_PER_TRIAL_QUALITY_GATE_STAGE", manifest)
        self.assertIn("SLM_QWEN_DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE", manifest)
        self.assertIn("SLM_QWEN_KD_GPU_DEVICES", manifest)
        self.assertIn("SLM_QWEN_FINALIST_MATERIALIZATION_PARALLELISM", manifest)
        self.assertIn("SLM_QWEN_JOB_NAME", manifest)
        self.assertIn("SLM_QWEN_SEARCH_GPU_DEVICES", manifest)
        self.assertIn("SLM_QWEN_SEARCH_PARALLELISM", manifest)
        self.assertIn("SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS", manifest)
        self.assertIn("SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS", manifest)
        self.assertIn("SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS", manifest)
        self.assertIn("--search-benchmark-iterations", manifest)
        self.assertIn("--search-benchmark-warmup-iterations", manifest)
        self.assertIn("--search-benchmark-max-new-tokens", manifest)
        self.assertIn("SLM_QWEN_SEARCH_WORKERS_PER_GPU", manifest)
        self.assertIn("SLM_QWEN_MAX_LOSS_REGRESSION", manifest)
        self.assertIn("SLM_QWEN_OBJECTIVE_PRIORITY_MODE", manifest)
        self.assertIn("SLM_QWEN_OBJECTIVE_QUALITY_TARGET_RETENTION", manifest)
        self.assertIn("SLM_QWEN_OBJECTIVE_QUALITY_WEIGHT", manifest)
        self.assertIn("SLM_QWEN_OBJECTIVE_LATENCY_WEIGHT", manifest)
        self.assertIn("SLM_QWEN_REPLAY_ENABLED", manifest)
        self.assertIn("SLM_QWEN_REPLAY_SOURCE_PRIORITY", manifest)
        self.assertIn("SLM_QWEN_REPLAY_SOURCE_JOB_DIR", manifest)
        self.assertIn("SLM_QWEN_REPLAY_SOURCE_MLFLOW_RUN_ID", manifest)
        self.assertIn("SLM_QWEN_REPLAY_SELECTION_MODE", manifest)
        self.assertIn("SLM_QWEN_REPLAY_TRIAL_NUMBERS", manifest)
        self.assertIn("SLM_QWEN_REPLAY_STRICT_SOURCE_CONFIG", manifest)
        self.assertIn("--enable-replay-materialization", manifest)
        self.assertIn("--replay-source-priority", manifest)
        self.assertIn("--replay-source-job-dir", manifest)
        self.assertIn("--replay-source-mlflow-run-id", manifest)
        self.assertIn("--replay-selection-mode", manifest)
        self.assertIn("--replay-trial-numbers", manifest)
        self.assertIn("--replay-strict-source-config", manifest)
        self.assertIn("SLM_QWEN_FINALIST_SELECTION_MODE", manifest)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_SEARCH_MODE", manifest)
        self.assertIn("SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_SEED", manifest)
        self.assertIn("SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_TARGET", manifest)
        self.assertIn("SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP", manifest)
        self.assertIn("SLM_QWEN_WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT", manifest)
        self.assertIn("SLM_QWEN_WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED", manifest)
        self.assertIn("SLM_QWEN_STRICT_SEARCH_SPACE_EFFICIENCY", manifest)
        self.assertIn("SLM_QWEN_SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING", manifest)
        self.assertIn("SLM_QWEN_SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER", manifest)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_MODE", manifest)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_DISCOVERY_ORDER", manifest)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_DIR", manifest)
        self.assertIn("SLM_QWEN_BASELINE_GPU_DEVICES", manifest)
        self.assertIn("SLM_QWEN_BASELINE_MAX_PARALLELISM", manifest)
        self.assertIn("SLM_QWEN_BENCHMARK_GPU_DEVICES", manifest)
        self.assertIn("SLM_QWEN_BENCHMARK_TORCH_DTYPE", manifest)
        self.assertIn("SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE", manifest)
        self.assertIn("SLM_QWEN_QUALITY_PROXY_BATCH_SIZE", manifest)
        self.assertIn("--benchmark-torch-dtype", manifest)
        self.assertIn("--benchmark-prompt-batch-size", manifest)
        self.assertIn("--quality-proxy-batch-size", manifest)
        self.assertIn("SLM_QWEN_SAVE_BASELINE_ARTIFACT", manifest)
        self.assertIn("--save-baseline-artifact", manifest)
        self.assertIn("--max-deadline-trials", manifest)
        self.assertIn("--fail-hard-on-candidate-failures", manifest)
        self.assertIn("--latency-calibration-pct-gap-threshold", manifest)
        self.assertIn("SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD", manifest)
        self.assertIn("--latency-calibration-min-relative-gap-aligned-rate", manifest)
        self.assertIn("--latency-calibration-min-directional-agreement-rate", manifest)
        self.assertIn("--latency-calibration-min-r-squared", manifest)
        self.assertIn("SLM_QWEN_ENABLE_DEPLOYMENT_CONFIRMED_FINALIST_RANKING", manifest)
        self.assertIn("--adaptive-reject-min-samples", manifest)
        self.assertIn("--adaptive-reject-confidence-threshold", manifest)
        self.assertIn("--adaptive-reject-max-bias-multiplier", manifest)
        self.assertIn("--disable-adaptive-reject-learning", manifest)
        self.assertIn("--enable-adaptive-reject-pruning", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_REJECT_LEARNING_ENABLED", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_REJECT_PRUNING_ENABLED", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_REJECT_MIN_SAMPLES", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_REJECT_CONFIDENCE_THRESHOLD", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_REJECT_MAX_BIAS_MULTIPLIER", manifest)
        self.assertIn("--adaptive-search-weight-min-samples", manifest)
        self.assertIn("--adaptive-search-weight-reward-weight", manifest)
        self.assertIn("--adaptive-search-weight-reject-weight", manifest)
        self.assertIn("--adaptive-search-weight-exploration-weight", manifest)
        self.assertIn("--adaptive-search-weight-coverage-weight", manifest)
        self.assertIn("--adaptive-search-weight-min-weight", manifest)
        self.assertIn("--adaptive-search-weight-max-weight", manifest)
        self.assertIn("--adaptive-search-weight-hard-prune-min-samples", manifest)
        self.assertIn("--adaptive-search-weight-hard-prune-reject-rate", manifest)
        self.assertIn("--adaptive-search-weight-dimensions", manifest)
        self.assertIn("--disable-adaptive-search-weights", manifest)
        self.assertIn("--enable-adaptive-search-weight-hard-pruning", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHTS_ENABLED", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_SAMPLES", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REWARD_WEIGHT", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REJECT_WEIGHT", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_EXPLORATION_WEIGHT", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_COVERAGE_WEIGHT", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_WEIGHT", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MAX_WEIGHT", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNING_ENABLED", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_MIN_SAMPLES", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_REJECT_RATE", manifest)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_DIMENSIONS", manifest)
        self.assertIn("--run-until", manifest)
        self.assertIn("--min-duration-seconds", manifest)
        self.assertIn("--pareto-finalist-top-k", manifest)
        self.assertIn("SLM_QWEN_PARETO_FINALIST_TOP_K", manifest)
        self.assertIn("--disable-checkpoint-tinybenchmarks", manifest)
        self.assertIn("SLM_QWEN_CHECKPOINT_TINYBENCHMARKS", manifest)
        self.assertIn("SLM_QWEN_FAIL_HARD_ON_CANDIDATE_FAILURES", manifest)

    def test_job_template_uses_in_cluster_tracking_and_secrets(self):
        manifest = JOB_TEMPLATE.read_text(encoding="utf-8")

        self.assertIn("MLFLOW_TRACKING_URI", manifest)
        self.assertIn("__MLFLOW_TRACKING_URI__", manifest)
        self.assertIn("MLFLOW_S3_ENDPOINT_URL", manifest)
        self.assertIn("__MLFLOW_S3_ENDPOINT_URL__", manifest)
        self.assertIn("secretKeyRef:", manifest)
        self.assertIn("name: __MLFLOW_SECRET_NAME__", manifest)
        self.assertIn("key: minio-access-key-id", manifest)
        self.assertIn("key: minio-secret-access-key", manifest)
        self.assertNotIn("port-forward", manifest)

    def test_job_template_declares_safety_resources_deadline_and_output_volume(self):
        manifest = JOB_TEMPLATE.read_text(encoding="utf-8")

        self.assertIn("__ACTIVE_DEADLINE_SECONDS_BLOCK__", manifest)
        self.assertIn('cpu: "__CPU_REQUEST__"', manifest)
        self.assertIn('cpu: "__CPU_LIMIT__"', manifest)
        self.assertIn('memory: "__MEMORY_REQUEST__"', manifest)
        self.assertIn('memory: "__MEMORY_LIMIT__"', manifest)
        self.assertIn('nvidia.com/gpu: "__GPU_COUNT__"', manifest)
        self.assertIn("hostPath:", manifest)
        self.assertIn('path: "__HOST_OUTPUT_ROOT__"', manifest)
        self.assertIn('mountPath: "__HOST_OUTPUT_ROOT__"', manifest)

    def test_launch_script_renders_and_waits_for_k3s_job(self):
        script = LAUNCH_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("qwen-multi-objective-job.yaml", script)
        self.assertIn("kubectl create namespace", script)
        self.assertIn('kubectl get secret -n "$namespace" "$mlflow_secret_name"', script)
        self.assertIn("missing same-namespace MLflow client Secret", script)
        self.assertIn("minio-access-key-id minio-secret-access-key", script)
        self.assertIn("deploy-mlflow-stack-toaster.sh from 12.11", script)
        self.assertIn("kubectl apply -f \"$rendered\"", script)
        self.assertIn("kubectl wait -n \"$namespace\" --for=condition=complete", script)
        self.assertIn("kubectl logs -n \"$namespace\" \"job/$job_name\"", script)
        self.assertIn("K3S_MLFLOW_TRACKING_URI", script)
        self.assertIn("K3S_MLFLOW_S3_ENDPOINT_URL", script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_LAYER_MIN", script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_LAYER_MAX", script)
        self.assertIn("SLM_QWEN_WIDTH_KEEP_RATIOS_BY_TARGET", script)
        self.assertIn("__WIDTH_KEEP_RATIOS_BY_TARGET__", script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_TARGETS", script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL", script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET", script)
        self.assertIn("SLM_QWEN_WIDTH_MATERIALIZATION_POLICY", script)
        self.assertIn("SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED", script)
        self.assertIn("SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER", script)
        self.assertIn("SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED", script)
        self.assertIn("__WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET__", script)
        self.assertIn("__WIDTH_MATERIALIZATION_POLICY__", script)
        self.assertIn("__UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED__", script)
        self.assertIn("__UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER__", script)
        self.assertIn("__LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED__", script)
        self.assertIn('allow_width_dense_fallback="${SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK:-0}"', script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_SLOTS_ENABLED", script)
        self.assertIn("__WIDTH_GROUP_SLOTS_ENABLED__", script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_SEARCH_MODE", script)
        self.assertIn("__WIDTH_GROUP_SEARCH_MODE__", script)
        self.assertIn("SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_SEED", script)
        self.assertIn("__WIDTH_RECIPE_BUNDLE_CATALOG_SEED__", script)
        self.assertIn("SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_TARGET", script)
        self.assertIn("__WIDTH_RECIPE_BUNDLE_CATALOG_TARGET__", script)
        self.assertIn("SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP", script)
        self.assertIn("__WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP__", script)
        self.assertIn("SLM_QWEN_WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT", script)
        self.assertIn("__WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT__", script)
        self.assertIn("SLM_QWEN_WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED", script)
        self.assertIn("__WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED__", script)
        self.assertIn("SLM_QWEN_STRICT_SEARCH_SPACE_EFFICIENCY", script)
        self.assertIn("__STRICT_SEARCH_SPACE_EFFICIENCY__", script)
        self.assertIn("SLM_QWEN_SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING", script)
        self.assertIn("__SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING__", script)
        self.assertIn("SLM_QWEN_SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER", script)
        self.assertIn("__SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER__", script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY", script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET", script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_MODE", script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_DISCOVERY_ORDER", script)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_DIR", script)
        self.assertIn("__WIDTH_GROUP_SCORE_STRATEGY__", script)
        self.assertIn("__WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET__", script)
        self.assertIn("__WIDTH_GROUP_DISCOVERY_CACHE_MODE__", script)
        self.assertIn("__WIDTH_GROUP_DISCOVERY_ORDER__", script)
        self.assertIn("__WIDTH_GROUP_DISCOVERY_CACHE_DIR__", script)
        self.assertIn("SLM_QWEN_SEARCH_GPU_DEVICES", script)
        self.assertIn("SLM_QWEN_SEARCH_PARALLELISM", script)
        self.assertIn("SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS", script)
        self.assertIn("SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS", script)
        self.assertIn("SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS", script)
        self.assertIn("__SEARCH_BENCHMARK_ITERATIONS__", script)
        self.assertIn("__SEARCH_BENCHMARK_WARMUP_ITERATIONS__", script)
        self.assertIn("__SEARCH_BENCHMARK_MAX_NEW_TOKENS__", script)
        self.assertIn("SLM_QWEN_SEARCH_WORKERS_PER_GPU", script)
        self.assertIn('search_workers_per_gpu="${SLM_QWEN_SEARCH_WORKERS_PER_GPU:-1}"', script)
        self.assertIn("__SEARCH_WORKERS_PER_GPU__", script)
        self.assertIn("SLM_QWEN_MAX_LOSS_REGRESSION", script)
        self.assertIn('max_loss_regression="${SLM_QWEN_MAX_LOSS_REGRESSION:-0.05}"', script)
        self.assertIn("__MAX_LOSS_REGRESSION__", script)
        self.assertIn("SLM_QWEN_REPLAY_ENABLED", script)
        self.assertIn("__REPLAY_ENABLED__", script)
        self.assertIn("SLM_QWEN_REPLAY_SOURCE_PRIORITY", script)
        self.assertIn("__REPLAY_SOURCE_PRIORITY__", script)
        self.assertIn("SLM_QWEN_OBJECTIVE_PRIORITY_MODE", script)
        self.assertIn("__OBJECTIVE_PRIORITY_MODE__", script)
        self.assertIn("SLM_QWEN_OBJECTIVE_QUALITY_TARGET_RETENTION", script)
        self.assertIn("__OBJECTIVE_QUALITY_TARGET_RETENTION__", script)
        self.assertIn("SLM_QWEN_OBJECTIVE_QUALITY_WEIGHT", script)
        self.assertIn("__OBJECTIVE_QUALITY_WEIGHT__", script)
        self.assertIn("SLM_QWEN_OBJECTIVE_LATENCY_WEIGHT", script)
        self.assertIn("__OBJECTIVE_LATENCY_WEIGHT__", script)
        self.assertIn("SLM_QWEN_REPLAY_SOURCE_JOB_DIR", script)
        self.assertIn("__REPLAY_SOURCE_JOB_DIR__", script)
        self.assertIn("SLM_QWEN_REPLAY_TRIAL_NUMBERS", script)
        self.assertIn("__REPLAY_TRIAL_NUMBERS__", script)
        self.assertIn("SLM_QWEN_FINALIST_SELECTION_MODE", script)
        self.assertIn('finalist_selection_mode="${SLM_QWEN_FINALIST_SELECTION_MODE:-quality_first}"', script)
        self.assertIn("__FINALIST_SELECTION_MODE__", script)
        self.assertIn('search_gpu_devices="$(container_gpu_ordinals "$gpu_count")"', script)
        self.assertIn('search_parallelism="$gpu_count"', script)
        self.assertIn('baseline_max_parallelism="$gpu_count"', script)
        self.assertIn('benchmark_max_parallelism="$gpu_count"', script)
        self.assertIn("SLM_QWEN_BASELINE_GPU_DEVICES", script)
        self.assertIn("SLM_QWEN_BASELINE_MAX_PARALLELISM", script)
        self.assertIn("SLM_QWEN_BENCHMARK_GPU_DEVICES", script)
        self.assertIn("SLM_QWEN_BENCHMARK_MAX_PARALLELISM", script)
        self.assertIn("SLM_QWEN_BENCHMARK_TORCH_DTYPE", script)
        self.assertIn("__BENCHMARK_TORCH_DTYPE__", script)
        self.assertIn("SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE", script)
        self.assertIn("__BENCHMARK_PROMPT_BATCH_SIZE__", script)
        self.assertIn("SLM_QWEN_QUALITY_PROXY_BATCH_SIZE", script)
        self.assertIn("__QUALITY_PROXY_BATCH_SIZE__", script)
        self.assertIn("SLM_QWEN_SAVE_BASELINE_ARTIFACT", script)
        self.assertIn("__SAVE_BASELINE_ARTIFACT__", script)
        self.assertIn("container_gpu_ordinals", script)
        self.assertIn("validate_k3s_benchmark_gpu_devices", script)
        self.assertIn("validate_k3s_search_gpu_devices", script)
        self.assertIn("validate_k3s_baseline_gpu_devices", script)
        self.assertIn("validate_k3s_kd_gpu_devices", script)
        self.assertIn("use container-visible CUDA ordinals", script)
        self.assertIn("toaster host physical GPUs 1,2 are remapped inside the pod", script)
        self.assertIn("SLM_QWEN_PARETO_FINALIST_TOP_K", script)
        self.assertIn("SLM_QWEN_CHECKPOINT_TINYBENCHMARKS", script)
        self.assertIn("__CHECKPOINT_TINYBENCHMARKS__", script)
        self.assertIn("SLM_QWEN_KD_MODE", script)
        self.assertIn("SLM_QWEN_KD_EPOCHS", script)
        self.assertIn("SLM_QWEN_KD_DEVICE_STRATEGY", script)
        self.assertIn("SLM_QWEN_KD_TEACHER_DEVICE", script)
        self.assertIn("SLM_QWEN_KD_STUDENT_DEVICE", script)
        self.assertIn("SLM_QWEN_KD_OPTIMIZER", script)
        self.assertIn("SLM_QWEN_KD_TORCH_DTYPE", script)
        self.assertIn("SLM_QWEN_KD_ALLOW_HIGH_MEMORY", script)
        self.assertIn("SLM_QWEN_KD_MLFLOW_LOG_INTERVAL", script)
        self.assertIn("SLM_QWEN_PER_TRIAL_KD_ENABLED", script)
        self.assertIn("__PER_TRIAL_KD_ENABLED__", script)
        self.assertIn("SLM_QWEN_PER_TRIAL_TINYBENCHMARKS_ENABLED", script)
        self.assertIn("__PER_TRIAL_TINYBENCHMARKS_ENABLED__", script)
        self.assertIn("SLM_QWEN_PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE", script)
        self.assertIn("__PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE__", script)
        self.assertIn("SLM_QWEN_PER_TRIAL_QUALITY_GATE_STAGE", script)
        self.assertIn("__PER_TRIAL_QUALITY_GATE_STAGE__", script)
        self.assertIn("SLM_QWEN_DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE", script)
        self.assertIn("__DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE__", script)
        self.assertIn("__KD_MLFLOW_LOG_INTERVAL__", script)
        self.assertIn("SLM_QWEN_KD_GPU_DEVICES", script)
        self.assertIn("__KD_GPU_DEVICES__", script)
        self.assertIn("SLM_QWEN_FINALIST_MATERIALIZATION_PARALLELISM", script)
        self.assertIn("__FINALIST_MATERIALIZATION_PARALLELISM__", script)
        self.assertIn("kubectl apply --dry-run=server -f \"$rendered\"", script)
        self.assertIn("K3S_QWEN_MULTI_OBJECTIVE_CPU_REQUEST:-4", script)
        self.assertIn("K3S_QWEN_MULTI_OBJECTIVE_CPU_LIMIT:-16", script)
        self.assertIn("K3S_QWEN_MULTI_OBJECTIVE_MEMORY_REQUEST:-32Gi", script)
        self.assertIn("K3S_QWEN_MULTI_OBJECTIVE_MEMORY_LIMIT:-96Gi", script)
        self.assertIn(
            "K3S_QWEN_MULTI_OBJECTIVE_HOST_OUTPUT_ROOT:-/home/streamedge/projects/slm-platform/job-results",
            script,
        )
        self.assertIn("output_timestamp=\"$(date -u +%Y%m%d%H%M%S)\"", script)
        self.assertIn('output_root="$host_output_root/$experiment.$output_timestamp"', script)
        self.assertIn('experiment="${SLM_QWEN_MULTI_EXPERIMENT:-$job_name}"', script)
        self.assertIn('study="${SLM_QWEN_MULTI_STUDY:-$run_id}"', script)
        self.assertIn("SLM_QWEN_RUN_UNTIL", script)
        self.assertIn("SLM_QWEN_MIN_DURATION_SECONDS", script)
        self.assertIn("SLM_QWEN_FAIL_HARD_ON_CANDIDATE_FAILURES", script)
        self.assertIn("SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD", script)
        self.assertIn("__LATENCY_CALIBRATION_PCT_GAP_THRESHOLD__", script)
        self.assertIn("SLM_QWEN_LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE", script)
        self.assertIn("__LATENCY_CALIBRATION_MIN_RELATIVE_GAP_ALIGNED_RATE__", script)
        self.assertIn("SLM_QWEN_ENABLE_DEPLOYMENT_CONFIRMED_FINALIST_RANKING", script)
        self.assertIn("__ENABLE_DEPLOYMENT_CONFIRMED_FINALIST_RANKING__", script)
        self.assertIn("__FAIL_HARD_ON_CANDIDATE_FAILURES__", script)
        self.assertIn("K3S_QWEN_MULTI_OBJECTIVE_ACTIVE_DEADLINE_SECONDS", script)
        self.assertIn("K3S_QWEN_LIFECYCLE_VALIDATE", script)
        self.assertIn("validate-qwen-multi-objective-soak-lifecycle-toaster.sh", script)
        self.assertNotIn("kubectl port-forward", script)
        self.assertLess(
            script.index('kubectl delete job -n "$namespace" "$job_name" --ignore-not-found --wait=true'),
            script.index('kubectl apply --dry-run=server -f "$rendered"'),
        )

    def test_job_template_passes_width_materialization_policy_and_target_caps(self):
        manifest = JOB_TEMPLATE.read_text(encoding="utf-8")

        self.assertIn("--width-materialization-policy", manifest)
        self.assertIn("SLM_QWEN_WIDTH_MATERIALIZATION_POLICY", manifest)
        self.assertIn("__WIDTH_MATERIALIZATION_POLICY__", manifest)
        self.assertIn("--width-group-max-groups-per-trial-by-target", manifest)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET", manifest)
        self.assertIn("__WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET__", manifest)
        self.assertIn("--enable-uniform-attention-width-pruning", manifest)
        self.assertIn("--uniform-attention-heads-removed-per-layer", manifest)
        self.assertIn("--enable-layer-local-attention-width-pruning", manifest)
        self.assertIn("SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED", manifest)
        self.assertIn("SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER", manifest)
        self.assertIn("SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED", manifest)
        self.assertIn("__UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED__", manifest)
        self.assertIn("__UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER__", manifest)
        self.assertIn("__LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED__", manifest)

    def test_lifecycle_validation_script_collects_short_soak_evidence(self):
        script = LIFECYCLE_VALIDATION_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("K3S_QWEN_EXPECTED_MODEL_LOAD_COUNT_MAX", script)
        self.assertIn("K3S_QWEN_MODEL_LOAD_REGEX", script)
        self.assertIn("qwen-model-load-evidence.json", script)
        self.assertIn("container_memory_rss", script)
        self.assertIn("qwen-pod-rss-trend.json", script)
        self.assertIn("prometheus-active-targets.json", script)
        self.assertIn("qwen-prometheus-scrape-health.json", script)
        self.assertIn("apiserver|kubelet|node-exporter|dcgm|kube-state-metrics", script)
        self.assertIn("qwen-multi-objective-job.log", script)
        self.assertIn('"phase") == "Succeeded"', script)
        self.assertNotIn(".items[0].metadata.name", script)
        self.assertIn("post_warmup = values[warmup_samples:]", script)
        self.assertNotIn("if len(values) > warmup_samples else values", script)

    def test_runbook_documents_k3s_container_gpu_ordinals(self):
        runbook = (REPO_ROOT / "docs/runbooks/qwen-multi-objective-tinybenchmarks.md").read_text(
            encoding="utf-8"
        )

        self.assertIn("in-container CUDA ordinals", runbook)
        self.assertIn("host physical GPU IDs", runbook)
        self.assertIn("K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT=2", runbook)
        self.assertIn("SLM_QWEN_SEARCH_GPU_DEVICES=0,1", runbook)
        self.assertIn("SLM_QWEN_SEARCH_PARALLELISM=2", runbook)
        self.assertIn("SLM_QWEN_SEARCH_WORKERS_PER_GPU", runbook)
        self.assertIn("0,1,0,1", runbook)
        self.assertIn("SLM_QWEN_WIDTH_KEEP_RATIOS_BY_TARGET", runbook)
        self.assertIn("SLM_QWEN_BASELINE_GPU_DEVICES=0,1", runbook)
        self.assertIn("SLM_QWEN_BASELINE_MAX_PARALLELISM=2", runbook)
        self.assertIn("SLM_QWEN_BENCHMARK_GPU_DEVICES=0,1", runbook)
        self.assertIn("SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD", runbook)
        self.assertIn("SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED", runbook)
        self.assertIn("Attention Width Mode Outcomes", runbook)
        self.assertIn("relative pair gaps", runbook)
        self.assertIn("SLM_QWEN_ADAPTIVE_REJECT_LEARNING_ENABLED", runbook)
        self.assertIn("qwen-adaptive-reject-learning-summary.json", runbook)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHTS_ENABLED", runbook)
        self.assertIn("SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_DIMENSIONS", runbook)
        self.assertIn("qwen-adaptive-search-weights-summary.json", runbook)
        self.assertIn("CUDA_VISIBLE_DEVICES=1,2", runbook)
        self.assertIn("throughput-biased quality materialization", runbook)
        self.assertIn("SLM_QWEN_MULTI_TRIALS=10000", runbook)
        self.assertIn("SLM_QWEN_SEARCH_PARALLELISM=8", runbook)
        self.assertIn("SLM_QWEN_SEARCH_WORKERS_PER_GPU=4", runbook)
        self.assertIn("SLM_QWEN_DEPTH_LAYER_MIN=16", runbook)
        self.assertIn("SLM_QWEN_DEPTH_LAYER_MAX=27", runbook)
        self.assertIn("SLM_QWEN_DEPTH_LAYER_COUNTS=1,2,3,4", runbook)
        self.assertIn("SLM_QWEN_MAX_LOSS_REGRESSION=0.10", runbook)
        self.assertIn("SLM_QWEN_FINALIST_SELECTION_MODE=throughput_first", runbook)
        self.assertIn("SLM_QWEN_FINALIST_TOP_K=6", runbook)
        self.assertIn("SLM_QWEN_PARETO_FINALIST_TOP_K=6", runbook)
        self.assertIn("SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS=64", runbook)
        self.assertIn("SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS=64", runbook)
        self.assertIn("SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS=64", runbook)
        self.assertIn("SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED=1", runbook)
        self.assertIn("SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED=0", runbook)
        self.assertIn("SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER=6", runbook)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY=weight_magnitude", runbook)
        self.assertIn("Pareto computation remains the same", runbook)
        self.assertIn("Lower KD recovery is acceptable", runbook)

    def test_runbook_documents_width_group_importance_scoring(self):
        runbook = (REPO_ROOT / "docs/runbooks/qwen-multi-objective-tinybenchmarks.md").read_text(
            encoding="utf-8"
        )

        self.assertIn("Width-group importance scoring", runbook)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY=weight_magnitude", runbook)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET", runbook)
        self.assertIn("SLM_QWEN_WIDTH_GROUP_SLOTS_ENABLED=1", runbook)
        self.assertIn("width_group_scores", runbook)
        self.assertIn("width_group_score_ranks", runbook)

    def test_launch_script_rejects_host_physical_gpu_ids_for_two_gpu_pod(self):
        env = os.environ.copy()
        env.update(
            {
                "K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT": "2",
                "SLM_QWEN_BENCHMARK_GPU_DEVICES": "1,2",
                "SLM_QWEN_BENCHMARK_MAX_PARALLELISM": "2",
            }
        )

        result = subprocess.run(
            ["bash", str(LAUNCH_SCRIPT)],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid SLM_QWEN_BENCHMARK_GPU_DEVICES=1,2", result.stderr)
        self.assertIn("use container-visible CUDA ordinals, for example: 0,1", result.stderr)

    def test_launch_script_rejects_host_physical_gpu_ids_for_search_devices(self):
        env = os.environ.copy()
        env.update(
            {
                "K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT": "2",
                "SLM_QWEN_SEARCH_GPU_DEVICES": "1,2",
            }
        )

        result = subprocess.run(
            ["bash", str(LAUNCH_SCRIPT)],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid SLM_QWEN_SEARCH_GPU_DEVICES=1,2", result.stderr)
        self.assertIn("use container-visible CUDA ordinals, for example: 0,1", result.stderr)

    def test_launch_script_rejects_host_physical_gpu_ids_for_baseline_devices(self):
        env = os.environ.copy()
        env.update(
            {
                "K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT": "2",
                "SLM_QWEN_BASELINE_GPU_DEVICES": "1,2",
                "SLM_QWEN_BASELINE_MAX_PARALLELISM": "2",
            }
        )

        result = subprocess.run(
            ["bash", str(LAUNCH_SCRIPT)],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid SLM_QWEN_BASELINE_GPU_DEVICES=1,2", result.stderr)
        self.assertIn("use container-visible CUDA ordinals, for example: 0,1", result.stderr)

    def test_launch_script_derives_search_defaults_from_one_gpu_pod(self):
        env = os.environ.copy()
        env.update(
            {
                "K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT": "1",
                "K3S_QWEN_MULTI_OBJECTIVE_JOB_TEMPLATE": "/missing-template",
            }
        )
        env.pop("SLM_QWEN_SEARCH_GPU_DEVICES", None)
        env.pop("SLM_QWEN_SEARCH_PARALLELISM", None)

        result = subprocess.run(
            ["bash", str(LAUNCH_SCRIPT)],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing manifest template", result.stderr)
        self.assertNotIn("invalid SLM_QWEN_SEARCH_GPU_DEVICES", result.stderr)


if __name__ == "__main__":
    unittest.main()
