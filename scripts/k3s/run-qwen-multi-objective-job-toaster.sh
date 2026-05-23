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
output_root="${SLM_QWEN_MULTI_ROOT:-/tmp/slm-optimizer-width-random-k3s-short-soak}"
experiment="${SLM_QWEN_MULTI_EXPERIMENT:-width-random-k3s-short-soak}"
study="${SLM_QWEN_MULTI_STUDY:-width-random-k3s-short-soak}"
trial_count="${SLM_QWEN_MULTI_TRIALS:-2}"
tinybench_tasks="${SLM_QWEN_TINYBENCH_TASKS:-tinyBenchmarks}"
width_keep_ratios="${SLM_QWEN_WIDTH_KEEP_RATIOS:-0.95}"
width_targets="${SLM_QWEN_WIDTH_TARGETS:-self_attn,mlp}"
width_group_layer_min="${SLM_QWEN_WIDTH_GROUP_LAYER_MIN:-}"
width_group_layer_max="${SLM_QWEN_WIDTH_GROUP_LAYER_MAX:-}"
width_group_targets="${SLM_QWEN_WIDTH_GROUP_TARGETS:-}"
width_group_max_groups_per_trial="${SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL:-1}"
materialization_policy="${SLM_QWEN_MATERIALIZATION_POLICY:-lean}"
finalist_top_k="${SLM_QWEN_FINALIST_TOP_K:-2}"
latency_calibration_count="${SLM_QWEN_LATENCY_CALIBRATION_COUNT:-2}"
allow_width_dense_fallback="${SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK:-1}"
disable_latency_calibration="${SLM_QWEN_DISABLE_LATENCY_CALIBRATION:-0}"
benchmark_iterations="${SLM_QWEN_BENCHMARK_ITERATIONS:-2}"
benchmark_max_new_tokens="${SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS:-16}"
min_free_disk_gb="${SLM_QWEN_MIN_FREE_DISK_GB:-50}"
min_cuda_compute_capability="${SLM_QWEN_MIN_CUDA_COMPUTE_CAPABILITY:-7.0}"
gpu_count="${K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT:-1}"

usage() {
  cat <<USAGE
Usage: scripts/k3s/run-qwen-multi-objective-job-toaster.sh

Launch the Qwen multi-objective short soak as a toaster k3s GPU Job.

Environment:
  K3S_QWEN_MULTI_OBJECTIVE_IMAGE       Job image. Default: slm-optimizer:local
  K3S_QWEN_MULTI_OBJECTIVE_NAMESPACE   Job namespace. Default: slm-training
  K3S_QWEN_MULTI_OBJECTIVE_JOB_NAME    Job name. Default: qwen-multi-objective-width-random-short-soak
  K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT   Requested GPUs. Default: 1
  K3S_QWEN_MULTI_OBJECTIVE_TIMEOUT     Wait timeout. Default: 7200s
  K3S_MLFLOW_SECRET_NAME               Same-namespace Secret with MinIO keys. Default: mlflow-stack-secrets
  K3S_MLFLOW_TRACKING_URI              In-cluster MLflow URI. Default: http://mlflow.mlflow.svc.cluster.local:5000
  K3S_MLFLOW_S3_ENDPOINT_URL           In-cluster MinIO URI. Default: http://minio.mlflow.svc.cluster.local:9000
  SLM_QWEN_MULTI_TRIALS                Trial count. Default: 2
  SLM_QWEN_WIDTH_KEEP_RATIOS           Width keep ratios. Default: 0.95
  SLM_QWEN_WIDTH_TARGETS               Width targets. Default: self_attn,mlp
  SLM_QWEN_WIDTH_GROUP_LAYER_MIN       Optional structured width-group minimum layer.
  SLM_QWEN_WIDTH_GROUP_LAYER_MAX       Optional structured width-group maximum layer.
  SLM_QWEN_WIDTH_GROUP_TARGETS         Optional structured width-group target-family constraint.
  SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL Maximum structured width groups per trial. Default: 1
  SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK  Dense fallback for smoke materialization. Default: 1
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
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

rendered="$(mktemp)"
cleanup() {
  rm -f "$rendered"
}
trap cleanup EXIT

sed \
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
  -e "s|__TINYBENCH_TASKS__|$tinybench_tasks|g" \
  -e "s|__WIDTH_KEEP_RATIOS__|$width_keep_ratios|g" \
  -e "s|__WIDTH_TARGETS__|$width_targets|g" \
  -e "s|__WIDTH_GROUP_LAYER_MIN__|$width_group_layer_min|g" \
  -e "s|__WIDTH_GROUP_LAYER_MAX__|$width_group_layer_max|g" \
  -e "s|__WIDTH_GROUP_TARGETS__|$width_group_targets|g" \
  -e "s|__WIDTH_GROUP_MAX_GROUPS_PER_TRIAL__|$width_group_max_groups_per_trial|g" \
  -e "s|__MATERIALIZATION_POLICY__|$materialization_policy|g" \
  -e "s|__FINALIST_TOP_K__|$finalist_top_k|g" \
  -e "s|__LATENCY_CALIBRATION_COUNT__|$latency_calibration_count|g" \
  -e "s|__ALLOW_WIDTH_DENSE_FALLBACK__|$allow_width_dense_fallback|g" \
  -e "s|__DISABLE_LATENCY_CALIBRATION__|$disable_latency_calibration|g" \
  -e "s|__BENCHMARK_ITERATIONS__|$benchmark_iterations|g" \
  -e "s|__BENCHMARK_MAX_NEW_TOKENS__|$benchmark_max_new_tokens|g" \
  -e "s|__MIN_FREE_DISK_GB__|$min_free_disk_gb|g" \
  -e "s|__MIN_CUDA_COMPUTE_CAPABILITY__|$min_cuda_compute_capability|g" \
  -e "s|__GPU_COUNT__|$gpu_count|g" \
  "$manifest" > "$rendered"

echo "Launching k3s Qwen multi-objective Job $namespace/$job_name"
kubectl delete job -n "$namespace" "$job_name" --ignore-not-found --wait=true
kubectl apply -f "$rendered"

if ! kubectl wait -n "$namespace" --for=condition=complete "job/$job_name" --timeout="$timeout"; then
  echo "Job did not complete successfully; describing pod state and recent logs." >&2
  kubectl describe -n "$namespace" "job/$job_name" >&2 || true
  kubectl get pods -n "$namespace" -l job-name="$job_name" -o wide >&2 || true
  kubectl logs -n "$namespace" "job/$job_name" --all-containers --tail=-1 >&2 || true
  exit 1
fi

kubectl logs -n "$namespace" "job/$job_name" --all-containers --tail=-1
echo "Completed k3s Qwen multi-objective Job $namespace/$job_name"
