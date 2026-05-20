#!/usr/bin/env bash
set -euo pipefail

mode="${1:-start}"
toaster_host="${K3S_TOASTER_HOST:-toaster}"
monitoring_namespace="${K3S_MONITORING_NAMESPACE:-monitoring}"
mlflow_namespace="${K3S_MLFLOW_NAMESPACE:-mlflow}"
kfp_namespace="${K3S_KFP_NAMESPACE:-kubeflow}"
ray_namespace="${K3S_RAY_CLUSTER_NAMESPACE:-slm-training}"
ray_cluster="${K3S_RAY_CLUSTER_NAME:-slm-ray-smoke}"
gpu_namespace="${K3S_GPU_OPERATOR_NAMESPACE:-gpu-operator}"
state_dir="${K3S_PORT_FORWARD_STATE_DIR:-/tmp/slm-optimizer-toaster-port-forwards}"

usage() {
  cat <<'EOF'
Usage: scripts/k3s/port-forward-toaster-services.sh [start|stop|status|dry-run]

Starts useful toaster k3s UI/API port-forwards bound to 0.0.0.0.
Background process logs and PID files are written under:
  ${K3S_PORT_FORWARD_STATE_DIR:-/tmp/slm-optimizer-toaster-port-forwards}

Environment overrides:
  K3S_TOASTER_HOST                  Hostname to print in URLs. Default: toaster
  K3S_MONITORING_NAMESPACE          Monitoring namespace. Default: monitoring
  K3S_MLFLOW_NAMESPACE              MLflow namespace. Default: mlflow
  K3S_KFP_NAMESPACE                 Kubeflow namespace. Default: kubeflow
  K3S_RAY_CLUSTER_NAMESPACE         Ray cluster namespace. Default: slm-training
  K3S_RAY_CLUSTER_NAME              Ray cluster name. Default: slm-ray-smoke
  K3S_GPU_OPERATOR_NAMESPACE        GPU Operator namespace. Default: gpu-operator
  K3S_PORT_FORWARD_STATE_DIR        PID/log directory. Default: /tmp/slm-optimizer-toaster-port-forwards
EOF
}

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
fi

case "$mode" in
  start | stop | status | dry-run) ;;
  -h | --help | help)
    usage
    exit 0
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

mkdir -p "$state_dir"

slugify() {
  printf '%s' "$1" | tr '/: ' '---' | tr -cd '[:alnum:]_.-'
}

pid_file_for() {
  local key="$1"
  printf '%s/%s.pid' "$state_dir" "$(slugify "$key")"
}

log_file_for() {
  local key="$1"
  printf '%s/%s.log' "$state_dir" "$(slugify "$key")"
}

is_pid_alive() {
  local pid_file="$1"
  [[ -s "$pid_file" ]] && kill -0 "$(cat "$pid_file")" >/dev/null 2>&1
}

is_port_listening() {
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -ltn "( sport = :$port )" | tail -n +2 | grep -q .
  elif command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1
  else
    return 1
  fi
}

print_endpoint() {
  local purpose="$1"
  local url="$2"
  local detail="$3"
  printf '%-24s %s\n' "$purpose:" "$url"
  printf '  %s\n' "$detail"
}

resource_exists() {
  local namespace="$1"
  local resource="$2"
  kubectl -n "$namespace" get "$resource" >/dev/null 2>&1
}

start_forward() {
  local purpose="$1"
  local namespace="$2"
  local resource="$3"
  local local_port="$4"
  local remote_port="$5"
  local path="$6"
  local detail="$7"
  local url="http://$toaster_host:$local_port$path"
  local key="$namespace-$resource-$local_port"
  local pid_file
  local log_file
  pid_file="$(pid_file_for "$key")"
  log_file="$(log_file_for "$key")"

  print_endpoint "$purpose" "$url" "$detail"

  if [[ "$mode" == "dry-run" ]]; then
    printf '  dry-run: kubectl -n %s port-forward --address 0.0.0.0 %s %s:%s\n' \
      "$namespace" "$resource" "$local_port" "$remote_port"
    return 0
  fi

  if ! resource_exists "$namespace" "$resource"; then
    printf '  skipped: %s/%s is not present\n' "$namespace" "$resource" >&2
    return 0
  fi

  if is_pid_alive "$pid_file"; then
    printf '  already running: pid %s, log %s\n' "$(cat "$pid_file")" "$log_file"
    return 0
  fi

  if is_port_listening "$local_port"; then
    printf '  skipped: local port %s is already listening\n' "$local_port" >&2
    return 0
  fi

  nohup kubectl -n "$namespace" port-forward --address 0.0.0.0 "$resource" "$local_port:$remote_port" \
    >"$log_file" 2>&1 &
  local pid="$!"
  printf '%s\n' "$pid" >"$pid_file"
  printf '  started: pid %s, log %s\n' "$pid" "$log_file"
}

start_ray_dashboard() {
  local purpose="Ray Dashboard"
  local local_port="18265"
  local remote_port="8265"
  local path="/"
  local detail="Ray cluster task/resource dashboard for distributed optimizer workers."
  local pod

  if [[ "$mode" == "dry-run" ]]; then
    print_endpoint "$purpose" "http://$toaster_host:$local_port$path" "$detail"
    printf '  dry-run: resolve head pod with ray.io/cluster=%s,ray.io/node-type=head and port-forward pod/<head> %s:%s\n' \
      "$ray_cluster" "$local_port" "$remote_port"
    return 0
  fi

  pod="$(kubectl get pods -n "$ray_namespace" \
    -l "ray.io/cluster=$ray_cluster,ray.io/node-type=head" \
    -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)"
  if [[ -z "$pod" ]]; then
    printf '  skipped: no Ray head pod found for cluster %s in namespace %s\n' "$ray_cluster" "$ray_namespace" >&2
    return 0
  fi

  start_forward "$purpose" "$ray_namespace" "pod/$pod" "$local_port" "$remote_port" "$path" "$detail"
}

stop_forward() {
  local pid_file="$1"
  local pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" >/dev/null 2>&1; then
    kill "$pid" >/dev/null 2>&1 || true
    printf 'stopped pid %s (%s)\n' "$pid" "$pid_file"
  fi
  rm -f "$pid_file"
}

show_status() {
  local found=0
  local pid_file
  shopt -s nullglob
  for pid_file in "$state_dir"/*.pid; do
    found=1
    if is_pid_alive "$pid_file"; then
      printf 'running pid %s (%s)\n' "$(cat "$pid_file")" "$pid_file"
    else
      printf 'stale pid file (%s)\n' "$pid_file"
    fi
  done
  shopt -u nullglob
  if [[ "$found" -eq 0 ]]; then
    printf 'no toaster port-forward PID files in %s\n' "$state_dir"
  fi
}

if [[ "$mode" == "stop" ]]; then
  shopt -s nullglob
  for pid_file in "$state_dir"/*.pid; do
    stop_forward "$pid_file"
  done
  shopt -u nullglob
  exit 0
fi

if [[ "$mode" == "status" ]]; then
  show_status
  exit 0
fi

printf 'Starting toaster k3s port-forwards with --address 0.0.0.0\n'
printf 'State directory: %s\n\n' "$state_dir"

start_forward "Grafana" "$monitoring_namespace" "svc/kube-prometheus-stack-grafana" "13000" "80" "/" \
  "Dashboards for Qwen optimization, GPU/DCGM, node health, pod startup latency, Prometheus, and Loki Explore."
start_forward "Prometheus" "$monitoring_namespace" "svc/kube-prometheus-stack-prometheus" "19090" "9090" "/" \
  "Prometheus query UI and API for cluster, Kueue, pod, node, and DCGM metrics."
start_forward "Alertmanager" "$monitoring_namespace" "svc/kube-prometheus-stack-alertmanager" "19093" "9093" "/" \
  "Alertmanager UI for kube-prometheus-stack alerts."
start_forward "Loki" "$monitoring_namespace" "svc/loki-gateway" "13100" "80" "/loki/api/v1/status/buildinfo" \
  "Loki gateway API used by Grafana Explore for aggregated Kubernetes logs."
start_forward "DCGM Metrics" "$gpu_namespace" "svc/nvidia-dcgm-exporter" "19400" "9400" "/metrics" \
  "Direct NVIDIA DCGM exporter metrics for GPU utilization and framebuffer usage."
start_forward "MLflow" "$mlflow_namespace" "svc/mlflow" "15000" "5000" "/" \
  "MLflow experiments, candidate runs, metrics, params, and artifacts."
start_forward "MinIO API" "$mlflow_namespace" "svc/minio" "19000" "9000" "/minio/health/ready" \
  "S3-compatible artifact API backing MLflow and KFP artifact storage."
start_forward "MinIO Console" "$mlflow_namespace" "svc/minio" "19001" "9001" "/" \
  "MinIO web console for inspecting artifact buckets."
start_forward "Optuna Dashboard" "$mlflow_namespace" "svc/optuna-dashboard" "18081" "8080" "/" \
  "Optuna study dashboard for optimization trial history."
start_forward "KFP UI" "$kfp_namespace" "svc/ml-pipeline-ui" "18080" "80" "/" \
  "Kubeflow Pipelines UI for pipeline runs and task status."
start_forward "KFP API" "$kfp_namespace" "svc/ml-pipeline" "18888" "8888" "/apis/v2beta1/healthz" \
  "Kubeflow Pipelines API endpoint for SDK and health checks."
start_forward "KFP Artifact S3" "$kfp_namespace" "svc/seaweedfs" "19002" "9000" "/" \
  "KFP dev artifact store S3-compatible endpoint exposed by the SeaweedFS service overlay."
start_ray_dashboard

printf '\nUse this to stop the background forwards:\n'
printf '  scripts/k3s/port-forward-toaster-services.sh stop\n'
