#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_MLFLOW_NAMESPACE:-mlflow}"
run_id="${SLM_QWEN_SEARCH_RUN_ID:-issue-136-qwen-quality-search}"
experiment="${SLM_QWEN_SEARCH_EXPERIMENT:-issue-136-qwen-quality-search}"
output_dir="${SLM_QWEN_SEARCH_OUTPUT_DIR:-/tmp/slm-optimizer-issue-136-qwen-quality-search}"
mlflow_port="${K3S_MLFLOW_LOCAL_PORT:-15000}"
device="${SLM_QWEN_SEARCH_DEVICE:-cuda}"

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
fi

usage() {
  cat <<USAGE
Usage: scripts/k3s/run-qwen-quality-search-toaster.sh

Run the Epic 8.1 Qwen/Qwen2-1.5B GPU-resident quality search on toaster and
log one MLflow run per accepted candidate.

Environment overrides:
  K3S_MLFLOW_NAMESPACE          Namespace for the MLflow stack. Default: mlflow
  SLM_QWEN_SEARCH_RUN_ID        Search run ID. Default: issue-136-qwen-quality-search
  SLM_QWEN_SEARCH_EXPERIMENT    MLflow experiment name. Default: issue-136-qwen-quality-search
  SLM_QWEN_SEARCH_OUTPUT_DIR    Local output directory. Default: /tmp/slm-optimizer-issue-136-qwen-quality-search
  SLM_QWEN_SEARCH_DEVICE        Device for model execution. Default: cuda
  K3S_MLFLOW_LOCAL_PORT         Local MLflow port-forward port. Default: 15000
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

run() {
  echo
  echo "+ $*"
  "$@"
}

wait_for_url() {
  local url="$1"
  local description="$2"

  for _ in $(seq 1 60); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done

  echo "Timed out waiting for $description at $url" >&2
  return 1
}

mlflow_log="$(mktemp)"
kubectl -n "$namespace" port-forward svc/mlflow "$mlflow_port:5000" >"$mlflow_log" 2>&1 &
mlflow_pid="$!"
trap 'kill "$mlflow_pid" >/dev/null 2>&1 || true; rm -f "$mlflow_log"' EXIT

wait_for_url "http://127.0.0.1:$mlflow_port/health" "MLflow"

export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
run python3 -m slm_optimizer.optimization.qwen_quality_search \
  --run-id "$run_id" \
  --output-dir "$output_dir" \
  --device "$device" \
  --mlflow-tracking-uri "http://127.0.0.1:$mlflow_port" \
  --mlflow-experiment-name "$experiment"
