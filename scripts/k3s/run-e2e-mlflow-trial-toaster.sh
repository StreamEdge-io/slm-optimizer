#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_MLFLOW_NAMESPACE:-mlflow}"
run_id="${SLM_E2E_RUN_ID:-issue-70-mlflow-e2e}"
experiment="${SLM_E2E_MLFLOW_EXPERIMENT:-issue-70-validation}"
output_dir="${SLM_E2E_OUTPUT_DIR:-/tmp/slm-optimizer-issue-70-mlflow-e2e}"
mlflow_port="${K3S_MLFLOW_LOCAL_PORT:-15000}"
minio_port="${K3S_MINIO_LOCAL_PORT:-19000}"

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
fi

usage() {
  cat <<USAGE
Usage: scripts/k3s/run-e2e-mlflow-trial-toaster.sh

Run the deterministic e2e optimizer trial and log the run to the toaster MLflow
stack. Runtime MinIO credentials are read from Kubernetes Secret/$namespace/mlflow-stack-secrets
and are exported only to the child Python process.

Environment overrides:
  K3S_MLFLOW_NAMESPACE          Namespace for the MLflow stack. Default: mlflow
  SLM_E2E_RUN_ID                Optimizer run ID. Default: issue-70-mlflow-e2e
  SLM_E2E_MLFLOW_EXPERIMENT     MLflow experiment name. Default: issue-70-validation
  SLM_E2E_OUTPUT_DIR            Local output dir. Default: /tmp/slm-optimizer-issue-70-mlflow-e2e
  K3S_MLFLOW_LOCAL_PORT         Local MLflow port-forward port. Default: 15000
  K3S_MINIO_LOCAL_PORT          Local MinIO port-forward port. Default: 19000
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

decode_secret_key() {
  local key="$1"
  kubectl get secret -n "$namespace" mlflow-stack-secrets -o "jsonpath={.data.$key}" | base64 --decode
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
minio_log="$(mktemp)"
kubectl -n "$namespace" port-forward svc/mlflow "$mlflow_port:5000" >"$mlflow_log" 2>&1 &
mlflow_pid="$!"
kubectl -n "$namespace" port-forward svc/minio "$minio_port:9000" >"$minio_log" 2>&1 &
minio_pid="$!"
trap 'kill "$mlflow_pid" "$minio_pid" >/dev/null 2>&1 || true; rm -f "$mlflow_log" "$minio_log"' EXIT

wait_for_url "http://127.0.0.1:$mlflow_port/health" "MLflow"
wait_for_url "http://127.0.0.1:$minio_port/minio/health/ready" "MinIO"

export MLFLOW_TRACKING_URI="http://127.0.0.1:$mlflow_port"
export MLFLOW_S3_ENDPOINT_URL="http://127.0.0.1:$minio_port"
export AWS_ACCESS_KEY_ID
export AWS_SECRET_ACCESS_KEY
AWS_ACCESS_KEY_ID="$(decode_secret_key minio-access-key-id)"
AWS_SECRET_ACCESS_KEY="$(decode_secret_key minio-secret-access-key)"
export PYTHONPATH="${PYTHONPATH:-src}"

run python3 - <<'PY'
from importlib.metadata import version

print(f"mlflow=={version('mlflow')}")
print(f"boto3=={version('boto3')}")
PY

run python3 -m slm_optimizer.optimization.e2e_trial \
  --run-id "$run_id" \
  --output-dir "$output_dir" \
  --mlflow-tracking-uri "$MLFLOW_TRACKING_URI" \
  --mlflow-experiment-name "$experiment"
