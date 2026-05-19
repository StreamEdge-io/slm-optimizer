#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_MLFLOW_NAMESPACE:-mlflow}"
run_id="${SLM_QWEN_MATERIALIZE_RUN_ID:-issue-137-qwen-materialization}"
experiment="${SLM_QWEN_MATERIALIZE_EXPERIMENT:-issue-137-qwen-materialization}"
quality_report="${SLM_QWEN_QUALITY_REPORT_PATH:-}"
output_dir="${SLM_QWEN_MATERIALIZE_OUTPUT_DIR:-/tmp/slm-optimizer-issue-137-qwen-materialization}"
mlflow_port="${K3S_MLFLOW_LOCAL_PORT:-15000}"
allow_width_dense_fallback="${SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK:-false}"

usage() {
  cat <<'EOF'
Materialize accepted Qwen/Qwen2-1.5B quality-search candidates and log one
MLflow run per deployable candidate.

Environment:
  SLM_QWEN_QUALITY_REPORT_PATH       Required path to qwen-quality-search-report.json
  SLM_QWEN_MATERIALIZE_RUN_ID        Run ID. Default: issue-137-qwen-materialization
  SLM_QWEN_MATERIALIZE_EXPERIMENT    MLflow experiment. Default: issue-137-qwen-materialization
  SLM_QWEN_MATERIALIZE_OUTPUT_DIR    Candidate output directory under /tmp by default
  SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK Set true to save dense masked width candidates
  K3S_MLFLOW_NAMESPACE               MLflow namespace. Default: mlflow
  K3S_MLFLOW_LOCAL_PORT              Local MLflow port-forward port. Default: 15000
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ -z "$quality_report" ]]; then
  echo "SLM_QWEN_QUALITY_REPORT_PATH is required" >&2
  usage >&2
  exit 2
fi

if [[ ! -f "$quality_report" ]]; then
  echo "Quality report not found: $quality_report" >&2
  exit 2
fi

wait_for_url() {
  local url="$1"
  local name="$2"
  for _ in $(seq 1 60); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  echo "$name did not become ready at $url" >&2
  return 1
}

mlflow_log="$(mktemp)"
kubectl -n "$namespace" port-forward svc/mlflow "$mlflow_port:5000" >"$mlflow_log" 2>&1 &
mlflow_pid="$!"
trap 'kill "$mlflow_pid" >/dev/null 2>&1 || true; rm -f "$mlflow_log"' EXIT

wait_for_url "http://127.0.0.1:$mlflow_port/health" "MLflow"

args=(
  --run-id "$run_id"
  --quality-report-path "$quality_report"
  --output-dir "$output_dir"
  --mlflow-tracking-uri "http://127.0.0.1:$mlflow_port"
  --mlflow-experiment-name "$experiment"
  --experiment-name "$experiment"
)

if [[ "$allow_width_dense_fallback" == "true" ]]; then
  args+=(--allow-width-dense-fallback)
fi

PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_candidate_materialization "${args[@]}"
