#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_MLFLOW_NAMESPACE:-mlflow}"
run_id="${SLM_QWEN_SOAK_RUN_ID:-issue-139-qwen-soak}"
experiment="${SLM_QWEN_SOAK_EXPERIMENT:-issue-139-qwen-soak}"
quality_report="${SLM_QWEN_QUALITY_REPORT_PATH:-}"
materialization_report="${SLM_QWEN_MATERIALIZATION_REPORT_PATH:-}"
benchmark_report="${SLM_QWEN_BENCHMARK_REPORT_PATH:-}"
output_dir="${SLM_QWEN_SOAK_OUTPUT_DIR:-/tmp/slm-optimizer-issue-139-qwen-soak}"
mlflow_port="${K3S_MLFLOW_LOCAL_PORT:-15000}"

usage() {
  cat <<'EOF'
Log Qwen smoke/soak tracking payloads to MLflow with one run per optimized
candidate and aggregate artifacts attached to each candidate run.

Environment:
  SLM_QWEN_QUALITY_REPORT_PATH          Optional qwen-quality-search-report.json
  SLM_QWEN_MATERIALIZATION_REPORT_PATH  Optional qwen-candidate-materialization-report.json
  SLM_QWEN_BENCHMARK_REPORT_PATH        Optional qwen-candidate-benchmark-report.json
  SLM_QWEN_SOAK_RUN_ID                  Run ID. Default: issue-139-qwen-soak
  SLM_QWEN_SOAK_EXPERIMENT              MLflow experiment. Default: issue-139-qwen-soak
  SLM_QWEN_SOAK_OUTPUT_DIR              Output directory under /tmp by default
  K3S_MLFLOW_NAMESPACE                  MLflow namespace. Default: mlflow
  K3S_MLFLOW_LOCAL_PORT                 Local MLflow port-forward port. Default: 15000
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

args=(--run-id "$run_id" --output-dir "$output_dir")

if [[ -n "$quality_report" ]]; then
  args+=(--quality-report-path "$quality_report")
fi
if [[ -n "$materialization_report" ]]; then
  args+=(--materialization-report-path "$materialization_report")
fi
if [[ -n "$benchmark_report" ]]; then
  args+=(--benchmark-report-path "$benchmark_report")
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

PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_soak_tracking \
  "${args[@]}" \
  --mlflow-tracking-uri "http://127.0.0.1:$mlflow_port" \
  --mlflow-experiment-name "$experiment"
