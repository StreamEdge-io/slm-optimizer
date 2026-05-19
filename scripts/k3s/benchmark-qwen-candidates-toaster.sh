#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_MLFLOW_NAMESPACE:-mlflow}"
run_id="${SLM_QWEN_BENCHMARK_RUN_ID:-issue-138-qwen-candidate-benchmark}"
experiment="${SLM_QWEN_BENCHMARK_EXPERIMENT:-issue-138-qwen-candidate-benchmark}"
materialization_report="${SLM_QWEN_MATERIALIZATION_REPORT_PATH:-}"
output_dir="${SLM_QWEN_BENCHMARK_OUTPUT_DIR:-/tmp/slm-optimizer-issue-138-qwen-candidate-benchmark}"
mlflow_port="${K3S_MLFLOW_LOCAL_PORT:-15000}"
device="${SLM_QWEN_BENCHMARK_DEVICE:-cuda}"
iterations="${SLM_QWEN_BENCHMARK_ITERATIONS:-3}"
max_new_tokens="${SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS:-16}"

usage() {
  cat <<'EOF'
Benchmark materialized Qwen/Qwen2-1.5B candidates and log latency,
throughput, GPU memory, and load-time metrics to MLflow.

Environment:
  SLM_QWEN_MATERIALIZATION_REPORT_PATH Required path to qwen-candidate-materialization-report.json
  SLM_QWEN_BENCHMARK_RUN_ID            Run ID. Default: issue-138-qwen-candidate-benchmark
  SLM_QWEN_BENCHMARK_EXPERIMENT        MLflow experiment. Default: issue-138-qwen-candidate-benchmark
  SLM_QWEN_BENCHMARK_OUTPUT_DIR        Output directory under /tmp by default
  SLM_QWEN_BENCHMARK_DEVICE            Device. Default: cuda
  SLM_QWEN_BENCHMARK_ITERATIONS        Measured iterations. Default: 3
  SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS    Tokens generated per prompt. Default: 16
  K3S_MLFLOW_NAMESPACE                 MLflow namespace. Default: mlflow
  K3S_MLFLOW_LOCAL_PORT                Local MLflow port-forward port. Default: 15000
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ -z "$materialization_report" ]]; then
  echo "SLM_QWEN_MATERIALIZATION_REPORT_PATH is required" >&2
  usage >&2
  exit 2
fi

if [[ ! -f "$materialization_report" ]]; then
  echo "Materialization report not found: $materialization_report" >&2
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

PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_candidate_benchmark \
  --run-id "$run_id" \
  --materialization-report-path "$materialization_report" \
  --output-dir "$output_dir" \
  --device "$device" \
  --benchmark-iterations "$iterations" \
  --max-new-tokens "$max_new_tokens" \
  --mlflow-tracking-uri "http://127.0.0.1:$mlflow_port" \
  --mlflow-experiment-name "$experiment"
