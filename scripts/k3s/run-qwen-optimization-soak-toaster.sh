#!/usr/bin/env bash
set -euo pipefail

mode="${SLM_QWEN_SOAK_MODE:-smoke1}"
root="${SLM_QWEN_SOAK_ROOT:-/tmp/slm-optimizer-issue-141-qwen-soak}"
run_id="${SLM_QWEN_SOAK_RUN_ID:-issue-141-$mode}"
experiment="${SLM_QWEN_SOAK_EXPERIMENT:-issue-141-qwen-soak}"
device="${SLM_QWEN_SOAK_DEVICE:-cuda}"
max_loss_regression="${SLM_QWEN_SOAK_MAX_LOSS_REGRESSION:-0.05}"
benchmark_iterations="${SLM_QWEN_SOAK_BENCHMARK_ITERATIONS:-3}"
benchmark_tokens="${SLM_QWEN_SOAK_BENCHMARK_MAX_NEW_TOKENS:-16}"
dashboard_evidence="${SLM_QWEN_SOAK_DASHBOARD_EVIDENCE_DIR:-$root/dashboard-evidence}"
mlflow_namespace="${K3S_MLFLOW_NAMESPACE:-mlflow}"
mlflow_port="${K3S_MLFLOW_LOCAL_PORT:-15000}"
minio_port="${K3S_MINIO_LOCAL_PORT:-19000}"

usage() {
  cat <<'EOF'
Run the Qwen/Qwen2-1.5B optimization smoke/soak flow on toaster.

Modes:
  smoke1  One depth-pruned candidate.
  smoke3  Three depth-pruned candidates.
  soak    Multi-candidate long soak. Use SLM_QWEN_SOAK_CANDIDATE_COUNT and shell timeout/supervisor for duration.

Environment:
  SLM_QWEN_SOAK_MODE                  smoke1, smoke3, or soak. Default: smoke1
  SLM_QWEN_SOAK_ROOT                  Evidence/output root under /tmp by default
  SLM_QWEN_SOAK_RUN_ID                Run ID. Default: issue-141-$mode
  SLM_QWEN_SOAK_EXPERIMENT            MLflow experiment. Default: issue-141-qwen-soak
  SLM_QWEN_SOAK_DEVICE                Device. Default: cuda
  SLM_QWEN_SOAK_CANDIDATE_COUNT       Candidate count for soak mode. Default: 6
  SLM_QWEN_SOAK_BENCHMARK_ITERATIONS  Benchmark iterations. Default: 3
  SLM_QWEN_SOAK_BENCHMARK_MAX_NEW_TOKENS Generated tokens per prompt. Default: 16
  K3S_MLFLOW_NAMESPACE                MLflow namespace. Default: mlflow
  K3S_MLFLOW_LOCAL_PORT               Local MLflow port-forward port. Default: 15000
  K3S_MINIO_LOCAL_PORT                Local MinIO port-forward port. Default: 19000
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

case "$mode" in
  smoke1)
    candidate_count=1
    ;;
  smoke3)
    candidate_count=3
    ;;
  soak)
    candidate_count="${SLM_QWEN_SOAK_CANDIDATE_COUNT:-6}"
    ;;
  *)
    echo "Unsupported SLM_QWEN_SOAK_MODE: $mode" >&2
    usage >&2
    exit 2
    ;;
esac

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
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

decode_secret_key() {
  local key="$1"
  kubectl get secret -n "$mlflow_namespace" mlflow-stack-secrets -o "jsonpath={.data.$key}" | base64 --decode
}

mkdir -p "$root"
quality_dir="$root/quality"
materialization_dir="$root/materialization"
benchmark_dir="$root/benchmark"
tracking_dir="$root/tracking"
final_report="$root/qwen-soak-final-report.json"

mlflow_log="$(mktemp)"
minio_log="$(mktemp)"
kubectl -n "$mlflow_namespace" port-forward svc/mlflow "$mlflow_port:5000" >"$mlflow_log" 2>&1 &
mlflow_pid="$!"
kubectl -n "$mlflow_namespace" port-forward svc/minio "$minio_port:9000" >"$minio_log" 2>&1 &
minio_pid="$!"
trap 'kill "$mlflow_pid" "$minio_pid" >/dev/null 2>&1 || true; rm -f "$mlflow_log" "$minio_log"' EXIT

wait_for_url "http://127.0.0.1:$mlflow_port/health" "MLflow"
wait_for_url "http://127.0.0.1:$minio_port/minio/health/ready" "MinIO"

export MLFLOW_S3_ENDPOINT_URL="http://127.0.0.1:$minio_port"
export AWS_ACCESS_KEY_ID
export AWS_SECRET_ACCESS_KEY
AWS_ACCESS_KEY_ID="$(decode_secret_key minio-access-key-id)"
AWS_SECRET_ACCESS_KEY="$(decode_secret_key minio-secret-access-key)"

PYTHONPATH=src python3 - <<'PY' "$run_id" "$quality_dir" "$device" "$max_loss_regression" "$candidate_count" "http://127.0.0.1:$mlflow_port" "$experiment"
import json
import sys
from pathlib import Path

from slm_optimizer.optimization import QwenPruningMaskSpec, QwenQualitySearchConfig, run_qwen_quality_search

run_id, output_dir, device, max_loss_regression, candidate_count, tracking_uri, experiment = sys.argv[1:]
count = int(candidate_count)
layer_order = (22, 20, 24, 21, 23, 25, 26)
if count > len(layer_order):
    raise SystemExit(f"candidate_count {count} exceeds supported depth candidate count {len(layer_order)}")
candidates = tuple(
    QwenPruningMaskSpec(candidate_id=f"depth{index}", depth_layers=(index,), width_keep_ratio=1.0)
    for index in layer_order[:count]
)
report = run_qwen_quality_search(
    QwenQualitySearchConfig(
        run_id=run_id,
        output_dir=Path(output_dir),
        device=device,
        max_loss_regression=float(max_loss_regression),
        candidates=candidates,
        mlflow_tracking_uri=tracking_uri,
        mlflow_experiment_name=experiment,
    )
)
print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
if report.failure_modes:
    raise SystemExit(1)
if report.accepted_count == 0:
    raise SystemExit("quality search produced no accepted candidates")
PY

PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_candidate_materialization \
  --run-id "$run_id" \
  --quality-report-path "$quality_dir/qwen-quality-search-report.json" \
  --output-dir "$materialization_dir" \
  --mlflow-tracking-uri "http://127.0.0.1:$mlflow_port" \
  --mlflow-experiment-name "$experiment" \
  --experiment-name "$experiment"

PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_candidate_benchmark \
  --run-id "$run_id" \
  --materialization-report-path "$materialization_dir/qwen-candidate-materialization-report.json" \
  --output-dir "$benchmark_dir" \
  --device "$device" \
  --benchmark-iterations "$benchmark_iterations" \
  --max-new-tokens "$benchmark_tokens" \
  --mlflow-tracking-uri "http://127.0.0.1:$mlflow_port" \
  --mlflow-experiment-name "$experiment"

PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_soak_tracking \
  --run-id "$run_id" \
  --output-dir "$tracking_dir" \
  --quality-report-path "$quality_dir/qwen-quality-search-report.json" \
  --materialization-report-path "$materialization_dir/qwen-candidate-materialization-report.json" \
  --benchmark-report-path "$benchmark_dir/qwen-candidate-benchmark-report.json" \
  --mlflow-tracking-uri "http://127.0.0.1:$mlflow_port" \
  --mlflow-experiment-name "$experiment"

K3S_QWEN_DASHBOARD_EVIDENCE_DIR="$dashboard_evidence" scripts/k3s/validate-qwen-optimization-dashboard-toaster.sh

PYTHONPATH=src python3 - <<'PY' "$run_id" "$quality_dir/qwen-quality-search-report.json" "$materialization_dir/qwen-candidate-materialization-report.json" "$benchmark_dir/qwen-candidate-benchmark-report.json" "$tracking_dir/qwen-soak-tracking-payload.json" "$final_report"
import json
import sys
from pathlib import Path

run_id, quality_path, materialization_path, benchmark_path, tracking_path, final_report = sys.argv[1:]
quality = json.loads(Path(quality_path).read_text(encoding="utf-8"))
materialization = json.loads(Path(materialization_path).read_text(encoding="utf-8"))
benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
tracking = json.loads(Path(tracking_path).read_text(encoding="utf-8"))
ranked = benchmark.get("candidates", [])
payload = {
    "schema_version": "qwen-soak-final-report-v1",
    "run_id": run_id,
    "accepted_count": quality.get("accepted_count", 0),
    "materialized_count": materialization.get("materialized_count", 0),
    "benchmarked_count": benchmark.get("benchmarked_count", 0),
    "mlflow_candidate_runs": [
        {"candidate_id": candidate["candidate_id"], "run_id": candidate.get("existing_mlflow_run_id")}
        for candidate in tracking.get("candidates", [])
    ],
    "ranked_candidates": [
        {
            "rank": candidate.get("rank"),
            "candidate_id": candidate.get("candidate_id"),
            "artifact_uri": candidate.get("artifact_uri"),
            "heldout_loss": candidate.get("quality", {}).get("heldout_loss"),
            "loss_regression": candidate.get("quality", {}).get("loss_regression"),
            "latency_p95_seconds": candidate.get("latency_p95_seconds"),
            "tokens_per_second": candidate.get("tokens_per_second"),
            "gpu_memory_peak_mb": candidate.get("gpu_memory_peak_mb"),
            "benchmark_passed": candidate.get("benchmark_passed"),
            "failure_modes": candidate.get("failure_modes", []),
        }
        for candidate in ranked
    ],
}
Path(final_report).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
print(json.dumps(payload, indent=2, sort_keys=True))
PY

echo "Final report: $final_report"
