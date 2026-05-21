#!/usr/bin/env bash
set -euo pipefail

run_id="${SLM_QWEN_MULTI_RUN_ID:-issue-142-qwen-multi-objective}"
root="${SLM_QWEN_MULTI_ROOT:-/tmp/slm-optimizer-issue-142-qwen-multi-objective}"
experiment="${SLM_QWEN_MULTI_EXPERIMENT:-issue-142-qwen-multi-objective}"
study_name="${SLM_QWEN_MULTI_STUDY:-issue-142-qwen-multi-objective}"
optuna_storage_url="${SLM_QWEN_OPTUNA_STORAGE_URL:-}"
trial_count="${SLM_QWEN_MULTI_TRIALS:-2}"
tasks="${SLM_QWEN_TINYBENCH_TASKS:-tinyBenchmarks}"
device="${SLM_QWEN_MULTI_DEVICE:-cuda}"
benchmark_iterations="${SLM_QWEN_BENCHMARK_ITERATIONS:-3}"
benchmark_tokens="${SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS:-16}"
materialization_policy="${SLM_QWEN_MATERIALIZATION_POLICY:-lean}"
finalist_top_k="${SLM_QWEN_FINALIST_TOP_K:-3}"
latency_calibration_count="${SLM_QWEN_LATENCY_CALIBRATION_COUNT:-3}"
min_free_disk_gb="${SLM_QWEN_MIN_FREE_DISK_GB:-50}"
run_until="${SLM_QWEN_RUN_UNTIL:-}"
min_duration_seconds="${SLM_QWEN_MIN_DURATION_SECONDS:-}"
max_deadline_trials="${SLM_QWEN_MAX_DEADLINE_TRIALS:-100000}"
tinybench_limit="${SLM_QWEN_TINYBENCH_LIMIT:-}"
namespace="${K3S_MLFLOW_NAMESPACE:-mlflow}"
secret_name="${K3S_MLFLOW_SECRET_NAME:-mlflow-stack-secrets}"
mlflow_port="${K3S_MLFLOW_PORT:-15000}"
minio_port="${K3S_MINIO_PORT:-19000}"

usage() {
  cat <<USAGE
Usage: scripts/k3s/run-qwen-multi-objective-toaster.sh

Run Qwen/Qwen2-1.5B multi-objective optimization on toaster.

Environment:
  SLM_QWEN_MULTI_RUN_ID              Run ID. Default: issue-142-qwen-multi-objective
  SLM_QWEN_MULTI_ROOT                Evidence/output root under /tmp.
  SLM_QWEN_MULTI_EXPERIMENT          MLflow experiment name.
  SLM_QWEN_MULTI_STUDY               Optuna study name.
  SLM_QWEN_OPTUNA_STORAGE_URL        Optional Optuna storage URL. Defaults to in-memory study.
  SLM_QWEN_MULTI_TRIALS              Trial count. Default: 2
  SLM_QWEN_TINYBENCH_TASKS           tinyBenchmarks task group/list. Default: tinyBenchmarks
  SLM_QWEN_TINYBENCH_LIMIT           Optional lm-eval limit for quick smoke.
  SLM_QWEN_BENCHMARK_ITERATIONS      Latency benchmark iterations. Default: 3
  SLM_QWEN_MATERIALIZATION_POLICY    lean or per-trial. Default: lean
  SLM_QWEN_FINALIST_TOP_K            Additional top quality finalists. Default: 3
  SLM_QWEN_LATENCY_CALIBRATION_COUNT Calibration sample count. Default: 3
  SLM_QWEN_DISABLE_LATENCY_CALIBRATION Set to 1 to disable non-finalist calibration.
  SLM_QWEN_MIN_FREE_DISK_GB          Minimum free disk guard in GiB. Default: 50
  SLM_QWEN_RUN_UNTIL                 Optional ISO-8601 or epoch deadline for soak mode.
  SLM_QWEN_MIN_DURATION_SECONDS      Optional minimum runtime for soak mode.
  SLM_QWEN_MAX_DEADLINE_TRIALS       Safety cap for deadline/min-duration mode. Default: 100000
  SLM_QWEN_INSTALL_BENCHMARK_DEPS    Set to 1 to install optional deps with pip if missing.
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

decode_secret_key() {
  local key="$1"
  kubectl -n "$namespace" get secret "$secret_name" -o "jsonpath={.data.${key}}" | base64 -d
}

wait_for_url() {
  local url="$1"
  local name="$2"
  for _ in $(seq 1 60); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      echo "$name is reachable at $url"
      return 0
    fi
    sleep 2
  done
  echo "$name did not become reachable at $url" >&2
  return 1
}

mkdir -p "$root"

if ! python3 - <<'PY'
import importlib.util
import sys
missing = [name for name in ("optuna", "lm_eval") if importlib.util.find_spec(name) is None]
if missing:
    print(",".join(missing))
    sys.exit(1)
PY
then
  if [[ "${SLM_QWEN_INSTALL_BENCHMARK_DEPS:-0}" == "1" ]]; then
    python3 -m pip install \
      'optuna>=3.6' \
      'psycopg[binary]>=3.1' \
      'lm_eval[hf]>=0.4.0' \
      'datasets>=2.18' \
      'evaluate>=0.4' \
      'tinyBenchmarks @ git+https://github.com/felipemaiapolo/tinyBenchmarks.git' \
      'boto3>=1.34' \
      'mlflow>=2.17,<3'
  else
    echo "Missing benchmark dependencies. Install with:" >&2
    echo "  python3 -m pip install 'optuna>=3.6' 'psycopg[binary]>=3.1' 'lm_eval[hf]>=0.4.0' 'datasets>=2.18' 'evaluate>=0.4' 'tinyBenchmarks @ git+https://github.com/felipemaiapolo/tinyBenchmarks.git'" >&2
    echo "or rerun with SLM_QWEN_INSTALL_BENCHMARK_DEPS=1." >&2
    exit 1
  fi
fi

mlflow_log="$(mktemp)"
minio_log="$(mktemp)"
kubectl -n "$namespace" port-forward svc/mlflow "$mlflow_port:5000" >"$mlflow_log" 2>&1 &
mlflow_pid="$!"
kubectl -n "$namespace" port-forward svc/minio "$minio_port:9000" >"$minio_log" 2>&1 &
minio_pid="$!"
trap 'kill "$mlflow_pid" "$minio_pid" >/dev/null 2>&1 || true; rm -f "$mlflow_log" "$minio_log"' EXIT

wait_for_url "http://127.0.0.1:$mlflow_port/health" "MLflow"
wait_for_url "http://127.0.0.1:$minio_port/minio/health/ready" "MinIO"

export MLFLOW_S3_ENDPOINT_URL="http://127.0.0.1:$minio_port"
export AWS_ACCESS_KEY_ID
export AWS_SECRET_ACCESS_KEY
AWS_ACCESS_KEY_ID="$(decode_secret_key minio-access-key-id)"
AWS_SECRET_ACCESS_KEY="$(decode_secret_key minio-secret-access-key)"

args=(
  -m slm_optimizer.optimization.qwen_multi_objective
  --run-id "$run_id"
  --output-dir "$root"
  --device "$device"
  --trial-count "$trial_count"
  --study-name "$study_name"
  --tinybenchmarks-tasks "$tasks"
  --benchmark-iterations "$benchmark_iterations"
  --benchmark-max-new-tokens "$benchmark_tokens"
  --materialization-policy "$materialization_policy"
  --finalist-top-k "$finalist_top_k"
  --latency-calibration-count "$latency_calibration_count"
  --min-free-disk-gb "$min_free_disk_gb"
  --max-deadline-trials "$max_deadline_trials"
  --mlflow-tracking-uri "http://127.0.0.1:$mlflow_port"
  --mlflow-experiment-name "$experiment"
)

if [[ "${SLM_QWEN_DISABLE_LATENCY_CALIBRATION:-0}" == "1" ]]; then
  args+=(--disable-latency-calibration)
fi

if [[ -n "$tinybench_limit" ]]; then
  args+=(--tinybenchmarks-limit "$tinybench_limit")
fi

if [[ -n "$run_until" ]]; then
  args+=(--run-until "$run_until")
fi

if [[ -n "$min_duration_seconds" ]]; then
  args+=(--min-duration-seconds "$min_duration_seconds")
fi

if [[ -n "$optuna_storage_url" ]]; then
  args+=(--optuna-storage-url "$optuna_storage_url")
fi

PYTHONPATH=src python3 "${args[@]}"

echo "Qwen multi-objective report: $root/qwen-multi-objective-report.json"
