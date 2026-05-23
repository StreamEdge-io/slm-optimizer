#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_QWEN_MULTI_OBJECTIVE_NAMESPACE:-slm-training}"
job_name="${K3S_QWEN_MULTI_OBJECTIVE_JOB_NAME:-qwen-multi-objective-width-random-short-soak}"
container_name="${K3S_QWEN_MULTI_OBJECTIVE_CONTAINER:-qwen-multi-objective}"
monitoring_namespace="${K3S_MONITORING_NAMESPACE:-monitoring}"
prometheus_service="${K3S_PROMETHEUS_SERVICE:-kube-prometheus-stack-prometheus}"
evidence_dir="${K3S_QWEN_LIFECYCLE_EVIDENCE_DIR:-/tmp/slm-optimizer-qwen-soak-lifecycle-evidence}"
query_range_seconds="${K3S_QWEN_LIFECYCLE_QUERY_RANGE_SECONDS:-1800}"
query_step_seconds="${K3S_QWEN_LIFECYCLE_QUERY_STEP_SECONDS:-30}"
warmup_samples="${K3S_QWEN_LIFECYCLE_WARMUP_SAMPLES:-2}"
expected_model_load_count_max="${K3S_QWEN_EXPECTED_MODEL_LOAD_COUNT_MAX:-1}"
model_load_regex="${K3S_QWEN_MODEL_LOAD_REGEX:-Loading checkpoint shards|Loading weights|from_pretrained|qwen_load_failed}"
required_target_regex="${K3S_QWEN_REQUIRED_PROM_TARGET_REGEX:-apiserver|kubelet|node-exporter|dcgm|kube-state-metrics}"

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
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

prom_query() {
  local query="$1"
  curl -fsS "http://127.0.0.1:19090/api/v1/query" --data-urlencode "query=$query"
}

prom_query_range() {
  local query="$1"
  local start_epoch="$2"
  local end_epoch="$3"
  curl -fsS "http://127.0.0.1:19090/api/v1/query_range" \
    --data-urlencode "query=$query" \
    --data-urlencode "start=$start_epoch" \
    --data-urlencode "end=$end_epoch" \
    --data-urlencode "step=${query_step_seconds}s"
}

mkdir -p "$evidence_dir"
exec > >(tee "$evidence_dir/qwen-soak-lifecycle-validate.log") 2>&1

run kubectl get job -n "$namespace" "$job_name" -o wide
pod_name="$(
  kubectl get pod -n "$namespace" -l "job-name=$job_name" -o json | python3 - <<'PY'
import json
import sys

payload = json.load(sys.stdin)
succeeded = [
    pod
    for pod in payload.get("items", [])
    if pod.get("status", {}).get("phase") == "Succeeded"
]
if not succeeded:
    raise SystemExit("No succeeded pod found for the completed Job")
succeeded.sort(
    key=lambda pod: (
        pod.get("status", {}).get("startTime", ""),
        pod.get("metadata", {}).get("name", ""),
    )
)
print(succeeded[-1]["metadata"]["name"])
PY
)"
if [[ -z "$pod_name" ]]; then
  echo "No succeeded pod found for job $namespace/$job_name" >&2
  exit 1
fi

echo "Validating lifecycle evidence for pod $namespace/$pod_name"
run kubectl get pod -n "$namespace" "$pod_name" -o wide
kubectl logs -n "$namespace" "$pod_name" -c "$container_name" --tail=-1 > "$evidence_dir/qwen-multi-objective-job.log"

model_load_count="$(grep -E -c "$model_load_regex" "$evidence_dir/qwen-multi-objective-job.log" || true)"
python3 - "$evidence_dir/qwen-model-load-evidence.json" "$model_load_regex" "$model_load_count" "$expected_model_load_count_max" <<'PY'
import json
import sys

path, pattern, count, maximum = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
payload = {
    "schema_version": "qwen-soak-model-load-evidence-v1",
    "model_load_log_regex": pattern,
    "observed_model_load_count": count,
    "expected_model_load_count_max": maximum,
    "passed": count <= maximum,
}
with open(path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True)
    handle.write("\n")
if count > maximum:
    raise SystemExit(
        f"Observed {count} model-load log entries; expected at most {maximum}. "
        "Inspect qwen-multi-objective-job.log for repeated model loads."
    )
PY

prom_log="$(mktemp)"
kubectl -n "$monitoring_namespace" port-forward "svc/$prometheus_service" 19090:9090 >"$prom_log" 2>&1 &
prom_pid="$!"
trap 'kill "$prom_pid" >/dev/null 2>&1 || true; rm -f "$prom_log"' EXIT

wait_for_url "http://127.0.0.1:19090/-/ready" "Prometheus"

end_epoch="$(date -u +%s)"
start_epoch="$((end_epoch - query_range_seconds))"
rss_query="container_memory_rss{namespace=\"$namespace\",pod=\"$pod_name\",container=\"$container_name\"}"
working_set_query="container_memory_working_set_bytes{namespace=\"$namespace\",pod=\"$pod_name\",container=\"$container_name\"}"

prom_query_range "$rss_query" "$start_epoch" "$end_epoch" > "$evidence_dir/prometheus-pod-rss-range.json"
prom_query_range "$working_set_query" "$start_epoch" "$end_epoch" > "$evidence_dir/prometheus-pod-working-set-range.json"
curl -fsS "http://127.0.0.1:19090/api/v1/targets?state=active" > "$evidence_dir/prometheus-active-targets.json"
prom_query "up" > "$evidence_dir/prometheus-up.json"

python3 - "$evidence_dir/prometheus-pod-rss-range.json" "$evidence_dir/qwen-pod-rss-trend.json" "$warmup_samples" <<'PY'
import json
import sys

source, destination, warmup_samples = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(source, encoding="utf-8") as handle:
    payload = json.load(handle)

series = payload.get("data", {}).get("result", [])
if not series:
    raise SystemExit("No container_memory_rss samples found for the Qwen optimizer pod")

values = []
for sample in series[0].get("values", []):
    values.append({"timestamp": float(sample[0]), "rss_bytes": float(sample[1])})

post_warmup = values[warmup_samples:]
if len(post_warmup) < 2:
    raise SystemExit("Not enough RSS samples after warmup to establish a trend")

rss_values = [sample["rss_bytes"] for sample in post_warmup]
first = rss_values[0]
last = rss_values[-1]
trend = {
    "schema_version": "qwen-soak-rss-trend-v1",
    "sample_count": len(values),
    "post_warmup_sample_count": len(post_warmup),
    "warmup_samples_dropped": min(warmup_samples, len(values)),
    "first_post_warmup_rss_bytes": first,
    "last_post_warmup_rss_bytes": last,
    "min_post_warmup_rss_bytes": min(rss_values),
    "max_post_warmup_rss_bytes": max(rss_values),
    "delta_post_warmup_rss_bytes": last - first,
    "samples": post_warmup,
}
with open(destination, "w", encoding="utf-8") as handle:
    json.dump(trend, handle, indent=2, sort_keys=True)
    handle.write("\n")
PY

python3 - "$evidence_dir/prometheus-active-targets.json" "$evidence_dir/qwen-prometheus-scrape-health.json" "$required_target_regex" <<'PY'
import json
import re
import sys

source, destination, required_regex = sys.argv[1], sys.argv[2], sys.argv[3]
pattern = re.compile(required_regex)
with open(source, encoding="utf-8") as handle:
    payload = json.load(handle)

targets = payload.get("data", {}).get("activeTargets", [])
matching = []
down = []
for target in targets:
    labels = target.get("labels", {})
    job = labels.get("job", "")
    scrape_pool = target.get("scrapePool", "")
    if pattern.search(job) or pattern.search(scrape_pool):
        item = {
            "job": job,
            "scrape_pool": scrape_pool,
            "health": target.get("health", ""),
            "scrape_url": target.get("scrapeUrl", ""),
            "last_error": target.get("lastError", ""),
        }
        matching.append(item)
        if item["health"] != "up":
            down.append(item)

result = {
    "schema_version": "qwen-soak-prometheus-scrape-health-v1",
    "required_target_regex": required_regex,
    "matching_target_count": len(matching),
    "down_target_count": len(down),
    "matching_targets": matching,
    "passed": bool(matching) and not down,
}
with open(destination, "w", encoding="utf-8") as handle:
    json.dump(result, handle, indent=2, sort_keys=True)
    handle.write("\n")
if not matching:
    raise SystemExit(f"No active Prometheus targets matched {required_regex!r}")
if down:
    names = ", ".join(f"{item['job']}({item['health']})" for item in down)
    raise SystemExit(f"Required Prometheus targets are not healthy: {names}")
PY

echo "Lifecycle evidence written to $evidence_dir"
