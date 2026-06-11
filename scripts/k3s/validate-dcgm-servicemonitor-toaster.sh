#!/usr/bin/env bash
set -euo pipefail

monitoring_namespace="${K3S_MONITORING_NAMESPACE:-monitoring}"
gpu_namespace="${K3S_GPU_OPERATOR_NAMESPACE:-gpu-operator}"
release="${K3S_MONITORING_RELEASE:-kube-prometheus-stack}"
evidence_dir="${K3S_DCGM_EVIDENCE_DIR:-}"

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
  local output_file="$2"
  local log_file="$3"
  local description="$4"

  for _ in $(seq 1 30); do
    if curl -fsS "$url" -o "$output_file" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done

  echo "Timed out waiting for $description at $url" >&2
  echo "--- port-forward log ---" >&2
  cat "$log_file" >&2 || true
  return 1
}

wait_for_ready() {
  local url="$1"
  local log_file="$2"
  local description="$3"
  local output_file

  output_file="$(mktemp)"
  wait_for_url "$url" "$output_file" "$log_file" "$description"
  rm -f "$output_file"
}

if [[ -n "$evidence_dir" ]]; then
  mkdir -p "$evidence_dir"
  exec > >(tee "$evidence_dir/dcgm-servicemonitor-validate.log") 2>&1
fi

run kubectl get service -n "$gpu_namespace" nvidia-dcgm-exporter -o yaml
run kubectl get endpoints -n "$gpu_namespace" nvidia-dcgm-exporter -o wide
run kubectl get servicemonitor -n "$monitoring_namespace" nvidia-dcgm-exporter -o yaml
run kubectl get prometheus -n "$monitoring_namespace" "$release"-prometheus -o yaml
run kubectl get configmap -n "$monitoring_namespace" grafana-dashboard-dcgm-gpu -o yaml

dcgm_log="$(mktemp)"
prometheus_log="$(mktemp)"
dcgm_metrics="$(mktemp)"
gpu_util_query="$(mktemp)"
fb_used_query="$(mktemp)"
gpu_temp_query="$(mktemp)"
power_usage_query="$(mktemp)"
targets_json="$(mktemp)"
grafana_json="$(mktemp)"

kubectl -n "$gpu_namespace" port-forward svc/nvidia-dcgm-exporter 19400:9400 \
  >"$dcgm_log" 2>&1 &
dcgm_pid="$!"

kubectl -n "$monitoring_namespace" port-forward svc/"$release"-prometheus 19090:9090 \
  >"$prometheus_log" 2>&1 &
prometheus_pid="$!"

trap 'kill "$dcgm_pid" "$prometheus_pid" >/dev/null 2>&1 || true; rm -f "$dcgm_log" "$prometheus_log" "$dcgm_metrics" "$gpu_util_query" "$fb_used_query" "$gpu_temp_query" "$power_usage_query" "$targets_json" "$grafana_json"' EXIT

wait_for_url "http://127.0.0.1:19400/metrics" "$dcgm_metrics" "$dcgm_log" "DCGM Exporter metrics"
run grep -E '^(DCGM_FI_DEV_GPU_UTIL|DCGM_FI_DEV_FB_USED|DCGM_FI_DEV_GPU_TEMP|DCGM_FI_DEV_POWER_USAGE)' "$dcgm_metrics"

wait_for_ready "http://127.0.0.1:19090/-/ready" "$prometheus_log" "Prometheus readiness"

run curl -fsS -o "$targets_json" "http://127.0.0.1:19090/api/v1/targets?state=active"
run python3 - "$targets_json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    targets = json.load(handle)["data"]["activeTargets"]

dcgm_targets = [
    target for target in targets
    if "dcgm" in target["labels"].get("job", "").lower()
]

print("DCGM Prometheus targets:")
for target in dcgm_targets:
    print(f"- {target['labels'].get('job')} {target.get('health')} {target.get('scrapeUrl')}")

if not dcgm_targets or not all(target.get("health") == "up" for target in dcgm_targets):
    raise SystemExit("DCGM target missing or not up")
PY

run curl -fsS -G -o "$gpu_util_query" \
  --data-urlencode "query=DCGM_FI_DEV_GPU_UTIL" \
  "http://127.0.0.1:19090/api/v1/query"
run curl -fsS -G -o "$fb_used_query" \
  --data-urlencode "query=DCGM_FI_DEV_FB_USED" \
  "http://127.0.0.1:19090/api/v1/query"
run curl -fsS -G -o "$gpu_temp_query" \
  --data-urlencode "query=DCGM_FI_DEV_GPU_TEMP" \
  "http://127.0.0.1:19090/api/v1/query"
run curl -fsS -G -o "$power_usage_query" \
  --data-urlencode "query=DCGM_FI_DEV_POWER_USAGE" \
  "http://127.0.0.1:19090/api/v1/query"
run python3 - "$gpu_util_query" "$fb_used_query" "$gpu_temp_query" "$power_usage_query" <<'PY'
import json
import sys

metrics = [
    "DCGM_FI_DEV_GPU_UTIL",
    "DCGM_FI_DEV_FB_USED",
    "DCGM_FI_DEV_GPU_TEMP",
    "DCGM_FI_DEV_POWER_USAGE",
]
for path, metric in zip(sys.argv[1:], metrics):
    with open(path, encoding="utf-8") as handle:
        result = json.load(handle)["data"]["result"]
    print(f"{metric} series: {len(result)}")
    if not result:
        raise SystemExit(f"{metric} query returned no series")
    if not all("pod" in series.get("metric", {}) for series in result):
        raise SystemExit(f"{metric} query returned series without pod labels")
PY

grafana_password="$(
  kubectl -n "$monitoring_namespace" get secret "$release"-grafana \
    -o jsonpath='{.data.admin-password}' | base64 -d
)"

grafana_log="$(mktemp)"
kubectl -n "$monitoring_namespace" port-forward svc/"$release"-grafana 13000:80 \
  >"$grafana_log" 2>&1 &
grafana_pid="$!"
trap 'kill "$dcgm_pid" "$prometheus_pid" "$grafana_pid" >/dev/null 2>&1 || true; rm -f "$dcgm_log" "$prometheus_log" "$grafana_log" "$dcgm_metrics" "$gpu_util_query" "$fb_used_query" "$gpu_temp_query" "$power_usage_query" "$targets_json" "$grafana_json"' EXIT

grafana_health="$(mktemp)"
trap 'kill "$dcgm_pid" "$prometheus_pid" "$grafana_pid" >/dev/null 2>&1 || true; rm -f "$dcgm_log" "$prometheus_log" "$grafana_log" "$dcgm_metrics" "$gpu_util_query" "$fb_used_query" "$gpu_temp_query" "$power_usage_query" "$targets_json" "$grafana_json" "$grafana_health"' EXIT
wait_for_url "http://127.0.0.1:13000/api/health" "$grafana_health" "$grafana_log" "Grafana readiness"

echo
echo "+ curl -fsS -u admin:******** -o $grafana_json http://127.0.0.1:13000/api/search?query=Toaster%20DCGM%20GPU%20Metrics"
curl -fsS -u "admin:$grafana_password" \
  -o "$grafana_json" \
  "http://127.0.0.1:13000/api/search?query=Toaster%20DCGM%20GPU%20Metrics"
run python3 - "$grafana_json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    dashboards = json.load(handle)

matches = [dashboard for dashboard in dashboards if dashboard.get("uid") == "toaster-dcgm-gpu"]
print(f"Grafana dashboard matches: {len(matches)}")
if not matches:
    raise SystemExit("Grafana DCGM dashboard was not discovered")
PY
