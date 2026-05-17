#!/usr/bin/env bash
set -euo pipefail

monitoring_namespace="${K3S_MONITORING_NAMESPACE:-monitoring}"
release="${K3S_MONITORING_RELEASE:-kube-prometheus-stack}"
dashboard_uid="${K3S_NODE_EXPORTER_DASHBOARD_UID:-toaster-node-exporter}"
evidence_dir="${K3S_NODE_EXPORTER_EVIDENCE_DIR:-}"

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
  exec > >(tee "$evidence_dir/node-exporter-dashboard-validate.log") 2>&1
fi

run kubectl get daemonset -n "$monitoring_namespace" "$release"-prometheus-node-exporter -o wide
run kubectl get service -n "$monitoring_namespace" "$release"-prometheus-node-exporter -o yaml
run kubectl get endpoints -n "$monitoring_namespace" "$release"-prometheus-node-exporter -o wide
run kubectl get configmap -n "$monitoring_namespace" grafana-dashboard-node-exporter -o yaml

prometheus_log="$(mktemp)"
targets_json="$(mktemp)"
cpu_query="$(mktemp)"
memory_query="$(mktemp)"
disk_query="$(mktemp)"
filesystem_query="$(mktemp)"
network_query="$(mktemp)"
grafana_log="$(mktemp)"
grafana_json="$(mktemp)"
grafana_after_restart_json="$(mktemp)"
grafana_health="$(mktemp)"

kubectl -n "$monitoring_namespace" port-forward svc/"$release"-prometheus 19090:9090 \
  >"$prometheus_log" 2>&1 &
prometheus_pid="$!"

trap 'kill "$prometheus_pid" >/dev/null 2>&1 || true; rm -f "$prometheus_log" "$targets_json" "$cpu_query" "$memory_query" "$disk_query" "$filesystem_query" "$network_query" "$grafana_log" "$grafana_json" "$grafana_after_restart_json" "$grafana_health"' EXIT

wait_for_ready "http://127.0.0.1:19090/-/ready" "$prometheus_log" "Prometheus readiness"

run curl -fsS -o "$targets_json" "http://127.0.0.1:19090/api/v1/targets?state=active"
run python3 - "$targets_json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    targets = json.load(handle)["data"]["activeTargets"]

node_targets = [
    target for target in targets
    if "node-exporter" in target["labels"].get("job", "").lower()
]

print("node-exporter Prometheus targets:")
for target in node_targets:
    print(f"- {target['labels'].get('job')} {target.get('health')} {target.get('scrapeUrl')}")

if not node_targets or not all(target.get("health") == "up" for target in node_targets):
    raise SystemExit("node-exporter target missing or not up")
PY

run curl -fsS -G -o "$cpu_query" \
  --data-urlencode 'query=100 - (avg by (instance) (rate(node_cpu_seconds_total{mode="idle"}[5m])) * 100)' \
  "http://127.0.0.1:19090/api/v1/query"
run curl -fsS -G -o "$memory_query" \
  --data-urlencode 'query=(1 - (node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes)) * 100' \
  "http://127.0.0.1:19090/api/v1/query"
run curl -fsS -G -o "$disk_query" \
  --data-urlencode 'query=rate(node_disk_read_bytes_total[5m]) or rate(node_disk_written_bytes_total[5m])' \
  "http://127.0.0.1:19090/api/v1/query"
run curl -fsS -G -o "$filesystem_query" \
  --data-urlencode 'query=(1 - (node_filesystem_avail_bytes{fstype!~"tmpfs|overlay|squashfs",mountpoint!~"/run($|/.*)|/var/lib/kubelet/pods($|/.*)"} / node_filesystem_size_bytes{fstype!~"tmpfs|overlay|squashfs",mountpoint!~"/run($|/.*)|/var/lib/kubelet/pods($|/.*)"})) * 100' \
  "http://127.0.0.1:19090/api/v1/query"
run curl -fsS -G -o "$network_query" \
  --data-urlencode 'query=rate(node_network_receive_bytes_total{device!="lo"}[5m]) or rate(node_network_transmit_bytes_total{device!="lo"}[5m])' \
  "http://127.0.0.1:19090/api/v1/query"
run python3 - "$cpu_query" "$memory_query" "$disk_query" "$filesystem_query" "$network_query" <<'PY'
import json
import sys

metrics = [
    "CPU utilization",
    "memory utilization",
    "disk I/O",
    "filesystem utilization",
    "network throughput",
]

for path, metric in zip(sys.argv[1:], metrics):
    with open(path, encoding="utf-8") as handle:
        result = json.load(handle)["data"]["result"]
    print(f"{metric} series: {len(result)}")
    if not result:
        raise SystemExit(f"{metric} query returned no series")
PY

grafana_password="$(
  kubectl -n "$monitoring_namespace" get secret "$release"-grafana \
    -o jsonpath='{.data.admin-password}' | base64 -d
)"

kubectl -n "$monitoring_namespace" port-forward svc/"$release"-grafana 13000:80 \
  >"$grafana_log" 2>&1 &
grafana_pid="$!"
trap 'kill "$prometheus_pid" "$grafana_pid" >/dev/null 2>&1 || true; rm -f "$prometheus_log" "$targets_json" "$cpu_query" "$memory_query" "$disk_query" "$filesystem_query" "$network_query" "$grafana_log" "$grafana_json" "$grafana_after_restart_json" "$grafana_health"' EXIT

wait_for_url "http://127.0.0.1:13000/api/health" "$grafana_health" "$grafana_log" "Grafana readiness"

echo
echo "+ curl -fsS -u admin:******** -o $grafana_json http://127.0.0.1:13000/api/search?query=Toaster%20Node%20Exporter%20Baseline"
curl -fsS -u "admin:$grafana_password" \
  -o "$grafana_json" \
  "http://127.0.0.1:13000/api/search?query=Toaster%20Node%20Exporter%20Baseline"
run python3 - "$grafana_json" "$dashboard_uid" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    dashboards = json.load(handle)

uid = sys.argv[2]
matches = [dashboard for dashboard in dashboards if dashboard.get("uid") == uid]
print(f"Grafana dashboard matches before restart: {len(matches)}")
if not matches:
    raise SystemExit("Grafana node-exporter dashboard was not discovered")
PY

run kubectl rollout restart deployment -n "$monitoring_namespace" "$release"-grafana
run kubectl rollout status deployment -n "$monitoring_namespace" "$release"-grafana --timeout=180s

kill "$grafana_pid" >/dev/null 2>&1 || true
wait "$grafana_pid" >/dev/null 2>&1 || true
kubectl -n "$monitoring_namespace" port-forward svc/"$release"-grafana 13000:80 \
  >"$grafana_log" 2>&1 &
grafana_pid="$!"

wait_for_url "http://127.0.0.1:13000/api/health" "$grafana_health" "$grafana_log" "Grafana readiness after restart"

echo
echo "+ curl -fsS -u admin:******** -o $grafana_after_restart_json http://127.0.0.1:13000/api/search?query=Toaster%20Node%20Exporter%20Baseline"
curl -fsS -u "admin:$grafana_password" \
  -o "$grafana_after_restart_json" \
  "http://127.0.0.1:13000/api/search?query=Toaster%20Node%20Exporter%20Baseline"
run python3 - "$grafana_after_restart_json" "$dashboard_uid" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    dashboards = json.load(handle)

uid = sys.argv[2]
matches = [dashboard for dashboard in dashboards if dashboard.get("uid") == uid]
print(f"Grafana dashboard matches after restart: {len(matches)}")
if not matches:
    raise SystemExit("Grafana node-exporter dashboard did not survive restart")
PY
