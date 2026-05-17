#!/usr/bin/env bash
set -euo pipefail

monitoring_namespace="${K3S_MONITORING_NAMESPACE:-monitoring}"
release="${K3S_MONITORING_RELEASE:-kube-prometheus-stack}"
loki_release="${K3S_LOKI_RELEASE:-loki}"
promtail_release="${K3S_PROMTAIL_RELEASE:-promtail}"
test_namespace="${K3S_LOKI_TEST_NAMESPACE:-default}"
test_pod="${K3S_LOKI_TEST_POD:-loki-test-workload}"
evidence_dir="${K3S_LOKI_EVIDENCE_DIR:-}"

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

  for _ in $(seq 1 45); do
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

query_loki() {
  local query="$1"
  local output_file="$2"

  curl -fsS -G -o "$output_file" \
    --data-urlencode "query=$query" \
    --data-urlencode "limit=20" \
    "http://127.0.0.1:13100/loki/api/v1/query_range"
}

assert_loki_streams() {
  local path="$1"
  local description="$2"

  python3 - "$path" "$description" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)

result = payload["data"]["result"]
print(f"{sys.argv[2]} streams: {len(result)}")
if not result:
    raise SystemExit(f"{sys.argv[2]} query returned no streams")

required = {"namespace", "pod", "container"}
for stream in result:
    labels = stream.get("stream", {})
    missing = required - labels.keys()
    if missing:
        raise SystemExit(f"{sys.argv[2]} stream missing labels: {sorted(missing)}")
PY
}

if [[ -n "$evidence_dir" ]]; then
  mkdir -p "$evidence_dir"
  exec > >(tee "$evidence_dir/loki-validate.log") 2>&1
fi

run kubectl get statefulset -n "$monitoring_namespace" "$loki_release" -o wide
run kubectl get daemonset -n "$monitoring_namespace" "$promtail_release" -o wide
run kubectl get service -n "$monitoring_namespace" "$loki_release"-gateway -o yaml
run kubectl get configmap -n "$monitoring_namespace" grafana-datasource-loki -o yaml
run kubectl rollout status statefulset -n "$monitoring_namespace" "$loki_release" --timeout=180s
run kubectl rollout status daemonset -n "$monitoring_namespace" "$promtail_release" --timeout=180s

run kubectl delete pod -n "$test_namespace" "$test_pod" --ignore-not-found=true
run kubectl run "$test_pod" \
  -n "$test_namespace" \
  --image=busybox:1.36 \
  --restart=Never \
  --command -- sh -c 'echo slm-optimizer-loki-test; sleep 5'
run kubectl wait -n "$test_namespace" --for=condition=Ready "pod/$test_pod" --timeout=60s
run kubectl logs -n "$test_namespace" "$test_pod"

loki_log="$(mktemp)"
prometheus_log="$(mktemp)"
grafana_log="$(mktemp)"
ready_json="$(mktemp)"
gpu_operator_json="$(mktemp)"
monitoring_json="$(mktemp)"
test_workload_json="$(mktemp)"
prometheus_query_json="$(mktemp)"
grafana_health="$(mktemp)"
grafana_datasource_json="$(mktemp)"

kubectl -n "$monitoring_namespace" port-forward svc/"$loki_release"-gateway 13100:80 \
  >"$loki_log" 2>&1 &
loki_pid="$!"

kubectl -n "$monitoring_namespace" port-forward svc/"$release"-prometheus 19090:9090 \
  >"$prometheus_log" 2>&1 &
prometheus_pid="$!"

kubectl -n "$monitoring_namespace" port-forward svc/"$release"-grafana 13000:80 \
  >"$grafana_log" 2>&1 &
grafana_pid="$!"

trap 'kill "$loki_pid" "$prometheus_pid" "$grafana_pid" >/dev/null 2>&1 || true; rm -f "$loki_log" "$prometheus_log" "$grafana_log" "$ready_json" "$gpu_operator_json" "$monitoring_json" "$test_workload_json" "$prometheus_query_json" "$grafana_health" "$grafana_datasource_json"' EXIT

wait_for_url "http://127.0.0.1:13100/loki/api/v1/status/buildinfo" "$ready_json" "$loki_log" "Loki gateway readiness"
wait_for_ready "http://127.0.0.1:19090/-/ready" "$prometheus_log" "Prometheus readiness"
wait_for_url "http://127.0.0.1:13000/api/health" "$grafana_health" "$grafana_log" "Grafana readiness"

for _ in $(seq 1 45); do
  query_loki "{namespace=\"gpu-operator\"}" "$gpu_operator_json"
  query_loki "{namespace=\"monitoring\", container!=\"promtail\"}" "$monitoring_json"
  query_loki "{namespace=\"$test_namespace\", pod=\"$test_pod\"}" "$test_workload_json"
  if python3 - "$gpu_operator_json" "$monitoring_json" "$test_workload_json" <<'PY'
import json
import sys

for path in sys.argv[1:]:
    with open(path, encoding="utf-8") as handle:
        if not json.load(handle)["data"]["result"]:
            raise SystemExit(1)
PY
  then
    break
  fi
  sleep 2
done

assert_loki_streams "$gpu_operator_json" "GPU Operator logs"
assert_loki_streams "$monitoring_json" "kube-prometheus-stack logs"
assert_loki_streams "$test_workload_json" "test workload logs"

run curl -fsS -G -o "$prometheus_query_json" \
  --data-urlencode 'query=up{job="node-exporter"}' \
  "http://127.0.0.1:19090/api/v1/query"
run python3 - "$prometheus_query_json" "$test_workload_json" <<'PY'
import datetime as dt
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    prom_result = json.load(handle)["data"]["result"]
with open(sys.argv[2], encoding="utf-8") as handle:
    loki_result = json.load(handle)["data"]["result"]

if not prom_result or not loki_result:
    raise SystemExit("cannot compare Prometheus and Loki timestamps")

prom_ts = float(prom_result[0]["value"][0])
loki_ns = max(
    int(value[0])
    for stream in loki_result
    for value in stream.get("values", [])
)
loki_ts = loki_ns / 1_000_000_000
delta = abs(prom_ts - loki_ts)

print(f"Prometheus sample UTC: {dt.datetime.fromtimestamp(prom_ts, dt.timezone.utc).isoformat()}")
print(f"Loki log UTC: {dt.datetime.fromtimestamp(loki_ts, dt.timezone.utc).isoformat()}")
print(f"Timestamp delta seconds: {delta:.1f}")

if delta > 300:
    raise SystemExit("Prometheus and Loki timestamps differ by more than 5 minutes")
PY

grafana_password="$(
  kubectl -n "$monitoring_namespace" get secret "$release"-grafana \
    -o jsonpath='{.data.admin-password}' | base64 -d
)"

echo
echo "+ curl -fsS -u admin:******** -o $grafana_datasource_json http://127.0.0.1:13000/api/datasources/name/Loki"
curl -fsS -u "admin:$grafana_password" \
  -o "$grafana_datasource_json" \
  "http://127.0.0.1:13000/api/datasources/name/Loki"
run python3 - "$grafana_datasource_json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    datasource = json.load(handle)

print(f"Grafana datasource: {datasource.get('name')} type={datasource.get('type')} url={datasource.get('url')}")
if datasource.get("type") != "loki":
    raise SystemExit("Grafana Loki datasource was not discovered")
PY
