#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_MONITORING_NAMESPACE:-monitoring}"
release="${K3S_MONITORING_RELEASE:-kube-prometheus-stack}"
evidence_dir="${K3S_MONITORING_EVIDENCE_DIR:-}"

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
fi

run() {
  echo
  echo "+ $*"
  "$@"
}

if [[ -n "$evidence_dir" ]]; then
  mkdir -p "$evidence_dir"
  exec > >(tee "$evidence_dir/kube-prometheus-stack-validate.log") 2>&1
fi

run helm list -n "$namespace"
run helm get values "$release" -n "$namespace"
run kubectl get pods -n "$namespace" -o wide
run kubectl rollout status deployment/"$release"-grafana -n "$namespace" --timeout=180s
run kubectl rollout status deployment/"$release"-kube-state-metrics -n "$namespace" --timeout=180s
run kubectl rollout status daemonset/"$release"-prometheus-node-exporter -n "$namespace" --timeout=180s
run kubectl rollout status statefulset/prometheus-"$release"-prometheus -n "$namespace" --timeout=180s
run kubectl rollout status statefulset/alertmanager-"$release"-alertmanager -n "$namespace" --timeout=180s
run kubectl get service -n "$namespace" "$release"-grafana
run kubectl get prometheus -n "$namespace" "$release"-prometheus -o yaml
run kubectl get servicemonitor -n "$namespace" -l release="$release"

port_forward_log="$(mktemp)"
targets_json="$(mktemp)"
kubectl -n "$namespace" port-forward svc/"$release"-prometheus 19090:9090 \
  >"$port_forward_log" 2>&1 &
port_forward_pid="$!"
trap 'kill "$port_forward_pid" >/dev/null 2>&1 || true; rm -f "$port_forward_log" "$targets_json"' EXIT

for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:19090/-/ready" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

run curl -fsS -o "$targets_json" "http://127.0.0.1:19090/api/v1/targets?state=active"
run python3 - "$targets_json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)

targets = payload["data"]["activeTargets"]
up_jobs = sorted({
    target["labels"].get("job", "")
    for target in targets
    if target.get("health") == "up"
})

print("Active up Prometheus jobs:")
for job in up_jobs:
    print(f"- {job}")

required = {
    "kubernetes API": lambda job: "apiserver" in job or job == "kubernetes",
    "node-exporter": lambda job: "node-exporter" in job,
    "kube-state-metrics": lambda job: "kube-state-metrics" in job,
}

missing = [
    name
    for name, predicate in required.items()
    if not any(predicate(job) for job in up_jobs)
]

if missing:
    raise SystemExit(f"Missing required up targets: {', '.join(missing)}")
PY
