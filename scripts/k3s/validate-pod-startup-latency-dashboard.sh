#!/usr/bin/env bash
set -euo pipefail

monitoring_namespace="${K3S_MONITORING_NAMESPACE:-monitoring}"
synthetic_namespace="${K3S_SYNTHETIC_NAMESPACE:-slm-training}"
synthetic_name="${K3S_SYNTHETIC_NAME:-pod-startup-latency-synthetic}"
evidence_dir="${K3S_STARTUP_LATENCY_EVIDENCE_DIR:-}"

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

if [[ -n "$evidence_dir" ]]; then
  mkdir -p "$evidence_dir"
  exec > >(tee "$evidence_dir/pod-startup-latency-validate.log") 2>&1
fi

run kubectl get namespace "$monitoring_namespace"
run kubectl get namespace "$synthetic_namespace"
run kubectl get crd prometheusrules.monitoring.coreos.com
run kubectl get deploy -n "$monitoring_namespace" kube-prometheus-stack-grafana kube-prometheus-stack-kube-state-metrics
run kubectl get prometheus -n "$monitoring_namespace"

run kubectl apply -f infra/k3s/observability/pod-startup-latency-rules.yaml
run kubectl apply -f infra/k3s/observability/pod-startup-latency-dashboard.yaml

run kubectl -n "$synthetic_namespace" delete deployment "$synthetic_name" --ignore-not-found=true
cat <<EOF | kubectl apply -f -
apiVersion: apps/v1
kind: Deployment
metadata:
  name: $synthetic_name
  namespace: $synthetic_namespace
  labels:
    app.kubernetes.io/name: $synthetic_name
spec:
  replicas: 1
  selector:
    matchLabels:
      app.kubernetes.io/name: $synthetic_name
  template:
    metadata:
      labels:
        app.kubernetes.io/name: $synthetic_name
    spec:
      containers:
        - name: synthetic
          image: busybox:1.36
          command:
            - sh
            - -c
            - sleep 20; touch /tmp/ready; sleep 300
          readinessProbe:
            exec:
              command:
                - cat
                - /tmp/ready
            periodSeconds: 2
            failureThreshold: 30
EOF

run kubectl -n "$synthetic_namespace" rollout status "deployment/$synthetic_name" --timeout=180s
synthetic_pod="$(kubectl -n "$synthetic_namespace" get pod -l "app.kubernetes.io/name=$synthetic_name" -o jsonpath='{.items[0].metadata.name}')"
echo "Synthetic pod: $synthetic_pod"

prom_log="$(mktemp)"
grafana_log="$(mktemp)"
kubectl -n "$monitoring_namespace" port-forward svc/kube-prometheus-stack-prometheus 19090:9090 >"$prom_log" 2>&1 &
prom_pid="$!"
kubectl -n "$monitoring_namespace" port-forward svc/kube-prometheus-stack-grafana 13000:80 >"$grafana_log" 2>&1 &
grafana_pid="$!"
trap 'kill "$prom_pid" "$grafana_pid" >/dev/null 2>&1 || true; rm -f "$prom_log" "$grafana_log"' EXIT

wait_for_url "http://127.0.0.1:19090/-/ready" "Prometheus"
wait_for_url "http://127.0.0.1:13000/api/health" "Grafana"

latency_json=""
for _ in $(seq 1 90); do
  latency_json="$(prom_query "slm:pod_scheduled_to_ready_seconds{namespace=\"$synthetic_namespace\", workload=\"$synthetic_name\"}")"
  if printf '%s' "$latency_json" | grep -q '"result":\[{'; then
    break
  fi
  sleep 5
done

echo "$latency_json"
if ! printf '%s' "$latency_json" | grep -q '"result":\[{'; then
  echo "Synthetic workload latency did not appear in Prometheus" >&2
  exit 1
fi

pending_json="$(prom_query "slm:pod_created_to_scheduled_seconds{namespace=\"$synthetic_namespace\", workload=\"$synthetic_name\"}")"
echo "$pending_json"
container_json="$(prom_query "slm:container_scheduled_to_ready_seconds{namespace=\"$synthetic_namespace\", workload=\"$synthetic_name\"}")"
echo "$container_json"

grafana_user="$(kubectl -n "$monitoring_namespace" get secret kube-prometheus-stack-grafana -o jsonpath='{.data.admin-user}' | base64 -d)"
grafana_password="$(kubectl -n "$monitoring_namespace" get secret kube-prometheus-stack-grafana -o jsonpath='{.data.admin-password}' | base64 -d)"
dashboard_json=""
for _ in $(seq 1 60); do
  dashboard_json="$(curl -fsS -u "$grafana_user:$grafana_password" "http://127.0.0.1:13000/api/dashboards/uid/slm-pod-startup-latency" || true)"
  if printf '%s' "$dashboard_json" | grep -q '"uid":"slm-pod-startup-latency"'; then
    break
  fi
  sleep 2
done

if ! printf '%s' "$dashboard_json" | grep -q '"uid":"slm-pod-startup-latency"'; then
  echo "Grafana did not load dashboard slm-pod-startup-latency" >&2
  echo "--- grafana port-forward log ---" >&2
  cat "$grafana_log" >&2 || true
  exit 1
fi

echo "Grafana dashboard loaded: slm-pod-startup-latency"
echo "Prometheus captured scheduled-to-ready latency for $synthetic_pod"

run kubectl -n "$synthetic_namespace" delete deployment "$synthetic_name" --ignore-not-found=true
