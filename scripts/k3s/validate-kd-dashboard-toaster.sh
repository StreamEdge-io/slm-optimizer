#!/usr/bin/env bash
set -euo pipefail

monitoring_namespace="${K3S_MONITORING_NAMESPACE:-monitoring}"
dashboard_manifest="${K3S_KD_DASHBOARD_MANIFEST:-infra/k3s/monitoring/grafana-kd-dashboard.yaml}"
evidence_dir="${K3S_KD_DASHBOARD_EVIDENCE_DIR:-}"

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

loki_query() {
  local query="$1"
  curl -fsS --get "http://127.0.0.1:13100/loki/api/v1/query_range" --data-urlencode "query=$query" --data-urlencode "limit=10"
}

write_evidence() {
  local filename="$1"
  if [[ -n "$evidence_dir" ]]; then
    tee "$evidence_dir/$filename"
  else
    cat
  fi
}

if [[ -n "$evidence_dir" ]]; then
  mkdir -p "$evidence_dir"
  exec > >(tee "$evidence_dir/kd-dashboard-validate.log") 2>&1
fi

run kubectl get namespace "$monitoring_namespace"
run kubectl get deploy -n "$monitoring_namespace" kube-prometheus-stack-grafana
run kubectl get svc -n "$monitoring_namespace" kube-prometheus-stack-prometheus kube-prometheus-stack-grafana loki-gateway
run kubectl apply -f "$dashboard_manifest"

prom_log="$(mktemp)"
grafana_log="$(mktemp)"
loki_log="$(mktemp)"
kubectl -n "$monitoring_namespace" port-forward svc/kube-prometheus-stack-prometheus 19090:9090 >"$prom_log" 2>&1 &
prom_pid="$!"
kubectl -n "$monitoring_namespace" port-forward svc/kube-prometheus-stack-grafana 13000:80 >"$grafana_log" 2>&1 &
grafana_pid="$!"
kubectl -n "$monitoring_namespace" port-forward svc/loki-gateway 13100:80 >"$loki_log" 2>&1 &
loki_pid="$!"
trap 'kill "$prom_pid" "$grafana_pid" "$loki_pid" >/dev/null 2>&1 || true; rm -f "$prom_log" "$grafana_log" "$loki_log"' EXIT

wait_for_url "http://127.0.0.1:19090/-/ready" "Prometheus"
wait_for_url "http://127.0.0.1:13000/api/health" "Grafana"
wait_for_url "http://127.0.0.1:13100/loki/api/v1/status/buildinfo" "Loki"

echo "Prometheus DCGM GPU utilization query:"
prom_query "DCGM_FI_DEV_GPU_UTIL" | write_evidence "prometheus-dcgm-gpu-util.json"

echo "Prometheus DCGM framebuffer query:"
prom_query "DCGM_FI_DEV_FB_USED" | write_evidence "prometheus-dcgm-fb-used.json"

echo "Prometheus pod phase query:"
prom_query "sum by (phase) (kube_pod_status_phase{namespace=\"slm-training\"})" | write_evidence "prometheus-pod-phase.json"

echo "Prometheus Kueue query:"
prom_query "kueue_admitted_workloads" | write_evidence "prometheus-kueue-admitted.json"

echo "Loki KD progress query (qwen telemetry):"
loki_query '{namespace="slm-training"} |= "\"event\": \"qwen_kd_telemetry\"" |= "kd.progress.percent"' | write_evidence "loki-kd-progress-qwen-telemetry.json"

echo "Loki KD progress query (legacy):"
loki_query '{namespace="slm-training"} |~ "kd\\.progress\\.percent|kd\\.epoch\\.completed|kd\\.iteration\\.completed"' | write_evidence "loki-kd-progress-legacy.json"

echo "Loki KD duration query (qwen telemetry):"
loki_query '{namespace="slm-training"} |= "\"event\": \"qwen_kd_telemetry\"" |= "kd.stage.duration_seconds_p95"' | write_evidence "loki-kd-duration-p95-qwen-telemetry.json"

echo "Loki KD duration query (legacy):"
loki_query '{namespace="slm-training"} |~ "kd\\.stage\\.duration_seconds_p95|kd\\.epoch\\.duration_seconds_p95|kd\\.iteration\\.duration_seconds_p95"' | write_evidence "loki-kd-duration-p95-legacy.json"

echo "Loki KD loss and quality query (qwen telemetry):"
loki_query '{namespace="slm-training"} |= "\"event\": \"qwen_kd_telemetry\"" |= "kd.loss.initial"' | write_evidence "loki-kd-loss-quality-qwen-telemetry.json"

echo "Loki KD loss and quality query (legacy):"
loki_query '{namespace="slm-training"} |~ "kd\\.loss\\.delta|kd\\.quality\\.gap|kd_proxy_loss|accuracy_delta|kd\\.loss\\.initial|kd\\.loss\\.final|kd\\.quality\\.final|kd\\.quality\\.target"' | write_evidence "loki-kd-loss-quality-legacy.json"

echo "Loki KD runtime health query:"
loki_query '{namespace="slm-training"} |~ "kd\\.tokens\\.processed|kd\\.cuda\\.memory_allocated_mb\\.final|hf_runtime_unavailable|cuda_unavailable|no_trainable_kd_proxy_parameters|Traceback|ERROR"' | write_evidence "loki-kd-runtime-health.json"

grafana_user="$(kubectl -n "$monitoring_namespace" get secret kube-prometheus-stack-grafana -o jsonpath='{.data.admin-user}' | base64 -d)"
grafana_password="$(kubectl -n "$monitoring_namespace" get secret kube-prometheus-stack-grafana -o jsonpath='{.data.admin-password}' | base64 -d)"
dashboard_json=""
for _ in $(seq 1 60); do
  dashboard_json="$(curl -fsS -u "$grafana_user:$grafana_password" "http://127.0.0.1:13000/api/dashboards/uid/kd-progress-health" || true)"
  if printf '%s' "$dashboard_json" | grep -q '"uid":"kd-progress-health"'; then
    break
  fi
  sleep 2
done

if ! printf '%s' "$dashboard_json" | grep -q '"uid":"kd-progress-health"'; then
  echo "Grafana did not load dashboard kd-progress-health" >&2
  echo "--- grafana port-forward log ---" >&2
  cat "$grafana_log" >&2 || true
  exit 1
fi

echo "$dashboard_json" | write_evidence "grafana-kd-dashboard.json" >/dev/null
echo "Grafana dashboard loaded: kd-progress-health"
