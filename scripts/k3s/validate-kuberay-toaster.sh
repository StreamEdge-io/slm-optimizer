#!/usr/bin/env bash
set -euo pipefail

operator_namespace="${K3S_KUBERAY_NAMESPACE:-ray-system}"
cluster_namespace="${K3S_RAY_CLUSTER_NAMESPACE:-slm-training}"
cluster_name="${K3S_RAY_CLUSTER_NAME:-slm-ray-smoke}"
manifest="${K3S_RAY_CLUSTER_MANIFEST:-infra/k3s/orchestrator/raycluster-gpu-smoke.yaml}"
evidence_dir="${K3S_RAY_EVIDENCE_DIR:-}"

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
fi

run() {
  echo
  echo "+ $*"
  "$@"
}

wait_for_dashboard() {
  local url="$1"
  for _ in $(seq 1 60); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}

if [[ -n "$evidence_dir" ]]; then
  mkdir -p "$evidence_dir"
  exec > >(tee "$evidence_dir/kuberay-validate.log") 2>&1
fi

run kubectl get namespace "$operator_namespace" "$cluster_namespace"
run kubectl get crd rayclusters.ray.io rayjobs.ray.io rayservices.ray.io
run kubectl rollout status deployment -n "$operator_namespace" kuberay-operator --timeout=300s
run kubectl apply -f "$manifest"
run kubectl wait -n "$cluster_namespace" --for=jsonpath='{.status.state}'=ready "raycluster/$cluster_name" --timeout=900s
run kubectl get raycluster -n "$cluster_namespace" "$cluster_name" -o wide
run kubectl get pods -n "$cluster_namespace" -l ray.io/cluster="$cluster_name" -o wide

head_pod="$(kubectl get pods -n "$cluster_namespace" -l "ray.io/cluster=$cluster_name,ray.io/node-type=head" -o jsonpath='{.items[0].metadata.name}')"
worker_pod="$(kubectl get pods -n "$cluster_namespace" -l "ray.io/cluster=$cluster_name,ray.io/node-type=worker" -o jsonpath='{.items[0].metadata.name}')"

run kubectl exec -n "$cluster_namespace" "$head_pod" -- ray status
run kubectl exec -n "$cluster_namespace" "$head_pod" -- python -c '
import json
import ray

ray.init(address="auto")
resources = ray.cluster_resources()
print("RAY_CLUSTER_RESOURCES=" + json.dumps(resources, sort_keys=True), flush=True)
if resources.get("GPU", 0) < 1:
    raise SystemExit("Ray cluster did not expose GPU resources")

@ray.remote(num_gpus=1)
def gpu_task():
    import os
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "node_ip": ray.util.get_node_ip_address(),
    }

result = ray.get(gpu_task.remote())
print("RAY_GPU_TASK=" + json.dumps(result, sort_keys=True), flush=True)
if not result["cuda_visible_devices"]:
    raise SystemExit("Ray GPU task did not receive CUDA_VISIBLE_DEVICES")
'

run kubectl logs -n "$cluster_namespace" "$worker_pod" --tail=120

dashboard_log="$(mktemp)"
kubectl -n "$cluster_namespace" port-forward "pod/$head_pod" 18265:8265 >"$dashboard_log" 2>&1 &
dashboard_pid="$!"
trap 'kill "$dashboard_pid" >/dev/null 2>&1 || true; rm -f "$dashboard_log"' EXIT
wait_for_dashboard "http://127.0.0.1:18265" || {
  cat "$dashboard_log" >&2 || true
  exit 1
}
echo "Ray dashboard reachable at http://127.0.0.1:18265"
