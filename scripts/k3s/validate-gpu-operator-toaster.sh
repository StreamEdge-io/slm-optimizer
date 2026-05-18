#!/usr/bin/env bash
set -euo pipefail

node_name="${K3S_TOASTER_NODE:-toaster}"
evidence_dir="${K3S_GPU_OPERATOR_EVIDENCE_DIR:-}"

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
  exec > >(tee "$evidence_dir/gpu-operator-validate.log") 2>&1
fi

run nvidia-smi
run nvidia-smi topo -m
run helm list -n gpu-operator
run helm get values gpu-operator -n gpu-operator
run kubectl get clusterpolicy cluster-policy -o wide
run kubectl get pods -n gpu-operator -o wide
run kubectl get node "$node_name" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}{"\n"}'
run kubectl get pod -n gpu-operator -l app=nvidia-dcgm-exporter -o wide

run kubectl delete pod gpu-operator-cuda-sample --ignore-not-found --wait=true
run kubectl apply -f infra/k3s/gpu-operator/cuda-sample-pod.yaml
run kubectl wait --for=condition=PodScheduled pod/gpu-operator-cuda-sample --timeout=120s
run kubectl wait --for=jsonpath='{.status.phase}'=Succeeded pod/gpu-operator-cuda-sample --timeout=180s
run kubectl logs pod/gpu-operator-cuda-sample
run kubectl get pod gpu-operator-cuda-sample -o wide
