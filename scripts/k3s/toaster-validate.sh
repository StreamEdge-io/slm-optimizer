#!/usr/bin/env bash
set -euo pipefail

node_name="${K3S_TOASTER_NODE:-toaster}"
evidence_dir="${K3S_TOASTER_EVIDENCE_DIR:-}"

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
  exec > >(tee "$evidence_dir/toaster-validate.log") 2>&1
fi

run kubectl delete -f infra/k3s/smoke/gpu-job.yaml --ignore-not-found --wait=true
run kubectl delete -f infra/k3s/smoke/local-storage-job.yaml --ignore-not-found --wait=true
run kubectl delete -f infra/k3s/smoke/cpu-job.yaml --ignore-not-found --wait=true

run kubectl get nodes -o wide
run kubectl get node "$node_name" --show-labels
run kubectl get storageclass local-path
run kubectl get runtimeclass nvidia
run kubectl get node "$node_name" -o jsonpath='{.status.allocatable.nvidia\.com/gpu}{"\n"}'

run kubectl apply -f infra/k3s/smoke/cpu-job.yaml
run kubectl wait --for=condition=complete job/cpu-smoke --timeout=90s
run kubectl logs job/cpu-smoke

run kubectl apply -f infra/k3s/smoke/local-storage-job.yaml
run kubectl wait --for=condition=complete job/local-storage-smoke --timeout=120s
run kubectl logs job/local-storage-smoke

run kubectl apply -f infra/k3s/smoke/gpu-job.yaml
run kubectl wait --for=condition=complete job/gpu-smoke --timeout=180s
run kubectl logs job/gpu-smoke

run systemctl is-enabled k3s
run systemctl is-active k3s

if [[ -n "$evidence_dir" ]]; then
  run kubectl get node "$node_name" -o yaml
  run kubectl get pods --all-namespaces -o wide
  run kubectl get pv,pvc --all-namespaces
fi
