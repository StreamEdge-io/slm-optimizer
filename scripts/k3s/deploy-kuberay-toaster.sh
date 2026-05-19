#!/usr/bin/env bash
set -euo pipefail

namespace="${K3S_KUBERAY_NAMESPACE:-ray-system}"
chart_version="${K3S_KUBERAY_CHART_VERSION:-1.2.2}"

if [[ -z "${KUBECONFIG:-}" && -f "$HOME/.kube/config" ]]; then
  export KUBECONFIG="$HOME/.kube/config"
fi

run() {
  echo
  echo "+ $*"
  "$@"
}

run helm repo add kuberay https://ray-project.github.io/kuberay-helm/
run helm repo update
run helm upgrade --install kuberay-operator kuberay/kuberay-operator \
  --namespace "$namespace" \
  --create-namespace \
  --version "$chart_version"
run kubectl rollout status deployment -n "$namespace" kuberay-operator --timeout=300s
run kubectl get crd rayclusters.ray.io rayjobs.ray.io rayservices.ray.io
