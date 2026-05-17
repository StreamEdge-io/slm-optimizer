#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
config_src="$repo_root/infra/k3s/toaster/config.yaml"
config_dst="/etc/rancher/k3s/config.yaml"

if [[ ! -f "$config_src" ]]; then
  echo "missing k3s config: $config_src" >&2
  exit 1
fi

sudo -v
sudo install -d -m 0755 /etc/rancher/k3s
sudo install -m 0644 "$config_src" "$config_dst"

curl -sfL https://get.k3s.io -o /tmp/install-k3s.sh
sudo INSTALL_K3S_CHANNEL="${INSTALL_K3S_CHANNEL:-stable}" \
  sh /tmp/install-k3s.sh server --config "$config_dst"

sudo install -d -m 0755 /usr/local/bin
if ! command -v kubectl >/dev/null 2>&1; then
  sudo ln -s /usr/local/bin/k3s /usr/local/bin/kubectl
fi

if ! command -v helm >/dev/null 2>&1; then
  curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 \
    -o /tmp/get-helm-3.sh
  chmod 700 /tmp/get-helm-3.sh
  /tmp/get-helm-3.sh
fi

install -d -m 0700 "$HOME/.kube"
sudo install -m 0600 /etc/rancher/k3s/k3s.yaml "$HOME/.kube/config"
sudo chown "$(id -u):$(id -g)" "$HOME/.kube/config"

export KUBECONFIG="$HOME/.kube/config"
kubectl apply -f "$repo_root/infra/k3s/toaster/nvidia-runtimeclass.yaml"
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin 2>/dev/null || true
helm repo update
helm upgrade --install nvidia-device-plugin nvdp/nvidia-device-plugin \
  --namespace nvidia-device-plugin \
  --create-namespace \
  --set runtimeClassName=nvidia
kubectl -n nvidia-device-plugin rollout status daemonset/nvidia-device-plugin --timeout=180s
kubectl get nodes -o wide
kubectl get storageclass local-path
kubectl get runtimeclass nvidia
kubectl get node toaster -o jsonpath='{.status.allocatable.nvidia\.com/gpu}{"\n"}'
