# k3s toaster installation runbook

This runbook installs a single-node k3s cluster on the local `toaster` development machine and prepares it for NVIDIA GPU workloads.

## Scope

- Host: `toaster`
- Kubernetes distribution: k3s server, single node
- GPU path: NVIDIA container runtime plus Kubernetes device plugin or GPU Operator
- Default storage: k3s `local-path` storage class
- Developer access: local admin kubeconfig copied from the host

## Prerequisites

Run these checks on `toaster` before installing k3s:

```bash
scripts/k3s/toaster-preflight.sh
```

`nvidia-smi` must show the Titan RTX and driver version. `nvidia-container-cli info` must return GPU metadata; install or repair `nvidia-container-toolkit` before continuing if it fails.

## Install k3s

Use the checked-in installer from the repository root:

```bash
scripts/k3s/install-k3s-kubectl-helm-toaster.sh
```

The script copies the checked-in config, installs k3s, creates a `kubectl` symlink when needed, installs Helm when needed, creates `~/.kube/config` for the invoking user, applies the NVIDIA RuntimeClass, installs the NVIDIA device plugin, and prints the first cluster status checks.

To run the underlying install steps manually, copy the checked-in config into the k3s config directory:

```bash
sudo install -d -m 0755 /etc/rancher/k3s
sudo install -m 0644 infra/k3s/toaster/config.yaml /etc/rancher/k3s/config.yaml
```

Install k3s with the config file:

```bash
curl -sfL https://get.k3s.io | \
  INSTALL_K3S_CHANNEL=stable \
  sh -s - server --config /etc/rancher/k3s/config.yaml
```

The config labels the node with `nvidia.com/gpu.present=true`, writes a group-readable kubeconfig, and leaves the default `local-path` storage provisioner enabled.

## Configure NVIDIA runtime

k3s detects the NVIDIA runtime when `nvidia-container-runtime` is present on the host. Confirm that the runtime appears in the generated containerd config:

```bash
sudo grep -n "nvidia" /var/lib/rancher/k3s/agent/etc/containerd/config.toml
```

Apply the runtime class used by GPU smoke pods:

```bash
kubectl apply -f infra/k3s/toaster/nvidia-runtimeclass.yaml
kubectl get runtimeclass nvidia
```

Install either the NVIDIA GPU Operator or the NVIDIA device plugin. For the lightweight POC path, install the device plugin with the version pinned by the platform operator:

```bash
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm repo update
helm upgrade --install nvidia-device-plugin nvdp/nvidia-device-plugin \
  --namespace nvidia-device-plugin \
  --create-namespace \
  --set runtimeClassName=nvidia
```

After the plugin starts, the node must advertise `nvidia.com/gpu`:

```bash
kubectl get node toaster -o jsonpath='{.status.allocatable.nvidia\.com/gpu}{"\n"}'
```

## Validate cluster readiness

Confirm the node is ready and labeled:

```bash
kubectl get nodes
kubectl get node toaster --show-labels | grep 'nvidia.com/gpu.present=true'
```

Confirm the default storage class:

```bash
kubectl get storageclass
kubectl get storageclass local-path
```

Run the checked-in smoke tests:

```bash
scripts/k3s/toaster-validate.sh
```

To capture review evidence for the issue acceptance criteria, run:

```bash
mkdir -p /tmp/slm-optimizer-k3s-toaster-evidence
K3S_TOASTER_EVIDENCE_DIR=/tmp/slm-optimizer-k3s-toaster-evidence \
  scripts/k3s/toaster-validate.sh
```

Use [k3s toaster acceptance evidence](k3s-toaster-acceptance.md) to map the generated output to each acceptance criterion.

Expected results:

- `kubectl get nodes` shows `toaster` as `Ready`
- `local-path` exists and can bind the smoke PVC
- `cpu-smoke`, `local-storage-smoke`, and `gpu-smoke` complete successfully
- `gpu-smoke` prints `nvidia-smi` output

Clean up smoke resources after validation:

```bash
kubectl delete -f infra/k3s/smoke/gpu-job.yaml --ignore-not-found
kubectl delete -f infra/k3s/smoke/local-storage-job.yaml --ignore-not-found
kubectl delete -f infra/k3s/smoke/cpu-job.yaml --ignore-not-found
```

## Developer kubeconfig

Create a local developer admin kubeconfig with host-local paths:

```bash
sudo install -m 0600 /etc/rancher/k3s/k3s.yaml /tmp/toaster-kubeconfig.yaml
sudo chown "$USER":"$USER" /tmp/toaster-kubeconfig.yaml
sed -i 's#https://127.0.0.1:6443#https://toaster:6443#' /tmp/toaster-kubeconfig.yaml
```

This copy is not sanitized for sharing. k3s kubeconfig files can contain embedded `client-certificate-data`, `client-key-data`, or bearer tokens that grant cluster access. Do not commit kubeconfig files, paste them into tickets, or send them to other users.

Store the active local copy outside the repository and export it only in the shell that needs cluster access:

```bash
export KUBECONFIG=/path/to/toaster-kubeconfig.yaml
kubectl get nodes
```

If another developer needs access, create a separate least-privilege ServiceAccount and RBAC binding, then generate a kubeconfig for that identity. Do not copy `/etc/rancher/k3s/k3s.yaml` as a shareable credential.

## Reboot and recovery

k3s installs a systemd service and should start automatically on reboot:

```bash
systemctl is-enabled k3s
systemctl is-active k3s
```

After reboot, validate the node, storage class, runtime class, and GPU allocatable resource:

```bash
kubectl get nodes
kubectl get storageclass local-path
kubectl get runtimeclass nvidia
kubectl get node toaster -o jsonpath='{.status.allocatable.nvidia\.com/gpu}{"\n"}'
```

If the service does not recover:

```bash
sudo systemctl status k3s --no-pager
sudo journalctl -u k3s -n 200 --no-pager
sudo systemctl restart k3s
```

If GPU resources disappear after reboot, verify the host driver first with `nvidia-smi`, then restart the device plugin:

```bash
kubectl -n nvidia-device-plugin rollout restart daemonset/nvidia-device-plugin
kubectl -n nvidia-device-plugin rollout status daemonset/nvidia-device-plugin
```
