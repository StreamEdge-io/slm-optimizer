# GPU Operator toaster validation runbook

This runbook validates the toaster GPU topology and installs NVIDIA GPU Operator on the k3s cluster.

## Host topology

Capture the host inventory and topology before changing the cluster:

```bash
nvidia-smi
nvidia-smi topo -m
```

Expected topology on toaster:

- GPU0: NVIDIA GeForce GT 1030
- GPU1: NVIDIA TITAN RTX
- GPU2: NVIDIA TITAN RTX
- GPU1 and GPU2 report `NV2`, confirming a bonded two-link NVLink connection between the TITAN RTX cards

## Install GPU Operator

The k3s install already configures the NVIDIA container runtime on the host. Install GPU Operator without driver or toolkit management:

```bash
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
helm repo update nvidia
helm upgrade --install gpu-operator nvidia/gpu-operator \
  --namespace gpu-operator \
  --create-namespace \
  --values infra/k3s/gpu-operator/values.yaml \
  --wait \
  --timeout 10m
```

The committed values disable `driver.enabled` and `toolkit.enabled`, set `operator.runtimeClass=nvidia`, disable MIG for the non-MIG Titan RTX path, and keep DCGM Exporter enabled.

## Validate readiness

Run the checked-in validation script:

```bash
K3S_GPU_OPERATOR_EVIDENCE_DIR=/tmp/slm-optimizer-gpu-operator-evidence \
  scripts/k3s/validate-gpu-operator-toaster.sh
```

Expected results:

- `ClusterPolicy` reports `ready`
- GPU Operator pods in `gpu-operator` are `Running` or validator pods are `Completed`
- `nvidia.com/gpu` allocatable on `toaster` returns `3`
- `nvidia-dcgm-exporter` pod is present in `gpu-operator`
- `gpu-operator-cuda-sample` completes and prints `nvidia-smi`

Clean up the CUDA sample after validation:

```bash
kubectl delete -f infra/k3s/gpu-operator/cuda-sample-pod.yaml --ignore-not-found
```
