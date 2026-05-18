# GPU Operator toaster validation notes

Validation for issue #46 was performed on `toaster` after the k3s baseline was installed.

## Host GPU inventory

`nvidia-smi` reported driver `580.126.20`, CUDA `13.0`, one NVIDIA GeForce GT 1030, and two NVIDIA TITAN RTX GPUs.

## NVLink topology

`nvidia-smi topo -m` reported:

```text
GPU0  X    PIX  NODE
GPU1  PIX  X    NV2
GPU2  NODE NV2  X
```

The two TITAN RTX cards are connected by `NV2`. The GT 1030 is PCIe-connected and is not part of the NVLink pair.

## GPU Operator install

GPU Operator was installed with Helm release `gpu-operator` in namespace `gpu-operator` using `infra/k3s/gpu-operator/values.yaml`.

Important values:

- `driver.enabled=false`
- `toolkit.enabled=false`
- `operator.runtimeClass=nvidia`
- `mig.strategy=none`
- `migManager.enabled=false`
- `dcgmExporter.enabled=true`

`ClusterPolicy` reached `ready`. GPU Operator component pods were running, with validator pods completed. `nvidia-dcgm-exporter` was present in the `gpu-operator` namespace.

## Device plugin and CUDA sample

The operator-owned device plugin exposed `nvidia.com/gpu: 3` on the `toaster` node. The CUDA sample pod in `infra/k3s/gpu-operator/cuda-sample-pod.yaml` completed successfully with `runtimeClassName: nvidia` and printed `nvidia-smi` output from a TITAN RTX.
