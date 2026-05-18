# Kueue toaster validation notes

Validation for issue #51 was performed on toaster after GPU Operator was installed.

## Deployment

Kueue is installed in namespace `kueue-system` using the official Helm chart:

```text
oci://registry.k8s.io/kueue/charts/kueue
version: 0.17.2
appVersion: v0.17.2
```

## Queue configuration

The committed manifests define:

- ResourceFlavor `toaster-gpu` for node `toaster`
- ClusterQueue `slm-training` with `nvidia.com/gpu: 2`
- ClusterQueue `slm-eval-gpu` with `nvidia.com/gpu: 1`
- LocalQueues for Kubeflow, Optuna, training, and evaluation namespaces

## Validation

The validation script verifies controller rollout, inspects the ResourceFlavor and ClusterQueues, submits a 1-GPU evaluation Job through Kueue, and confirms the Job is admitted by Kueue and scheduled to the GPU node.

It then submits a second 1-GPU evaluation Job while the first one is still holding the only `slm-eval-gpu` quota. The second Job must remain suspended, validating pending behavior under exhausted quota.

Observed validation results:

- Kueue controller deployment rolled out successfully in `kueue-system`.
- Active evaluation Job was admitted by Kueue and scheduled on node `toaster`.
- Active evaluation Job ran `nvidia-smi` against an NVIDIA TITAN RTX GPU.
- Pending evaluation Job remained `spec.suspend: true`.
- ClusterQueue `slm-eval-gpu` showed `admittedWorkloads: 1`, `pendingWorkloads: 1`, and `nvidia.com/gpu` usage of `1`.

## Dashboard follow-up

Kueue metrics are enabled through Helm values. The Grafana follow-up should add queue panels for pending workloads, admitted workloads, quota usage, and admission latency.
