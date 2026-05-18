# Kueue toaster runbook

This runbook deploys Kueue on toaster and configures GPU queues for SLM Optimizer POC jobs.

## Install

Install Kueue from the official Helm chart:

```bash
helm upgrade --install kueue oci://registry.k8s.io/kueue/charts/kueue \
  --namespace kueue-system \
  --create-namespace \
  --version 0.17.2 \
  --values infra/k3s/orchestrator/kueue-values.yaml \
  --wait \
  --timeout 10m
```

Apply the queue configuration:

```bash
kubectl apply -f infra/k3s/orchestrator/kueue-queues.yaml
```

## Queues

The POC defines one ResourceFlavor for the toaster GPU node and two ClusterQueues:

- `slm-training`: 2 GPU quota for training and distillation workloads.
- `slm-eval-gpu`: 1 GPU quota for evaluation and short benchmark workloads.

LocalQueues are created in the expected orchestration namespaces:

- `kubeflow/kfp-training`
- `optuna/optuna-training`
- `slm-training/training`
- `slm-eval/eval-gpu`

## Validate

Run the checked-in validation script:

```bash
K3S_KUEUE_EVIDENCE_DIR=/tmp/slm-optimizer-kueue-evidence \
  scripts/k3s/validate-kueue-toaster.sh
```

The script creates one admitted GPU Job and one second GPU Job that remains suspended while the `slm-eval-gpu` 1-GPU quota is exhausted.

## Grafana Follow-Up

Kueue exposes Prometheus metrics when `enablePrometheus` is set in the Helm values. A future Grafana dashboard should track pending workloads, admitted workloads, quota usage, and admission latency for `slm-training` and `slm-eval-gpu`.
