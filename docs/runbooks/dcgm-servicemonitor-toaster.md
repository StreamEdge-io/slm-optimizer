# DCGM Exporter ServiceMonitor toaster runbook

This runbook validates that Prometheus scrapes NVIDIA DCGM Exporter metrics on toaster.

## Install

Apply the ServiceMonitor and Grafana dashboard:

```bash
kubectl apply -f infra/k3s/monitoring/dcgm-exporter-servicemonitor.yaml
kubectl apply -f infra/k3s/monitoring/grafana-dcgm-dashboard.yaml
```

The ServiceMonitor must carry the Prometheus selector label:

```yaml
release: kube-prometheus-stack
```

It selects the GPU Operator DCGM Exporter service in namespace `gpu-operator`:

```yaml
selector:
  matchLabels:
    app: nvidia-dcgm-exporter
```

## Validate

Run the checked-in validation script:

```bash
K3S_DCGM_EVIDENCE_DIR=/tmp/slm-optimizer-dcgm-evidence \
  scripts/k3s/validate-dcgm-servicemonitor-toaster.sh
```

Expected results:

- DCGM Exporter service has endpoint `9400`
- `/metrics` includes `DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, `DCGM_FI_DEV_GPU_TEMP`, and `DCGM_FI_DEV_POWER_USAGE`
- Prometheus `serviceMonitorSelector.matchLabels.release` is `kube-prometheus-stack`
- Prometheus target for DCGM Exporter is `up`
- Prometheus queries for utilization, framebuffer, temperature, and power return series
- Grafana discovers dashboard `Toaster DCGM GPU Metrics`, whose panels render utilization, framebuffer, temperature, and wattage by `namespace`/`pod` label
