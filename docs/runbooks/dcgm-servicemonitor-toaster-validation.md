# DCGM Exporter ServiceMonitor toaster validation notes

Validation for issue #48 was performed on toaster after GPU Operator and kube-prometheus-stack were installed.

## Label match

Prometheus uses this ServiceMonitor selector:

```yaml
release: kube-prometheus-stack
```

The committed ServiceMonitor in `infra/k3s/monitoring/dcgm-exporter-servicemonitor.yaml` uses that exact label and selects the GPU Operator service:

```yaml
namespaceSelector:
  matchNames:
    - gpu-operator
selector:
  matchLabels:
    app: nvidia-dcgm-exporter
```

## Metrics validation

The validation script confirmed:

- DCGM Exporter service exists in namespace `gpu-operator`
- DCGM Exporter endpoint exposes port `9400`
- `/metrics` contains `DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, `DCGM_FI_DEV_GPU_TEMP`, and `DCGM_FI_DEV_POWER_USAGE`
- Prometheus target for DCGM Exporter is `up`
- Prometheus instant queries for utilization, framebuffer, temperature, and power return series with pod labels

## Grafana validation

The committed Grafana dashboard ConfigMap is labeled for the kube-prometheus-stack sidecar and was discovered through the Grafana API as dashboard `Toaster DCGM GPU Metrics`. The panel legends use `namespace` and `pod` labels to expose pod-level GPU utilization, framebuffer, temperature, and wattage series.
