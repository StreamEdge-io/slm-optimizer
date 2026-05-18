# Node exporter dashboard toaster validation notes

Validation for issue #49 was performed on toaster after kube-prometheus-stack was installed.

## Provisioning

The committed dashboard ConfigMap in `infra/k3s/monitoring/grafana-node-exporter-dashboard.yaml` uses the Grafana sidecar label:

```yaml
grafana_dashboard: "1"
```

This provisions dashboard `Toaster Node Exporter Baseline`, a focused dashboard 1860 equivalent for the k3s POC node.

## Metrics validation

The validation script confirmed:

- node-exporter DaemonSet, service, and endpoint exist in namespace `monitoring`
- Prometheus active targets include node-exporter with `UP` health
- Prometheus queries return series for CPU, memory, disk I/O, filesystem, and network metrics

## Restart validation

The validation script restarts the Grafana deployment and waits for rollout completion. The dashboard is then queried again through the Grafana API to confirm sidecar provisioning survives pod restart.

## Dashboard use

Use `Toaster Node Exporter Baseline` for CPU, memory, disk, filesystem, and network pressure. Use the GPU dashboard for DCGM GPU utilization and framebuffer metrics.
