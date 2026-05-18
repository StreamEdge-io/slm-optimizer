# Node exporter dashboard toaster runbook

This runbook provisions a baseline Grafana dashboard for non-GPU k3s node health on toaster. It is a documented equivalent to Grafana dashboard 1860, scoped to the metrics needed for this POC.

## Install

Apply the dashboard ConfigMap:

```bash
kubectl apply -f infra/k3s/monitoring/grafana-node-exporter-dashboard.yaml
```

kube-prometheus-stack Grafana imports dashboards from ConfigMaps labeled:

```yaml
grafana_dashboard: "1"
```

## Validate

Run the checked-in validation script:

```bash
K3S_NODE_EXPORTER_EVIDENCE_DIR=/tmp/slm-optimizer-node-exporter-evidence \
  scripts/k3s/validate-node-exporter-dashboard-toaster.sh
```

Expected results:

- Prometheus has an `UP` node-exporter target
- CPU, memory, disk I/O, filesystem, and network Prometheus queries return series
- Grafana discovers dashboard `Toaster Node Exporter Baseline`
- Grafana still discovers the dashboard after a Grafana deployment restart

## When to Use

Use this dashboard for node-level infrastructure pressure:

- CPU saturation
- memory pressure
- disk throughput
- filesystem capacity
- network throughput

Use the GPU Resource Dashboard for NVIDIA/DCGM signals such as GPU utilization, framebuffer usage, and GPU workload health. The dashboards complement each other: node-exporter explains host resource pressure, while DCGM explains GPU resource pressure.
