# Loki toaster validation notes

Validation for issue #50 was performed on toaster after kube-prometheus-stack and GPU Operator were installed.

## Deployment

Loki is deployed in namespace `monitoring` with Helm chart `grafana/loki` version `7.0.0` and app version `3.6.7`.

The committed values use single-binary mode for the one-node k3s POC:

```yaml
deploymentMode: SingleBinary
singleBinary:
  replicas: 1
```

Promtail is deployed with Helm chart `grafana/promtail` version `6.15.5` and app version `2.9.3`. The committed values include a privileged init container that raises inotify limits before Promtail starts; this is required on toaster to avoid file target startup failures while watching Kubernetes pod log files.

## Retention

The committed POC retention is seven days:

```yaml
retention_period: 168h
retention_enabled: true
```

## Log validation

The validation script confirms:

- Promtail DaemonSet is ready on the k3s node
- Loki gateway is ready
- Grafana datasource `Loki` is visible through the Grafana API
- Loki queries return streams for GPU Operator logs, kube-prometheus-stack logs, and a generated test workload
- Loki streams include `namespace`, `pod`, and `container` labels

Observed validation results:

- GPU Operator logs streams: 3
- kube-prometheus-stack logs streams: 2
- test workload logs streams: 4
- Grafana datasource: `Loki` with type `loki`

## Correlation validation

The validation script queries Prometheus for `up{job="node-exporter"}` and compares that sample timestamp with the generated test workload log timestamp. The timestamps must be within five minutes to validate practical metric/log correlation in Grafana Explore.

Observed timestamp delta: 24.1 seconds.
