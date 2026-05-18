# kube-prometheus-stack toaster validation notes

Validation for issue #47 was performed on the toaster k3s cluster.

## Helm release

The `kube-prometheus-stack` release was installed in the `monitoring` namespace using `infra/k3s/monitoring/kube-prometheus-stack-values.yaml`.

Important values:

- `grafana.defaultDashboardsEnabled=true`
- `grafana.service.type=ClusterIP`
- `alertmanager.config.receivers[0].name=null`
- `prometheus.prometheusSpec.serviceMonitorSelectorNilUsesHelmValues=true`
- `kubeEtcd.enabled=false`
- `kubeControllerManager.enabled=false`
- `kubeScheduler.enabled=false`

## Runtime validation

The validation script confirmed:

- Grafana Deployment rolled out successfully
- kube-state-metrics Deployment rolled out successfully
- prometheus-node-exporter DaemonSet rolled out successfully
- Prometheus StatefulSet rolled out successfully
- Alertmanager StatefulSet rolled out successfully
- Grafana service exists in `monitoring`
- Prometheus active targets include Kubernetes, node-exporter, and kube-state-metrics jobs, queried through a temporary local port-forward and summarized by the validation script

## ServiceMonitor selector

Prometheus is installed with the Helm release label selector. Future ServiceMonitors must include:

```yaml
release: kube-prometheus-stack
```

This label is required for later DCGM Exporter ServiceMonitor integration.
