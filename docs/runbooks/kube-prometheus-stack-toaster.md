# kube-prometheus-stack toaster runbook

This runbook deploys kube-prometheus-stack on the toaster k3s cluster for the SLM Optimizer POC.

## Install

Install the Prometheus Community Helm chart with the committed k3s values:

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update prometheus-community
helm upgrade --install kube-prometheus-stack prometheus-community/kube-prometheus-stack \
  --namespace monitoring \
  --create-namespace \
  --values infra/k3s/monitoring/kube-prometheus-stack-values.yaml \
  --wait \
  --timeout 10m
```

The values keep Grafana internal, install Alertmanager with a no-op `null` receiver, and explicitly preserve Helm-label ServiceMonitor selection. Future ServiceMonitors, including DCGM Exporter, must include:

```yaml
release: kube-prometheus-stack
```

## Validate

Run the checked-in validation script:

```bash
K3S_MONITORING_EVIDENCE_DIR=/tmp/slm-optimizer-monitoring-evidence \
  scripts/k3s/validate-kube-prometheus-stack-toaster.sh
```

Expected results:

- Prometheus, Grafana, Alertmanager, node-exporter, and kube-state-metrics pods are running
- Prometheus active targets include Kubernetes, node-exporter, and kube-state-metrics jobs
- Grafana service exists in the `monitoring` namespace
- Alertmanager StatefulSet is ready
- `Prometheus.spec.serviceMonitorSelector.matchLabels.release` is `kube-prometheus-stack`

## Grafana access

Grafana is intentionally not exposed through a NodePort or ingress. Use a local port-forward:

```bash
kubectl -n monitoring port-forward svc/kube-prometheus-stack-grafana 3000:80
```

Fetch the admin password from the Helm-created secret:

```bash
kubectl -n monitoring get secret kube-prometheus-stack-grafana \
  -o jsonpath='{.data.admin-password}' | base64 -d && echo
```

Open `http://localhost:3000` and sign in as `admin`. The chart installs default Kubernetes dashboards covering CPU, memory, pods, and nodes.
