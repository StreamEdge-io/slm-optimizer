# Loki toaster runbook

This runbook deploys Grafana Loki and Promtail on the toaster k3s cluster for POC log aggregation.

## Install

Install Loki and Promtail with the committed Helm values:

```bash
helm repo add grafana https://grafana.github.io/helm-charts
helm repo update grafana

helm upgrade --install loki grafana/loki \
  --namespace monitoring \
  --version 7.0.0 \
  --values infra/k3s/monitoring/loki-values.yaml \
  --wait \
  --timeout 10m

helm upgrade --install promtail grafana/promtail \
  --namespace monitoring \
  --version 6.15.5 \
  --values infra/k3s/monitoring/promtail-values.yaml \
  --wait \
  --timeout 10m

kubectl apply -f infra/k3s/monitoring/grafana-loki-datasource.yaml
```

## Retention

The POC retention policy is seven days:

```yaml
limits_config:
  retention_period: 168h
compactor:
  retention_enabled: true
```

Loki uses filesystem storage on the k3s `local-path` storage class for this POC. EKS migration work should revisit storage and log retention for CloudWatch Logs or object-backed Loki.

## Validate

Run the checked-in validation script:

```bash
K3S_LOKI_EVIDENCE_DIR=/tmp/slm-optimizer-loki-evidence \
  scripts/k3s/validate-loki-toaster.sh
```

Expected results:

- Loki single-binary StatefulSet is ready
- Promtail DaemonSet is ready on the toaster node
- Grafana datasource `Loki` exists
- GPU Operator, monitoring stack, and test workload logs are queryable with `namespace`, `pod`, and `container` labels
- A Prometheus metric sample timestamp and Loki log timestamp are close enough to correlate during incident review
