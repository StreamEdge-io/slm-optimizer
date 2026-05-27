# KD Progress And Health Dashboard

Issue #249 provisions a Grafana dashboard for KD process progress and health during toaster smoke and soak runs.

## Dashboard

Manifest:

```bash
infra/k3s/monitoring/grafana-kd-dashboard.yaml
```

Dashboard UID:

```text
kd-progress-health
```

The dashboard uses toaster's existing observability sources:

- Loki for KD metric payloads and runtime events from `slm-training`
- Prometheus for Kubernetes, Kueue, and DCGM GPU metrics
- MLflow link for run drilldown when port-forwarded locally

## Panels

The dashboard covers:

- KD progress across synthetic/linear and true teacher-student modes
- p95 KD stage, epoch, and iteration duration metrics
- KD loss health and quality gap metrics
- synthetic epoch totals and example counts
- true teacher-student iteration totals, tokens processed, and CUDA memory
- GPU utilization and framebuffer memory during KD
- pod phase, job duration, and queue admission state
- KD failures and runtime events

The KD panels now read both current Qwen KD telemetry events (`event=qwen_kd_telemetry`) and legacy `kd.*` logs so the same dashboard supports synthetic and true teacher-student runs.

Duration panels use the p95 metrics emitted by the KD runtime.

## Apply

```bash
kubectl apply -f infra/k3s/monitoring/grafana-kd-dashboard.yaml
```

The ConfigMap is labeled `grafana_dashboard=1`, which is loaded by the kube-prometheus-stack Grafana sidecar in namespace `monitoring`.

## Validate

```bash
scripts/k3s/validate-kd-dashboard-toaster.sh
```

The validation script:

- applies the dashboard ConfigMap
- port-forwards Prometheus, Grafana, and Loki
- confirms the dashboard loads by UID
- queries DCGM GPU utilization and framebuffer memory
- queries pod phase and Kueue admission metrics
- queries Loki for KD progress, p95 duration, loss, quality, token, CUDA memory, and failure signals from both the eventized Qwen telemetry path and the legacy `kd.*` schema.

To capture evidence under `/tmp`:

```bash
K3S_KD_DASHBOARD_EVIDENCE_DIR=/tmp/slm-optimizer-issue-249-dashboard \
  scripts/k3s/validate-kd-dashboard-toaster.sh
```

During a live KD run, the Loki panels update from validation reports and JSON log payloads while Prometheus/DCGM panels show pod, queue, and GPU resource activity.
