# Qwen Optimization Dashboard

Issue #140 provisions a Grafana dashboard for Qwen optimization progress and health during smoke and soak runs.

## Dashboard

Manifest:

```bash
infra/k3s/monitoring/grafana-qwen-optimization-dashboard.yaml
```

Dashboard UID:

```text
qwen-optimization-health
```

The dashboard uses toaster's existing observability sources:

- Prometheus for Kubernetes, Kueue, and DCGM GPU metrics
- Loki for Qwen pipeline logs and JSON metric payloads
- MLflow links and artifact URI log panels where practical

## Panels

The dashboard covers:

- model quality: heldout loss, perplexity, best/current loss regression
- candidate progress: candidate count, pass/fail signals, pipeline stage progress, and the current optimization stage
- candidate performance: latency p95 and throughput
- Qwen KD: mode, device strategy, teacher/student placement, loss progress, duration, teacher-logit transfer p95/count/bytes, CUDA peer access, and KD memory peaks
- resource health: GPU utilization and framebuffer memory
- cluster health: pod phase, job duration, Kueue admission state
- failures: failure modes, tracebacks, CUDA/load errors
- MLflow links and candidate artifact URIs

## Apply

```bash
kubectl apply -f infra/k3s/monitoring/grafana-qwen-optimization-dashboard.yaml
```

## Validate

```bash
scripts/k3s/validate-qwen-optimization-dashboard-toaster.sh
```

The validation script:

- applies the dashboard ConfigMap
- port-forwards Prometheus, Grafana, and Loki
- confirms the dashboard loads by UID
- queries DCGM GPU utilization and framebuffer memory
- queries pod phase and Kueue admission metrics
- queries Loki for Qwen optimization stage logs, including `qwen_optimizer_stage` and `qwen_width_pruning_discovery` JSON events

To capture evidence under `/tmp`:

```bash
K3S_QWEN_DASHBOARD_EVIDENCE_DIR=/tmp/slm-optimizer-issue-140-dashboard \
  scripts/k3s/validate-qwen-optimization-dashboard-toaster.sh
```

During a live smoke or soak run, the Loki panels update from Qwen optimizer logs while the Prometheus/DCGM panels show pod, queue, and GPU resource activity.

## Validation Evidence

For the #140 implementation branch:

- `python3 -m unittest tests/test_qwen_optimization_dashboard.py` passed.
- `bash -n scripts/k3s/validate-qwen-optimization-dashboard-toaster.sh` passed.
- Dashboard JSON parses successfully from the Kubernetes ConfigMap.
- `kubectl apply --dry-run=server -f infra/k3s/monitoring/grafana-qwen-optimization-dashboard.yaml` returned `configmap/grafana-dashboard-qwen-optimization created (server dry run)`.
- Live toaster validation applied the ConfigMap, loaded Grafana dashboard UID `qwen-optimization-health`, queried Loki successfully, and confirmed Prometheus DCGM metrics for the GT 1030 and two TITAN RTX devices.
- The dashboard uses only the existing `prometheus` and `loki` Grafana data source UIDs and includes DCGM, Kubernetes, Kueue, Qwen quality, benchmark, failure, and MLflow/artifact panels.
