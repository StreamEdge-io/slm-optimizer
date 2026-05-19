# Pod startup latency dashboard runbook

This dashboard tracks pod startup latency on toaster for the k3s POC. Use it when optimizer jobs appear to leave the GPU idle, KFP components start slowly, images pull slowly, or readiness probes delay trial throughput.

## Install

Apply the recording rules and Grafana dashboard:

```bash
kubectl apply -f infra/k3s/observability/pod-startup-latency-rules.yaml
kubectl apply -f infra/k3s/observability/pod-startup-latency-dashboard.yaml
```

The Grafana dashboard ConfigMap is labeled `grafana_dashboard=1`, which is loaded by the kube-prometheus-stack Grafana sidecar in namespace `monitoring`.

## Access

Forward Grafana locally:

```bash
kubectl -n monitoring port-forward svc/kube-prometheus-stack-grafana 13000:80
```

Open the dashboard:

```text
http://127.0.0.1:13000/d/slm-pod-startup-latency/pod-startup-latency
```

## How To Read It

Use `Created To Scheduled` as the queue, scheduling, or admission proxy. This includes pending time before Kubernetes assigns a node, which is where Kueue wait time usually appears for pod-backed workloads.

Use `Scheduled To Ready` and `Container Ready After Scheduling` for container readiness time. These panels isolate image pull, container start, init, and readiness probe delays after the scheduler has assigned a node.

The namespace filter is scoped to platform and optimizer namespaces: `kubeflow`, `monitoring`, `slm-training`, `slm-eval`, and `slm-registry` where data is available.

## Validate

Run the checked-in validation script:

```bash
K3S_STARTUP_LATENCY_EVIDENCE_DIR=/tmp/slm-optimizer-startup-latency-evidence \
  scripts/k3s/validate-pod-startup-latency-dashboard.sh
```

The script applies the rule and dashboard manifests, runs a synthetic Deployment in `slm-training` with a delayed readiness probe, confirms Prometheus records the scheduled-to-ready metrics, confirms Grafana loads the dashboard by UID, then removes the synthetic Deployment.

Latest toaster validation captured:

```text
workload=pod-startup-latency-synthetic
pod=pod-startup-latency-synthetic-5db8b7b4c7-rdllm
slm:pod_scheduled_to_ready_seconds=22
slm:pod_created_to_scheduled_seconds=0
slm:container_scheduled_to_ready_seconds=22
dashboard_uid=slm-pod-startup-latency
```

The validation log is available on toaster at:

```text
/tmp/slm-optimizer-startup-latency-evidence/pod-startup-latency-validate.log
```
