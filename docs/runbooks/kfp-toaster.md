# Kubeflow Pipelines toaster runbook

This runbook deploys Kubeflow Pipelines v2 standalone on toaster.

## Install

The install follows the official standalone KFP kustomize workflow pinned to KFP `2.15.0`:

```bash
kubectl apply -k infra/k3s/orchestrator/kfp/cluster-scoped
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
kubectl apply -k infra/k3s/orchestrator/kfp/env-dev
```

The `env-dev` overlay preserves the upstream dev deployment and adds a `seaweedfs` service port on `9000` that targets the SeaweedFS S3 API on `8333`. KFP run metadata records the artifact endpoint as `seaweedfs.kubeflow:9000`, so this patch keeps SDK-submitted pipeline components aligned with the selected dev artifact store.

The same toaster overlay scales `Deployment/proxy-agent` in namespace `kubeflow` to `0` replicas. The inverse proxy agent is intended for cloud-managed proxy flows and attempts to resolve `metadata.google.internal`; on local toaster k3s that metadata service does not exist, so leaving the agent enabled creates a persistent failing pod without helping local KFP access.

Wait for the core services:

```bash
kubectl rollout status deployment -n kubeflow ml-pipeline --timeout=600s
kubectl rollout status deployment -n kubeflow ml-pipeline-ui --timeout=600s
kubectl rollout status deployment -n kubeflow mysql --timeout=600s
kubectl rollout status deployment -n kubeflow seaweedfs --timeout=600s
kubectl rollout status deployment -n kubeflow workflow-controller --timeout=600s
```

Verify the toaster-specific inverse proxy override:

```bash
kubectl -n kubeflow get deploy proxy-agent
kubectl -n kubeflow get deploy proxy-agent -o jsonpath='{.spec.replicas}{"\n"}'
kubectl -n kubeflow get pods -l app=proxy-agent
```

Expected result: `Deployment/proxy-agent` reports `0/0` ready replicas, the JSONPath command prints `0`, and no `proxy-agent` pods are present or crash-looping. The validation script waits up to `K3S_KFP_PROXY_AGENT_WAIT_SECONDS` seconds, default `120`, for any existing proxy-agent pods to finish terminating before failing the check.

## Local Access

Forward the KFP UI:

```bash
kubectl -n kubeflow port-forward svc/ml-pipeline-ui 18080:80
```

Then open:

```text
http://127.0.0.1:18080
```

## Validate

Run the checked-in validation script:

```bash
K3S_KFP_EVIDENCE_DIR=/tmp/slm-optimizer-kfp-evidence \
  scripts/k3s/validate-kfp-toaster.sh
```

The script compiles a KFP v2 hello-world pipeline with the KFP SDK, submits it through the in-cluster API, waits for it to succeed, restarts the KFP API deployment, and verifies that the run state is still available.

## Queue Access

The validation submitter uses the `pipeline-runner` service account in namespace `kubeflow`. Later GPU pipeline components can target the existing Kueue LocalQueue `kubeflow/kfp-training` by setting the `kueue.x-k8s.io/queue-name` label on generated Jobs.

KFP is used as the orchestration layer only. The primary Pareto search path remains Optuna NSGA-II calling the optimization DAG as a Python objective; Katib pipeline-as-trial integration is intentionally not used.
