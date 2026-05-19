# Kubeflow Pipelines toaster validation notes

Validation for issue #67 is performed by `scripts/k3s/validate-kfp-toaster.sh`.

## Deployment

KFP is installed from the official standalone kustomize manifests pinned to version `2.15.0`.

The install creates KFP resources in namespace `kubeflow`, including:

- `deployment/ml-pipeline`
- `deployment/ml-pipeline-ui`
- `deployment/mysql`
- `deployment/seaweedfs`

The checked-in dev overlay adds `service/seaweedfs` port `9000 -> 8333` so KFP component artifact uploads can use the `seaweedfs.kubeflow:9000` endpoint recorded by the KFP driver.

## Persistence

The dev deployment includes persistent metadata and artifact backing services:

- MySQL stores pipeline and run metadata.
- SeaweedFS stores KFP artifacts and is exposed through S3-compatible `minio-service:9000` and `seaweedfs:9000` service paths.
- PVC status is captured by the validation script with `kubectl get pvc -n kubeflow`.

## Pipeline Validation

The validation script compiles a KFP v2 hello-world pipeline with SDK `kfp==2.15.0`, submits it to `ml-pipeline.kubeflow.svc.cluster.local:8888`, waits for the run to reach `SUCCEEDED`, and captures the run ID. The pipeline is submitted as an ordinary KFP run; Katib pipeline-as-trial integration is not used. Optuna remains the primary Pareto-search driver and calls the optimization DAG as a Python callable.

The issue 67 validation run captured:

```text
RUN_ID=8db0cee2-d413-4298-8dc6-71ddbb90607d
WORKFLOW=issue-67-hello-world-r7k9h
WORKFLOW_STATE=Succeeded
```

## Restart Validation

The validation script restarts `deployment/ml-pipeline`, waits for rollout, and verifies the captured run ID still resolves with state `SUCCEEDED`.

The issue 67 restart validation verified:

```text
VERIFIED_RUN_ID=8db0cee2-d413-4298-8dc6-71ddbb90607d
VERIFIED_STATE=SUCCEEDED
```

## Access

The KFP UI is validated through:

```text
http://127.0.0.1:18080
```

The validation log is available on toaster at:

```text
/tmp/slm-optimizer-kfp-evidence-67/kfp-validate.log
```

## Kueue Compatibility

KFP component pods run in namespace `kubeflow` with the `pipeline-runner` service account. GPU stages can submit generated Kubernetes Jobs or Training Operator jobs into Kueue-compatible namespaces and apply the queue label:

```text
kueue.x-k8s.io/queue-name=kfp-training
```

The KFP deployment itself does not use Katib pipeline-as-trial behavior. Optuna submits trials and receives `(benchmark_score, latency_p95)` objective values from the Python callable path.
