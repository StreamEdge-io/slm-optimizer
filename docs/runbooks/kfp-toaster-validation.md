# Kubeflow Pipelines toaster validation notes

Validation for issue #53 is performed by `scripts/k3s/validate-kfp-toaster.sh`.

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

The validation script compiles a KFP v2 hello-world pipeline with SDK `kfp==2.15.0`, submits it to `ml-pipeline.kubeflow.svc.cluster.local:8888`, waits for the run to reach `SUCCEEDED`, and captures the run ID.

The latest validation run captured:

```text
RUN_ID=e434c6c9-b78a-4254-a4ce-fbdfdb7e48c1
WORKFLOW=issue-53-hello-world-nccz6
WORKFLOW_STATE=Succeeded
```

## Restart Validation

The validation script restarts `deployment/ml-pipeline`, waits for rollout, and verifies the captured run ID still resolves with state `SUCCEEDED`.

The latest validation run verified:

```text
VERIFIED_RUN_ID=e434c6c9-b78a-4254-a4ce-fbdfdb7e48c1
VERIFIED_STATE=SUCCEEDED
```

## Access

The KFP UI is validated through:

```text
http://127.0.0.1:18080
```

The validation log is available on toaster at:

```text
/tmp/slm-optimizer-kfp-evidence-53/kfp-validate.log
```
