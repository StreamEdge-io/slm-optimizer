# MLflow stack toaster runbook

This runbook deploys PostgreSQL, MinIO, MLflow, and Optuna Dashboard foundations on toaster.

## Install

Deploy the stack with generated Kubernetes credentials:

```bash
scripts/k3s/deploy-mlflow-stack-toaster.sh
```

The script creates `Secret/mlflow-stack-secrets` in the `mlflow` namespace when it is missing. The generated values are not printed or written to the repository.

To rotate credentials on the toaster dev stack, recreate the namespace, PVCs, and stack:

```bash
scripts/k3s/deploy-mlflow-stack-toaster.sh --reset
```

Wait for the stack:

```bash
kubectl rollout status statefulset -n mlflow postgresql --timeout=300s
kubectl rollout status statefulset -n mlflow minio --timeout=300s
kubectl wait -n mlflow --for=condition=complete job/minio-create-buckets --timeout=300s
kubectl rollout status deployment -n mlflow mlflow --timeout=600s
kubectl rollout status deployment -n mlflow optuna-dashboard --timeout=600s
```

## Services

- PostgreSQL stores MLflow metadata and the shared Optuna study database.
- MinIO stores S3-compatible artifact buckets `mlflow-artifacts` and `kfp-artifacts`.
- MLflow uses PostgreSQL as its backend store and MinIO as its default artifact root.
- Optuna Dashboard is prepared against the shared PostgreSQL `optuna` database.

## Credentials

Runtime credentials are stored in Kubernetes `Secret/mlflow-stack-secrets` with these keys:

- `postgres-password`
- `mlflow-db-password`
- `optuna-db-password`
- `minio-access-key-id`
- `minio-secret-access-key`

Do not decode or copy these values into committed files, PR text, issue comments, or evidence logs.

## Local Access

Forward MLflow locally:

```bash
kubectl -n mlflow port-forward svc/mlflow 15000:5000
```

Then open:

```text
http://127.0.0.1:15000
```

## Validate

Run the checked-in validation script:

```bash
K3S_MLFLOW_EVIDENCE_DIR=/tmp/slm-optimizer-mlflow-evidence \
  scripts/k3s/validate-mlflow-stack-toaster.sh
```

The script creates an MLflow run, logs params, metrics, and a sample artifact, restarts PostgreSQL, MinIO, and MLflow, and then retrieves the artifact by run ID.
