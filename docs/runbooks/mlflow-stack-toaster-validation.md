# MLflow stack toaster validation notes

Validation for issue #52 is performed by `scripts/k3s/validate-mlflow-stack-toaster.sh`.

## Persistence

PostgreSQL and MinIO are deployed as StatefulSets using `local-path` PVCs:

- `postgresql-data-postgresql-0`
- `minio-data-minio-0`

PostgreSQL stores MLflow metadata and Optuna study metadata. MinIO stores MLflow and KFP artifacts in these buckets:

- `mlflow-artifacts`
- `kfp-artifacts`

## Credential Handling

Deployment is performed by `scripts/k3s/deploy-mlflow-stack-toaster.sh`, which creates `Secret/mlflow-stack-secrets` with generated values when the secret is missing. The manifest consumes these secret keys and does not commit decoded values:

- `postgres-password`
- `mlflow-db-password`
- `optuna-db-password`
- `minio-access-key-id`
- `minio-secret-access-key`

The toaster dev stack can rotate credentials by recreating the `mlflow` namespace with:

```bash
scripts/k3s/deploy-mlflow-stack-toaster.sh --reset
```

## MLflow Validation

The validation script creates an MLflow run in experiment `issue-52-validation` and logs:

- parameter `issue=52`
- parameter `backend_store=postgresql`
- metric `validation_score=1.0`
- artifact `sample-artifact.txt`

The script captures the run ID and artifact URI from the MLflow client, then downloads `sample-artifact.txt` by run ID to prove artifact resolution through MLflow and MinIO.

## Optimizer Trial Logging

The e2e optimizer runner supports real MLflow tracking when `--mlflow-tracking-uri` is provided. The toaster helper script `scripts/k3s/run-e2e-mlflow-trial-toaster.sh` runs the deterministic optimization trial locally while port-forwarding the in-cluster MLflow and MinIO services.

The run logs optimizer params, metrics, lineage tags, `validation-report.json`, and the exported model artifact when export dependencies are installed. Runtime MinIO credentials are read from `Secret/mlflow-stack-secrets` and are not printed.

The logged schema is intentionally limited to the issue 4.4 integration surface. Issue 4.5 expands this into the full v5 schema for pruning variables, KD variables, vLLM TTFT/ITL/TPS metrics, model lineage, Pareto candidates, finalist lm-eval scores, and model registry versioning.

## Restart Validation

The validation script restarts:

- `statefulset/postgresql`
- `statefulset/minio`
- `deployment/mlflow`

After restart, a second verification Job reads the existing MLflow run metadata and downloads the original artifact by run ID. This verifies that metadata and artifacts survive pod restarts.

## Optuna Dashboard

Optuna Dashboard is deployed in namespace `mlflow` and is configured to read from the shared PostgreSQL `optuna` database.
