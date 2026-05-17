# MLflow stack toaster validation notes

Validation for issue #52 is performed by `scripts/k3s/validate-mlflow-stack-toaster.sh`.

## Persistence

PostgreSQL and MinIO are deployed as StatefulSets using `local-path` PVCs:

- `postgresql-data-postgresql-0`
- `minio-data-minio-0`

PostgreSQL stores MLflow metadata and Optuna study metadata. MinIO stores MLflow and KFP artifacts in these buckets:

- `mlflow-artifacts`
- `kfp-artifacts`

## MLflow Validation

The validation script creates an MLflow run in experiment `issue-52-validation` and logs:

- parameter `issue=52`
- parameter `backend_store=postgresql`
- metric `validation_score=1.0`
- artifact `sample-artifact.txt`

The script captures the run ID and artifact URI from the MLflow client, then downloads `sample-artifact.txt` by run ID to prove artifact resolution through MLflow and MinIO.

Observed validation output:

- MLflow run ID: `0a225495701b4eac989353fabded0c1b`
- Verified artifact content: `issue-52 artifact persisted in minio`
- MLflow UI local path: `http://127.0.0.1:15000`

## Restart Validation

The validation script restarts:

- `statefulset/postgresql`
- `statefulset/minio`
- `deployment/mlflow`

After restart, a second verification Job reads the existing MLflow run metadata and downloads the original artifact by run ID. This verifies that metadata and artifacts survive pod restarts.

Observed restart validation completed after restarting PostgreSQL, MinIO, and MLflow.

## Optuna Dashboard

Optuna Dashboard is deployed in namespace `mlflow` and is configured to read from the shared PostgreSQL `optuna` database.
