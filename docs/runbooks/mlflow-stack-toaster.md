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

## Log An Optimizer Trial

Install the optional tracking dependencies in the Python environment that runs the optimizer:

```bash
python3 -m pip install -e '.[tracking]'
```

Run the deterministic optimizer trial against the toaster MLflow stack:

```bash
scripts/k3s/run-e2e-mlflow-trial-toaster.sh
```

The script starts local port-forwards for MLflow and MinIO, reads the MinIO access keys from `Secret/mlflow-stack-secrets`, and exports them only to the child Python process. It does not print the decoded credentials. The resulting MLflow run is created in experiment `issue-70-validation` by default and includes:

- optimization params for pruning, KD, export, and Optuna study naming
- objective metrics such as `benchmark_score`, `latency_p95`, and `pareto_points`
- lineage tags for pruning, KD, and export artifact URIs
- `validation-report.json` under the `reports` artifact path
- the exported model artifact under the `exports` artifact path when export dependencies are installed

The e2e runner can also be called directly when the tracking URI and S3 artifact endpoint are already configured:

```bash
PYTHONPATH=src python3 -m slm_optimizer.optimization.e2e_trial \
  --run-id issue-70-mlflow-e2e \
  --output-dir /tmp/slm-optimizer-issue-70-mlflow-e2e \
  --mlflow-tracking-uri http://127.0.0.1:15000 \
  --mlflow-experiment-name issue-70-validation
```
