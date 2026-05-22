# MLflow stack toaster runbook

This runbook deploys PostgreSQL, MinIO, MLflow, and Optuna Dashboard foundations on toaster.

## Install

Deploy the stack with generated Kubernetes credentials:

```bash
scripts/k3s/deploy-mlflow-stack-toaster.sh
```

The script creates `Secret/mlflow-stack-secrets` in the `mlflow` namespace when it is missing. It also creates a MinIO-only workload client Secret in `slm-training` so training Jobs can reference credentials from their own namespace. The generated values are not printed or written to the repository.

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

Kubernetes Secrets are namespace-scoped. Workloads must reference a Secret in the same namespace as the pod. The deploy script therefore mirrors only the MinIO client keys into the training namespace by default:

- source Secret: `mlflow/mlflow-stack-secrets`
- client Secret: `slm-training/mlflow-stack-secrets`
- client keys: `minio-access-key-id`, `minio-secret-access-key`

The client namespace and name are configurable:

```bash
K3S_MLFLOW_CLIENT_SECRET_NAMESPACE=slm-training \
K3S_MLFLOW_CLIENT_SECRET_NAME=mlflow-stack-secrets \
scripts/k3s/deploy-mlflow-stack-toaster.sh
```

Do not use the `default` namespace as a shared secret namespace for optimizer workloads. It does not bypass Kubernetes namespace scoping and makes ownership and access harder to reason about.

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
- v5 schema fields for pruning variables, KD variables, objective metrics, vLLM benchmark signals, dataset lineage, Pareto candidacy, lm-eval policy, and model version convention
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

## v5 Trial Schema

The optimizer logger writes a stable v5 field set so trials can be compared in MLflow:

- Pruning params: `pruning.depth_count`, `pruning.selection_strategy`, `pruning.width_ratio`, `pruning.target`, and `pruning.calibration_dataset`
- KD params: `kd.loss_config`, `kd.temperature`, `kd.alpha`, `kd.beta`, `kd.gamma`, `kd.skew_alpha`, `kd.dataset_fraction`, `kd.epochs`, and `kd.learning_rate`
- Objectives: `objective.benchmark_score` and `objective.latency_p95`
- vLLM benchmark signals where available: `vllm.ttft_p95`, `vllm.itl_p95`, `vllm.tokens_per_second`, and `vllm.queue_depth`
- Lineage tags: `slm.base_model`, `slm.parent_run_id`, `slm.pruning_regime`, `slm.dataset_version`, and the `slm.artifact.*` artifact URI tags
- Pareto state: `slm.pareto_candidate=true|false`
- lm-eval policy: `lm_eval.policy=pareto_only` by default, with `lm_eval.finalist_logged=1` only for Pareto candidates unless `--log-full-lm-eval-for-all-trials` is used
- Model versioning: `model.version` uses a clear `run-id:<run_id>` convention unless `--model-version-tag` provides a semantic tag
