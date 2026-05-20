# Qwen Materialized Model Cleanup

Issue #163 tracks cleanup of materialized Qwen model artifacts left by previous toaster optimization tests. Use this runbook when prior per-trial materialization runs have consumed local disk and k3s workloads risk `KubeletHasDiskPressure`.

## What Is Safe To Delete

The cleanup targets local temporary model directories under `/tmp/slm-optimizer-*` that contain `*.safetensors` or `pytorch_model*.bin` files from previous smoke, soak, and multi-objective optimization runs.

The cleanup preserves parent report directories where possible. It does not delete MLflow runs, MinIO buckets, checked-in files, Hugging Face cache entries outside `/tmp/slm-optimizer-*`, or active serving artifacts.

Before deleting, confirm the candidate directories are from completed validation runs and are not needed for an active PR, live serving validation, or model comparison.

## Inventory

Run the cleanup script without `--delete` first:

```bash
scripts/k3s/cleanup-qwen-materialized-models-toaster.sh
```

The script writes evidence under `/tmp/slm-optimizer-issue-163-cleanup-<timestamp>` by default:

- `qwen-materialized-model-inventory.tsv`
- `delete-list.txt`
- `summary.txt`
- `df-before.txt`
- `df-after.txt`
- Kubernetes node and DiskPressure evidence when cluster access is available

## Delete

After reviewing the inventory, run:

```bash
scripts/k3s/cleanup-qwen-materialized-models-toaster.sh --delete
```

The script only removes paths under `/tmp/slm-optimizer-*` and only candidate or checkpoint directories that contain model weight files. Deletion is intentionally scoped to local temporary artifacts from previous optimization tests.

## Validation

Capture before and after disk usage:

```bash
df -h / /tmp /home
```

Confirm k3s DiskPressure status:

```bash
kubectl get nodes -o wide
kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{range .status.conditions[?(@.type=="DiskPressure")]}{.status}{"\t"}{.message}{end}{"\n"}{end}'
```

If local sandboxing prevents direct Kubernetes access, run the same commands from the toaster shell or through the SSH fallback used by the cleanup script.

## Retention Policy

Keep lightweight evidence files such as JSON reports, CSV tradeoff tables, logs, and MLflow run metadata. Delete local materialized model directories from old tests once they have been benchmarked and are no longer needed as active deployable candidates.

For future lean optimization work, non-finalist trials should retain recipes and metrics only. Finalists should be retained until they are no longer needed for PR evidence, serving validation, or model comparison.
