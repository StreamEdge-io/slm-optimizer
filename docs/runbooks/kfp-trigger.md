# KFP optimization trigger runbook

Issue 4.6 adds a scheduled and manual trigger for k3s POC optimization runs. The trigger submits parameterized KFP runs without Katib experiment CRDs; Optuna remains the driver for Pareto search inside the submitted pipeline path.

## Deploy

```bash
kubectl apply -f infra/k3s/orchestrator/kfp-optimization-trigger.yaml
```

The manifest creates:

- `ConfigMap/slm-optimizer-trigger-defaults` for payload defaults
- `ConfigMap/slm-optimizer-trigger-state` for dedupe state
- RBAC allowing `pipeline-runner` to read/update trigger state
- `CronJob/slm-optimizer-trigger` scheduled every six hours

## Manual Trigger

Create an on-demand trigger job:

```bash
kubectl -n kubeflow create job slm-optimizer-trigger-manual --from=cronjob/slm-optimizer-trigger
kubectl -n kubeflow logs job/slm-optimizer-trigger-manual
```

The trigger logs structured lines suitable for Loki/Grafana follow-up:

```text
RUN_ID=<kfp-run-id>
TRIGGER_PAYLOAD={"base_model_id": "...", "kd_loss_config": "...", "trial_count": "...", "width_pruning_max": "..."}
PIPELINE_STAGES=prune,tinybenchmarks_gate,kd,vllm_benchmark,quality_benchmark,export
PAYLOAD_HASH=<sha256>
```

The submitted KFP package contains the optimization stage chain instead of a trigger-only no-op task:

```text
prune -> tinybenchmarks_gate -> kd -> vllm_benchmark
   \-> quality_benchmark -> export
```

## Payload Overrides

Patch `ConfigMap/slm-optimizer-trigger-defaults` before creating a manual job:

```bash
kubectl -n kubeflow patch configmap slm-optimizer-trigger-defaults \
  --type merge \
  -p '{"data":{"BASE_MODEL_ID":"Qwen/Qwen2-1.5B","WIDTH_PRUNING_MAX":"0.25","KD_LOSS_CONFIG":"flex_kd","TRIAL_COUNT":"5"}}'
```

Supported fields:

- `BASE_MODEL_ID`
- `WIDTH_PRUNING_MAX`
- `KD_LOSS_CONFIG`
- `TRIAL_COUNT`
- `DEDUPE_WINDOW_SECONDS`

## Dedupe

The trigger stores the last payload hash, trigger timestamp, and KFP run ID in `ConfigMap/slm-optimizer-trigger-state`. A repeated payload inside `DEDUPE_WINDOW_SECONDS` exits successfully and logs:

```text
DEDUPED={"age_seconds": ..., "dedupe_window_seconds": ..., "payload_hash": "..."}
```

This interface is the handoff point for later drift-detector and Alertmanager integrations: those systems should patch the defaults ConfigMap or create a dedicated trigger Job with equivalent environment overrides.

## Toaster Validation

Run the live validation script against the toaster k3s cluster:

```bash
KUBECONFIG="$HOME/.kube/config" \
K3S_KFP_TRIGGER_EVIDENCE_DIR=/tmp/slm-optimizer-kfp-trigger-evidence-73 \
scripts/k3s/validate-kfp-trigger-toaster.sh
```

The validation applies the CronJob manifest, creates a manual trigger Job, confirms a KFP run was submitted, verifies the created Argo workflow contains the optimization DAG stages, creates a second Job with the same payload to prove dedupe behavior, and verifies the submitted run through the KFP API.

Observed toaster evidence for issue 4.14:

- `CronJob/slm-optimizer-trigger` was applied in namespace `kubeflow` with a six-hour schedule.
- Manual trigger Job completed and submitted KFP run `11817bc5-cbe6-4c9c-83eb-bedeea5c9780`.
- Trigger payload was `{"base_model_id": "Qwen/Qwen2-1.5B", "kd_loss_config": "logit_only", "trial_count": "3", "width_pruning_max": "0.35"}`.
- Trigger logs included `PIPELINE_STAGES=prune,tinybenchmarks_gate,kd,vllm_benchmark,quality_benchmark,export`.
- Payload hash was `c4211962de13733e176582ddfd9077fe15215b6e8cab0fdb488c45f8daeab6d0`.
- Duplicate trigger Job logged `DEDUPED={"age_seconds": 15, "dedupe_window_seconds": 900, "payload_hash": "c4211962de13733e176582ddfd9077fe15215b6e8cab0fdb488c45f8daeab6d0"}`.
- KFP API verification returned `VERIFIED_RUN_ID=11817bc5-cbe6-4c9c-83eb-bedeea5c9780` and `VERIFIED_STATE=RUNNING`.
- Argo workflow `slm-optimizer-triggered-pipeline-89xjb` was `Running` and included templates for `prune`, `tinybenchmarks-gate`, `kd`, `vllm-benchmark`, `quality-benchmark`, and `export`; the validation script derived this from workflow metadata instead of trusting the trigger log line.
