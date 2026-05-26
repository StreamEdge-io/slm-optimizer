# Knowledge distillation runbook

Issue #56 introduces the teacher-student distillation primitive for the v5 optimization loop. The implementation lives in `src/slm_optimizer/optimization/kd.py` and consumes pruning metadata emitted by issue #55.

This issue is intentionally stacked on #55 because the KD layer depends on the package scaffolding and pruning regime metadata added there.

## Loss Configuration

The distillation primitive selects loss behavior from pruning metadata:

- `width-only` with `width_pruning_ratio < 0.25`: `logit_only`
- `depth-only`: `compound_kd`
- `joint`: `flex_kd`
- low-data scenarios: `lrc`

`self_data` and `lrc` are represented as `kd_loss_config` options and require explicit feature flags before running.

## Training Behavior

`FrozenTeacher` stores immutable teacher logits. `LinearStudent` is updated during the smoke training loop. The loop implements temperature-scaled KL loss, optional hard-label cross-entropy through `kd_alpha`, and Flex-KD subspace selection for joint pruning without projection matrices.

## Metrics

`KDMetadata.mlflow_metrics()` emits synthetic/linear KD progress and health metrics:

- `kd.epoch.total`
- `kd.epoch.completed`
- `kd.progress.percent`
- `kd.epoch.duration_seconds_p95`
- `kd.stage.duration_seconds_p95`
- `kd.examples.count`
- `kd.loss.initial`
- `kd.loss.final`
- `kd.loss.delta`
- `kd.quality.final`
- `kd.quality.target`
- `kd.quality.gap`

Duration metrics are p95 metrics. For a single observed KD stage in one run, `kd.stage.duration_seconds_p95` equals that observed stage duration.

The true teacher-student HF/Qwen smoke and soak path emits iteration-level KD metrics because it currently runs fixed KD iterations rather than full training epochs:

- `kd.iteration.total`
- `kd.iteration.completed`
- `kd.progress.percent`
- `kd.iteration.duration_seconds_p95`
- `kd.stage.duration_seconds_p95`
- `kd.tokens.processed`
- `kd.loss.initial`
- `kd.loss.final`
- `kd.loss.delta`
- `kd.cuda.memory_allocated_mb.final`

## MLflow Loss Curves

Synthetic/linear KD and Qwen teacher-student KD log training loss curves to MLflow when tracking is enabled:

- metric history: `kd.train_loss`
- metric step: 1-based epoch number
- artifact: `kd-loss-curve.json`

`SLM_QWEN_KD_MLFLOW_LOG_INTERVAL` controls metric-history density. The default is `1`, which logs every epoch. A value of `N` logs every N epochs and always logs the final epoch. Values over `1000` fail validation before training starts. Metric-history logging uses `MlflowClient.log_batch(..., synchronous=False)` so epochs do not make one blocking MLflow write each. If metric-history logging fails, KD continues and still attempts to write `kd-loss-curve.json` with the recorded tracking error.

The legacy synthetic/linear KD metric names remain available for compatibility:

- `kd_loss_initial`
- `kd_loss_final`
- `benchmark_score`
- `accuracy_delta`

`KDMetadata.optuna_report()` emits:

- `benchmark_score`
- `accuracy_delta`
- `final_kd_loss`

The artifact convention writes the student checkpoint below:

```text
s3://mlflow/artifacts/slm-optimizer/<experiment>/<run>/kd/student-checkpoint
```

## PyTorchJob Compatibility

`build_pytorchjob_manifest()` creates a PyTorchJob-compatible manifest targeting:

- namespace: `slm-training`
- queue label: `kueue.x-k8s.io/queue-name=kfp-training`
- runtime class: `nvidia`
- GPU limit: `nvidia.com/gpu: 1`

The helper is manifest-only so the image and command can be supplied by the KFP component that packages the full optimizer runtime.

## Validate

Run:

```bash
python -m unittest tests/test_kd.py
python -m unittest discover tests
```

The tests verify teacher freezing, student parameter updates, decreasing KD loss, regime-gated loss selection, Flex-KD execution, feature-flagged LRC behavior, metric output, and PyTorchJob manifest shape.
