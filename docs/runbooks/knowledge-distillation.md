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

`KDMetadata.mlflow_metrics()` emits:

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
