# Structured pruning runbook

Issue #55 introduces the framework-neutral pruning primitive for the v5 optimization loop. The implementation lives in `src/slm_optimizer/optimization/pruning.py` and emits masks and metadata that later KFP, KD, Optuna, MLflow, and artifact-export stages can consume.

## Pruning Regimes

Depth pruning is configured with:

- `depth_pruning_count`: number of transformer layers to remove while leaving at least one layer.
- `layer_selection_strategy`: `activation_norm`, `loss_sensitivity`, or `cosine_similarity`.

Second-half layers are preferred when scores tie, matching the v5 guidance that later layers are better initial depth-pruning candidates.

Width pruning is configured with:

- `width_pruning_ratio`: `0.0` to `0.35` for toaster development.
- `width_pruning_target`: `ffn_only`, `attention_only`, or `joint`.

Magnitude pruning is the default. When gradients are supplied, width importance is `abs(weight) * abs(gradient)`.

## Calibration Dataset

The default calibration dataset is `pile`.

Supported values are:

- `pile`
- `c4`
- `wikitext2`

Use Pile for v5 development unless a trial specifically needs a C4 or WikiText-style comparison.

## Precision Policy

Development artifacts are BF16/FP16 only. FP8 is explicitly excluded because toaster uses Titan RTX GPUs, which do not support FP8. The pruning metadata always emits `fp8_excluded=true`.

## Metadata For Downstream KD

The pruning plan emits a `regime` value consumed by KD:

- `width-only`
- `depth-only`
- `joint`
- `no-op`

The metadata also includes pruned layer names, width target, width ratio, calibration dataset, precision, parameter counts, sparsity, checkpoint size estimate, and pre-KD metrics.

## MLflow And Artifact Convention

Use `PruningMetadata.mlflow_metrics()` for metric logging:

- `checkpoint_size_bytes`
- `parameter_count_before`
- `parameter_count_after`
- `sparsity`
- `pre_kd_<metric_name>`

Use `PruningMetadata.mlflow_params()` for run parameters such as pruning regime, calibration dataset, precision, and artifact URI.

The default artifact root is:

```text
s3://mlflow/artifacts/slm-optimizer
```

Pruned model artifacts are written under:

```text
<artifact_root>/<experiment_name>/<run_id>/pruning/pruned-model
```

This path shape is compatible with the KFP DAG and MinIO-backed MLflow artifact convention used by the toaster stack.

## Validate

Run the focused unit tests:

```bash
python -m unittest tests/test_pruning.py
```

The tests cover:

- depth layer selection
- width pruning masks
- gradient-weighted importance
- scheduler behavior
- no-op metadata
- invalid edge cases
- artifact URI construction
