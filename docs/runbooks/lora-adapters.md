# LoRA fine-tuning adapters runbook

Issue #58 introduces the LoRA adapter path for task adaptation after pruning, KD, or Pareto candidate selection. The implementation lives in `src/slm_optimizer/optimization/lora.py` and is stacked on #57 because it reuses the Epic 2 optimization package added by earlier issues.

## PEFT Integration

Use the optional LoRA dependencies when running against Hugging Face models:

```bash
python -m pip install '.[lora]'
```

`create_peft_lora_config()` builds a PEFT `LoraConfig` from `LoRAConfig`, and `inject_peft_lora_adapter()` calls PEFT's `get_peft_model()` for real Hugging Face model injection.

The deterministic local fallback uses `BaseLinearModel` and `LoRAAdapter` so unit tests can validate the adapter contract without downloading model weights.

## Defaults And Parameters

`LoRAConfig` exposes the pipeline parameters required by v5:

- `target_modules`, defaulting to attention projections `q_proj` and `v_proj`
- `rank`
- `alpha`
- `dropout`
- `learning_rate`
- `training_steps`
- `target_quality_drop`

Unsupported target modules raise before training starts so architecture-specific adapters fail early.

## k3s Smoke Training

`build_lora_pytorchjob_manifest()` emits a PyTorchJob-compatible GPU manifest using the same k3s/Kueue conventions as the KD primitive:

- namespace `slm-training`
- queue label `kueue.x-k8s.io/queue-name=kfp-training`
- `runtimeClassName=nvidia`
- `nvidia.com/gpu: 1`

Local smoke validation uses:

```bash
python -m unittest tests/test_lora.py
```

The smoke test trains on a small in-memory dataset, verifies loss decreases, verifies quality reaches the smoke threshold, and confirms adapter parameters changed while the base model remains mergeable.

## Save, Reload, Merge

Use `save_lora_adapter()` and `load_lora_adapter()` for adapter checkpoint round trips. `merge_lora_adapter()` produces a merged model for export or later model registry handoff.

`LoRAMetadata.mlflow_params()` emits adapter and merged-model artifact URIs:

```text
s3://mlflow/artifacts/slm-optimizer/<experiment>/<run>/lora/adapter-checkpoint
s3://mlflow/artifacts/slm-optimizer/<experiment>/<run>/lora/merged-model
```

`LoRAMetadata.mlflow_metrics()` includes `benchmark_score`, `benchmark_regression`, and `merge_regression_acceptable` for MLflow lineage and acceptance gates.

## RAG Dataset Integration

Later RAG-generated datasets should adapt into `LoRAExample` records or the equivalent PEFT dataset format. The expected fields are task features or tokenized inputs plus labels or supervised targets. Keep dataset version and source corpus metadata in MLflow alongside the adapter artifact so the optimization loop can trace which generated data produced each adapter.
