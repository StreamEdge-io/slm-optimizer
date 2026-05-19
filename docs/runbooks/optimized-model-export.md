# Optimized model export runbook

Issue #59 introduces the export path for optimized artifacts after pruning, KD, and optional LoRA merge. The implementation lives in `src/slm_optimizer/optimization/export.py` and is stacked on #58 because it consumes the Epic 2 model and adapter primitives.

## Export Inputs

`ExportConfig` captures the CLI or pipeline parameters expected by the export step:

- `model_id`
- `run_id`
- `source_artifact_uri`
- `output_dir`
- `export_format`
- `opset_or_version`
- `dynamic_batch`
- `dynamic_sequence`

`export_script_arguments()` returns these fields in a pipeline-friendly dictionary for a future CLI or KFP component.

## ONNX And TorchScript

`export_optimized_model()` writes either:

- `<model_id>.onnx` for ONNX export
- `<model_id>.pt` for TorchScript export

The exporter writes real runtime artifacts. TorchScript export traces a small PyTorch module and saves a loadable `.pt` file. ONNX export uses `torch.onnx.export` and writes a loadable `.onnx` file. Export callers should install the optional dependencies:

```bash
python -m pip install '.[export]'
```

`validate_onnxruntime_equivalence()` imports `onnxruntime` lazily, opens the exported model with `onnxruntime.InferenceSession`, and compares runtime logits against the source model within the configured tolerance.

## Dynamic Shapes

ONNX exports record dynamic axes when enabled:

- axis `0`: `batch`
- axis `1`: `sequence`

The `features` input records batch and sequence axes when enabled. The `logits` output records dynamic batch because this smoke model emits class logits rather than token-position logits.

## Metadata And Lineage

`ExportMetadata` records:

- source run ID
- source artifact URI
- pruning regime
- KD config
- LoRA merge state
- export format
- opset or TorchScript version
- artifact URI
- artifact size
- validation status
- max absolute output difference

The artifact URI follows the MLflow/MinIO run-scoped convention:

```text
s3://mlflow/artifacts/slm-optimizer/<experiment>/<run>/export/<model-id>.<ext>
```

## Failure Handling

`unsupported_export_error()` returns structured metadata for unsupported architecture or operator failures. Use it when a selected model path cannot be exported because of unsupported custom operations, unsupported dynamic axes, or missing backend capabilities.

## Validation

Run the local export tests:

```bash
python -m unittest tests/test_export.py
```

The tests cover required export arguments, ONNX dynamic axes, TorchScript output, equivalence checks, MLflow metadata, run-scoped artifact paths, and structured unsupported-export failures.
