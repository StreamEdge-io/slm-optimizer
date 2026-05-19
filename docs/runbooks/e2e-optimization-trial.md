# End-to-end optimization trial runbook

Issue #60 introduces the deterministic Epic 2 capstone runner. The implementation lives in `src/slm_optimizer/optimization/e2e_trial.py` and is stacked on #59 because it exercises the pruning, KD, NAS, LoRA lineage, and export primitives from the full Epic 2 chain.

## Hands-Free Command

Run the local smoke trial with one command:

```bash
PYTHONPATH=src python -m slm_optimizer.optimization.e2e_trial --run-id issue-60 --output-dir /tmp/slm-optimizer-e2e
```

The command writes:

```text
/tmp/slm-optimizer-e2e/validation-report.json
/tmp/slm-optimizer-e2e/artifacts/optimized-student.onnx
/tmp/slm-optimizer-e2e/artifacts/optimized-student.metadata.json
```

## Stage Order

The runner executes the v5 single-node order:

1. prune
2. tinyBenchmarks gate
3. KD
4. vLLM benchmark
5. quality benchmark
6. Optuna objective recording
7. export

If the tinyBenchmarks gate fails, the runner stops before KD and records the pruning-only baseline in the validation report.

## k3s GPU Path

The default implementation is deterministic and dependency-light so it can be run locally or inside the future k3s training image. For real-model smoke and soak validation, pass a Hugging Face `--model-id`. The Qwen path uses the existing `slm-training` namespace, Kueue queue, `runtimeClassName=nvidia`, and `nvidia.com/gpu: 1` conventions from the KD and LoRA manifests.

The report records wall-clock time and failure modes so the same command can document whether a k3s GPU run completed without OOM. For the local smoke path, failure modes are limited to acceptance-gate and export-validation failures.

## Qwen GPU Smoke And Soak

Issue #111 validates `Qwen/Qwen2-1.5B` from the local Hugging Face cache. Install the Hugging Face optional dependencies in the runtime image or environment:

```bash
python -m pip install -e '.[hf]'
```

Run one successful GPU pass before starting a soak loop:

```bash
PYTHONPATH=src python -m slm_optimizer.optimization.e2e_trial \
  --run-id qwen2-1-5b-single \
  --output-dir /tmp/slm-optimizer-qwen2-1-5b-single \
  --model-id Qwen/Qwen2-1.5B \
  --local-files-only \
  --device cuda \
  --skip-lora \
  --iterations 1
```

After the single run succeeds, run the 50-iteration soak:

```bash
PYTHONPATH=src python -m slm_optimizer.optimization.e2e_trial \
  --run-id qwen2-1-5b-soak-50 \
  --output-dir /tmp/slm-optimizer-qwen2-1-5b-soak-50 \
  --model-id Qwen/Qwen2-1.5B \
  --local-files-only \
  --device cuda \
  --skip-lora \
  --iterations 50
```

The Qwen path intentionally skips LoRA because training data is not available. It records `lora_skipped=true`, `lora_skip_reason=no_training_data`, per-iteration duration, KD proxy loss, token counts, CUDA memory allocation, and aggregate pass/fail metrics. Watch the `Toaster DCGM GPU Metrics`, `Toaster Node Exporter Baseline`, and pod startup latency dashboards while the k3s PyTorchJob is running.

The PyTorchJob deployment path requires the Kubeflow Training Operator CRD and a runtime image that contains this repository plus the `hf` optional dependencies. If the cluster reports `the server doesn't have a resource type "pytorchjobs"`, install the Training Operator before applying the generated manifest. If no `slm-optimizer` runtime image exists yet, use the SSH host command above for GPU validation and treat image packaging as the remaining deployment blocker.

## Optimization Outputs

The validation report includes:

- stage list
- wall-clock seconds
- sparsity
- `benchmark_score`
- `latency_p95`
- Optuna objective tuple `(benchmark_score, latency_p95)`
- MLflow-shaped params, metrics, artifacts, and lineage
- exported artifact path
- failure modes

## Validation

Run the targeted tests:

```bash
python -m unittest tests/test_e2e_trial.py
```

The tests verify hands-free execution, stage order, early-stop behavior, target sparsity, benchmark/latency tradeoff recording, Optuna objective values, MLflow lineage payload, export artifact creation, wall-clock reporting, and validation report output.
