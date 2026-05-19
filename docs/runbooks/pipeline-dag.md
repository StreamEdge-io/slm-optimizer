# Pipeline DAG runbook

Issue 4.2 defines the v5 optimization lifecycle as a KFP-style DAG that Optuna can call as a Python objective:

```text
prune -> tinybenchmarks_gate -> kd -> vllm_benchmark
                                  -> quality_benchmark
vllm_benchmark + quality_benchmark -> export
```

The implementation lives in `src/slm_optimizer/optimization/pipeline_dag.py`.

## Compile

Compile a versioned DAG spec for review or upload tooling:

```python
from pathlib import Path
from slm_optimizer.optimization import build_v5_pipeline_dag, compile_pipeline_dag, write_pipeline_upload_record

spec = build_v5_pipeline_dag()
compiled = compile_pipeline_dag(spec, Path("/tmp/slm-optimizer-pipeline"))
upload_record = write_pipeline_upload_record(spec, compiled, Path("/tmp/slm-optimizer-pipeline"))
print(compiled)
print(upload_record)
```

The generated files are versioned as `slm-optimizer-v5-v5.json` and `slm-optimizer-v5-v5-upload.json`.

## Trial Callable

Optuna's NSGA-II study can call the pipeline directly:

```python
from slm_optimizer.optimization import PipelineTrialConfig, build_optuna_pipeline_objective

objective = build_optuna_pipeline_objective(
    PipelineTrialConfig(
        run_id="qwen-full-loop",
        output_dir="/tmp/slm-optimizer-pipeline",
    )
)
study.optimize(objective, n_trials=3)
```

The callable returns `(benchmark_score, latency_p95)` for Optuna's `("maximize", "minimize")` objective directions. Katib is not used for the primary Pareto search.

## Components

The DAG exposes typed component inputs and outputs for:

- `prune`: structural modification and run-ID-scoped pruned model artifact URI
- `tinybenchmarks_gate`: calibrated IRT-style gate and early-stop decision
- `kd`: regime-aware KD configuration using the pruning metadata
- `vllm_benchmark`: TTFT, ITL, tokens/sec, and queue-depth metrics parsed from Prometheus-format `/metrics`
- `quality_benchmark`: finalist quality score and lm-eval policy
- `export`: optimized model artifact under a run-ID-scoped path

Full lm-eval is only marked as run for Pareto candidates by default. Set `full_lm_eval_finalists_only=False` in `PipelineTrialConfig` to log finalist-style quality for every trial during diagnostics.
