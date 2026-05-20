# Qwen multi-objective tinyBenchmarks optimization

Issue #142 implements the Epic 8 per-trial multi-objective mode for `Qwen/Qwen2-1.5B`.

The objective tuple is:

```text
(benchmark_score, latency_p95_seconds)
```

Optuna directions are `maximize` for `benchmark_score` and `minimize` for `latency_p95_seconds`.

`benchmark_score` is produced by tinyBenchmarks. `lm-evaluation-harness` is only the execution harness for tinyBenchmarks tasks; full lm-eval benchmark suites remain future finalist validation work.

## Local command

```bash
PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_multi_objective \
  --run-id issue-142-local-smoke \
  --output-dir /tmp/slm-optimizer-issue-142-local-smoke \
  --device cuda \
  --trial-count 2 \
  --tinybenchmarks-tasks tinyBenchmarks \
  --benchmark-iterations 3 \
  --mlflow-tracking-uri http://127.0.0.1:15000 \
  --mlflow-experiment-name issue-142-qwen-multi-objective
```

## Toaster command

```bash
SLM_QWEN_MULTI_TRIALS=2 \
SLM_QWEN_TINYBENCH_TASKS=tinyBenchmarks \
scripts/k3s/run-qwen-multi-objective-toaster.sh
```

The toaster script starts local MLflow and MinIO port-forwards, reads MinIO credentials from `Secret/mlflow-stack-secrets`, and does not print decoded credentials.

Do not set `SLM_QWEN_TINYBENCH_LIMIT` for tinyBenchmarks tasks. The IRT aggregation requires the full selected item set.

If `optuna` or `lm_eval` is missing, install dependencies first:

```bash
python3 -m pip install \
  'optuna>=3.6' \
  'psycopg[binary]>=3.1' \
  'lm_eval[hf]>=0.4.0' \
  'datasets>=2.18' \
  'evaluate>=0.4' \
  'tinyBenchmarks @ git+https://github.com/felipemaiapolo/tinyBenchmarks.git' \
  'boto3>=1.34' \
  'mlflow>=2.17,<3'
```

Alternatively, set `SLM_QWEN_INSTALL_BENCHMARK_DEPS=1` for the toaster script to install them before running.

## Outputs

- `qwen-multi-objective-report.json`
- `qwen-multi-objective-trials.csv`
- `qwen-pareto-front.json`
- `qwen-ranked-tradeoff-table.json`
- per-trial quality, materialization, tinyBenchmarks, and latency benchmark reports

## MLflow metrics

- `objective.benchmark_score`
- `objective.latency_p95_seconds`
- `tinybenchmarks.composite_score`
- `tinybenchmarks.<task>.score`
- `benchmark.latency_p95_seconds`
- `benchmark.tokens_per_second`
- `quality.loss_regression`

Heldout loss/perplexity is diagnostic telemetry only and is not the task-quality objective.
