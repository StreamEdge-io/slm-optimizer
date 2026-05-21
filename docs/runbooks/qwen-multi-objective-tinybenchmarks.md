# Qwen multi-objective tinyBenchmarks optimization

Issue #142 implements the Epic 8 per-trial multi-objective mode for `Qwen/Qwen2-1.5B`.
Issue #155 adds an explicit materialization policy. The default policy is now `lean`; use `per-trial` only when a run intentionally needs the legacy behavior that materializes every trial.
Issue #156 adds structured trial recipes and finalist metadata so recipe-only trials can be inspected and materialized later.
Issue #157 changes lean mode to materialize retained artifacts only after search completes and only for selected finalists.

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
  --materialization-policy lean \
  --finalist-top-k 3 \
  --mlflow-tracking-uri http://127.0.0.1:15000 \
  --mlflow-experiment-name issue-142-qwen-multi-objective
```

For compatibility testing of the original per-trial path, set:

```bash
--materialization-policy per-trial
```

## Toaster command

```bash
SLM_QWEN_MULTI_TRIALS=2 \
SLM_QWEN_TINYBENCH_TASKS=tinyBenchmarks \
SLM_QWEN_MATERIALIZATION_POLICY=lean \
SLM_QWEN_FINALIST_TOP_K=3 \
scripts/k3s/run-qwen-multi-objective-toaster.sh
```

The toaster script starts local MLflow and MinIO port-forwards, reads MinIO credentials from `Secret/mlflow-stack-secrets`, and does not print decoded credentials.

`SLM_QWEN_MATERIALIZATION_POLICY` accepts `lean` or `per-trial`. If the variable is unset, the script uses `lean`.
`SLM_QWEN_FINALIST_TOP_K` controls how many additional top-quality candidates are marked as finalists beyond the Pareto set. The default is `3`.

## Materialization policies

- `lean`: default. Trials run quality search and record recipe/quality metadata without calling candidate materialization for every trial. After search and finalist selection complete, only finalist trials are materialized, evaluated with tinyBenchmarks, and benchmarked for deployable latency. Non-finalist trials keep recipe and metric data with an empty artifact URI.
- `per-trial`: compatibility/debug mode. Every accepted trial is materialized, evaluated with tinyBenchmarks, and latency benchmarked before the objective returns. This mode can consume substantial disk and should not be used for long toaster runs unless that behavior is intentional.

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
- lean mode: per-trial quality reports and recipe/metric records for every trial, plus finalist-only materialization, tinyBenchmarks, and latency benchmark reports under each finalist trial directory
- per-trial mode: per-trial quality, materialization, tinyBenchmarks, and latency benchmark reports

Each trial record includes:

- `recipe`: structured candidate metadata with base model lineage and pruning parameters
- `finalist_candidate`: true when selected from the Pareto frontier or top-K quality list
- `materialized`: true only when the trial produced a retained model artifact
- `artifact_uri`: empty for recipe-only trials

## MLflow metrics

- `materialization.policy.lean`
- `materialization.policy.per_trial`
- `materialization.skipped_per_trial`
- `materialization.finalist_retained`
- `materialization.retained_artifact`
- `quality.proxy_score`
- `objective.benchmark_score`
- `objective.latency_p95_seconds`
- `tinybenchmarks.composite_score`
- `tinybenchmarks.<task>.score`
- `benchmark.latency_p95_seconds`
- `benchmark.tokens_per_second`
- `quality.loss_regression`

Heldout loss/perplexity is diagnostic telemetry only and is not the task-quality objective.
