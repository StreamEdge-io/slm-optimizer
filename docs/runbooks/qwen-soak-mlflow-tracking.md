# Qwen Soak MLflow Tracking

Issue #139 normalizes Qwen smoke and soak test tracking so every soak test is an MLflow experiment and every MLflow run in that experiment represents one optimized model candidate.

## Inputs

The tracker can merge any combination of:

- `qwen-quality-search-report.json`
- `qwen-candidate-materialization-report.json`
- `qwen-candidate-benchmark-report.json`

Candidate records are merged by `candidate_id`.

## Local Command

```bash
PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_soak_tracking \
  --run-id issue-139-qwen-soak \
  --output-dir /tmp/slm-optimizer-issue-139-qwen-soak \
  --quality-report-path /tmp/slm-optimizer-issue-136-live-smoke-defaults/qwen-quality-search-report.json \
  --materialization-report-path /tmp/slm-optimizer-issue-137-qwen-materialization/qwen-candidate-materialization-report.json \
  --benchmark-report-path /tmp/slm-optimizer-issue-138-qwen-candidate-benchmark/qwen-candidate-benchmark-report.json
```

The command writes:

- `qwen-soak-tracking-payload.json`
- `aggregate/candidate-table.json`
- `aggregate/candidate-table.csv`
- `aggregate/tradeoff-report.json`
- `aggregate/soak-summary.json`
- `aggregate/failure-summary.json`

## Toaster MLflow Command

```bash
SLM_QWEN_QUALITY_REPORT_PATH=/tmp/slm-optimizer-issue-136-live-smoke-defaults/qwen-quality-search-report.json \
SLM_QWEN_MATERIALIZATION_REPORT_PATH=/tmp/slm-optimizer-issue-137-qwen-materialization/qwen-candidate-materialization-report.json \
SLM_QWEN_BENCHMARK_REPORT_PATH=/tmp/slm-optimizer-issue-138-qwen-candidate-benchmark/qwen-candidate-benchmark-report.json \
  scripts/k3s/log-qwen-soak-mlflow-toaster.sh
```

When a candidate already has an MLflow run ID from quality search, materialization, or benchmark reporting, the tracker logs into that run. Otherwise it creates a candidate-named run. This preserves the rule that each run in the soak experiment represents one optimized model candidate.

Aggregate artifacts are attached under the `soak/` artifact path of each candidate run so they are retrievable by run ID from MLflow/MinIO.

## Logged Fields

Each candidate run records:

- params: candidate ID, base model, source report run IDs, pruning masks/specs, artifact URI, candidate directory, candidate rank
- metrics: heldout loss, perplexity, loss regression, latency p50/p95, tokens/sec, GPU memory, load time, rank, quality/pass status, benchmark/pass status, artifact file validation
- tags: schema version, stage, candidate ID, base model, artifact URI
- artifacts: candidate table, trade-off report, soak summary, failure summary

## Validation Evidence

For the #139 implementation branch:

- `python3 -m unittest tests/test_qwen_soak_tracking.py tests/test_qwen_candidate_benchmark.py tests/test_qwen_candidate_materialization.py tests/test_qwen_quality_search.py` passed.
- Unit tests verify merged MLflow payload shape, one candidate run, existing run ID reuse, benchmark/GPU metric payloads, and aggregate artifact logging.
- `bash -n scripts/k3s/log-qwen-soak-mlflow-toaster.sh` passed.
