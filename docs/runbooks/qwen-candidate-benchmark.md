# Qwen Candidate Benchmark

Issue #138 benchmarks materialized Qwen candidates that passed the quality gate and produces a ranked quality/latency trade-off table.

## Inputs

The benchmarker consumes `qwen-candidate-materialization-report.json` from Issue #137. It only benchmarks candidates where:

- the candidate was accepted by the quality gate
- required candidate artifact files are present

Incomplete or failed candidates are skipped and recorded in the benchmark report.

## Local Command

```bash
PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_candidate_benchmark \
  --run-id issue-138-qwen-candidate-benchmark \
  --materialization-report-path /tmp/slm-optimizer-issue-137-qwen-materialization/qwen-candidate-materialization-report.json \
  --output-dir /tmp/slm-optimizer-issue-138-qwen-candidate-benchmark \
  --device cuda \
  --benchmark-iterations 3 \
  --benchmark-prompt-batch-size 1 \
  --max-new-tokens 16
```

The command writes:

- `qwen-candidate-benchmark-report.json`
- `qwen-candidate-tradeoff-table.csv`

Each candidate result includes:

- latency p50 and p95
- tokens/sec
- GPU allocated and peak memory
- model load time
- artifact URI
- quality metrics from the materialization manifest
- failure modes, if loading or generation fails

## Prompt microbatching

`--benchmark-prompt-batch-size` controls how many benchmark prompts are tokenized and sent to `model.generate` at one time. The default is `1` so latency p50/p95 remain request-like: one measured generation completion per prompt per iteration.

When the prompt set is large, larger values reduce tokenizer/generation loop overhead but change the latency semantics to microbatch completion. Throughput is still aggregated as total generated tokens divided by total measured generation time across all microbatches and iterations.

The benchmark contract in JSON, CSV, and MLflow records `prompt_count`, `prompt_batch_size`, `prompt_batch_count`, `max_prompt_tokens`, `max_new_tokens`, generated tokens, and `latency_semantics`.

## Toaster MLflow Command

```bash
SLM_QWEN_MATERIALIZATION_REPORT_PATH=/tmp/slm-optimizer-issue-137-qwen-materialization/qwen-candidate-materialization-report.json \
  scripts/k3s/benchmark-qwen-candidates-toaster.sh
```

When candidate materialization recorded an MLflow run ID, benchmark metrics are logged back to that candidate run. Otherwise, the benchmarker creates/logs under the configured benchmark experiment and still records the candidate artifact URI.

## Ranked Trade-Off Table

The CSV report is sorted by:

1. successful benchmark status
2. lower quality loss regression
3. lower latency p95
4. higher tokens/sec

This gives users a compact table for selecting deployable candidates by quality versus latency.

## Validation Evidence

For the #138 implementation branch:

- `python3 -m unittest tests/test_qwen_candidate_benchmark.py tests/test_qwen_candidate_materialization.py tests/test_qwen_quality_search.py` passed.
- Unit tests verify candidate eligibility filtering, latency/throughput/memory metrics, ranked report output, failure-mode capture, and MLflow linkage to candidate runs.
- `bash -n scripts/k3s/benchmark-qwen-candidates-toaster.sh` passed.
