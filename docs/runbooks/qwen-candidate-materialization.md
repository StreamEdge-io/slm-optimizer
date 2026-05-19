# Qwen Candidate Materialization

Issue #137 converts accepted Qwen quality-search candidates into Hugging Face-compatible directories that can be used by later Epic 6 serving work.

## Inputs

The materializer consumes a `qwen-quality-search-report.json` from the Epic 8.1 quality-search runner. Only candidates with `"accepted": true` are considered.

By default, structurally materialized artifacts are created only for candidates with depth-skipped layers. Width-pruned candidates require `SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK=true`; those dense masked artifacts remain deployable compatibility outputs, but they are not marked latency-claim-ready because dense zeroed weights do not prove kernel-level speedup.

## Local Command

```bash
PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_candidate_materialization \
  --run-id issue-137-qwen-materialization \
  --quality-report-path /tmp/slm-optimizer-issue-136-live-smoke-defaults/qwen-quality-search-report.json \
  --output-dir /tmp/slm-optimizer-issue-137-qwen-materialization
```

The command writes one directory per materialized candidate, plus:

- `qwen-candidate-materialization-report.json`
- `<candidate>/config.json`
- `<candidate>/model.safetensors` or equivalent Hugging Face weight shards from `save_pretrained`
- `<candidate>/tokenizer.json` and tokenizer config files
- `<candidate>/manifest.json`
- `<candidate>/pruning_metadata.json`
- `<candidate>/README.md`

## Toaster MLflow Command

```bash
SLM_QWEN_QUALITY_REPORT_PATH=/tmp/slm-optimizer-issue-136-live-smoke-defaults/qwen-quality-search-report.json \
  scripts/k3s/materialize-qwen-candidates-toaster.sh
```

The script port-forwards MLflow from the toaster k3s cluster and logs one MLflow run per materialized candidate. Each run records:

- artifact URI
- pruning target mix
- base model lineage
- source quality run ID
- heldout loss, perplexity, and loss regression
- required file validation
- latency-claim-ready status

## Validation Evidence

For the #137 implementation branch:

- `python3 -m unittest tests/test_qwen_candidate_materialization.py tests/test_qwen_quality_search.py` passed.
- Unit tests verify manifest/model-card generation, required Hugging Face-compatible files, depth layer materialization, MLflow lineage payload shape, and MLflow artifact logging calls.
- Width-only candidates are intentionally skipped unless dense fallback is explicitly enabled, preserving the distinction between deployable masked compatibility artifacts and candidates suitable for latency claims.
