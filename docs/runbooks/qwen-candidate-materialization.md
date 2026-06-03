# Qwen Candidate Materialization

Issue #137 converts accepted Qwen quality-search candidates into Hugging Face-compatible directories that can be used by later Epic 6 serving work.

## Inputs

The materializer consumes a `qwen-quality-search-report.json` from the Epic 8.1 quality-search runner. Only candidates with `"accepted": true` are considered.

Depth-pruned candidates remove skipped layers structurally. Width-pruned candidates with selected `width_group_ids` are structurally materialized by consuming the `qwen-width-pruning-group-map.json` artifact referenced by the quality report and resizing coupled Qwen projection tensors consistently.

Supported structural width groups:

- `mlp_intermediate_channel`: prunes coupled `gate_proj`/`up_proj` output channels and matching `down_proj` input channels.
- `attention_head`: prunes coupled `q_proj`/`k_proj`/`v_proj` output channels and matching `o_proj` input channels, updating per-module head metadata when present.

Unsupported group kinds fail early with an actionable skip reason. Ratio-only width-pruned candidates that do not include `width_group_ids` still require `SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK=true`; those dense masked artifacts remain compatibility outputs and are not deployment-latency claim evidence.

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

For structurally width-pruned candidates, `manifest.json`, `pruning_metadata.json`, and `README.md` include:

- `width_materialization=structural_tensor_surgery`
- selected `width_group_ids`
- `width_pruning_group_map_hash`
- `width_target_family` and `width_layer_index` when supplied by the optimizer
- realized width budget fields such as `width_budget_realized_group_count` and `width_budget_realized_affected_channels`
- `width_surgery.groups[*].modules[*]` records with affected modules, removed indices, and before/after tensor shapes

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
- structural width surgery metadata, including selected group IDs, affected modules, affected channel counts, and before/after tensor shapes

## Validation Evidence

For the #137 implementation branch:

- `python3 -m unittest tests/test_qwen_candidate_materialization.py tests/test_qwen_quality_search.py` passed.
- Unit tests verify manifest/model-card generation, required Hugging Face-compatible files, depth layer materialization, dependency-aware MLP tensor surgery, dependency-aware attention tensor surgery, unsupported structural group rejection, MLflow lineage payload shape, and MLflow artifact logging calls.
- Ratio-only width candidates are intentionally skipped unless dense fallback is explicitly enabled, preserving the distinction between dense masked compatibility artifacts and structurally materialized width candidates.
