# Qwen seeded width masks

Issue #186 replaces the keep-first width masking baseline with deterministic seeded random selection for Qwen quality search.

## Behavior

Width-pruning candidates use `width_selection_strategy=seeded_random`. If `width_mask_seed` is provided, the same candidate recipe produces the same selected channels. If no seed is provided, the seed is derived from stable candidate metadata so reports remain reproducible.

Mask metadata is included in each candidate report as `width_mask_metadata`:

- `selection_strategy`
- `seed`
- `width_keep_ratio`
- `attention_head_dim`
- `groups`

Each group records the layer, target family, output shape, selected channel indices, selected attention-head groups when applicable, and the module names that share the mask.

## Guardrails

The seeded random selector is a constrained interim baseline before importance-guided structured pruning:

- modules are grouped by transformer layer, target family, and compatible output shape;
- modules in the same group receive the same selected indices;
- attention groups use whole-head selection when an attention head dimension is available from model config or candidate spec;
- attention groups whose output shape is incompatible with the head dimension fail before evaluation;
- invalid recipes are not silently rewritten into a different recipe.

The quality-search path runs heldout next-token loss and masked generation latency while masks are applied, so accepted candidates have completed a forward/generation smoke before they are treated as valid.

## Validation

Run the focused tests with:

```bash
PYTHONPATH=src python3 -m pytest tests/test_qwen_seeded_width_masks.py tests/test_qwen_quality_search.py
```

Run the broader Qwen optimizer smoke suite with:

```bash
PYTHONPATH=src python3 -m pytest \
  tests/test_qwen_quality_search.py \
  tests/test_qwen_multi_objective.py \
  tests/test_qwen_candidate_materialization.py \
  tests/test_qwen_candidate_benchmark.py
```
