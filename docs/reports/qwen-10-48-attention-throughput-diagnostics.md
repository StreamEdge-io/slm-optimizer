# 10.48 Attention Finalist And Throughput Target Diagnostics

## Evidence Sources

This diagnostic compares the corrected structural-search validation jobs from issue 10.43 against the prior 10k throughput-oriented run:

| Run | Report |
| --- | --- |
| 10.43 smoke | `/home/streamedge/projects/slm-platform/job-results/qwen-issue401-smoke-500-64tok-p8-kd200-20260614162001.20260614162001/qwen-multi-objective-report.json` |
| 10.43 quality | `/home/streamedge/projects/slm-platform/job-results/qwen-issue401-quality-10000-64tok-p8-kd300-20260614185258.20260614185258/qwen-multi-objective-report.json` |
| Prior 10k comparison | `/home/streamedge/projects/slm-platform/job-results/qwen-tput-q10000-64tok-p8-20260613040556/qwen-multi-objective-report.json` |

## Findings

The missing attention finalists were not caused by absence of a materialization-safe attention catalog. The 10.43 jobs had uniform all-layer attention pruning enabled, local attention pruning disabled, GQA mode detected, one uniform attention choice generated, zero attention choices filtered, and 56 materializable attention units with `SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER=6`.

No attention candidate completed in any of the compared jobs. The smoke job sampled pure attention candidates, but all 26 samples were either rejected or pruned. The 10.43 quality job sampled 834 mixed MLP plus attention candidates, and all 834 were rejected or pruned. The prior 10k job sampled the single pure attention bundle heavily, but all 6,781 attention samples were rejected or duplicate-pruned.

The prior 1.20x throughput result was not an attention result. Its best materialized finalist was MLP-only: trial 6, `trial-0006-1391be0`, with depth layers 17,18,19,20 and MLP keep ratio 0.95. It reached 1.197912x throughput at 86.5555% quality retention.

The 10.43 quality run missed the throughput target because its best selected MLP recipe was less aggressive than the prior best. Its best finalist, trial 9, `trial-0009-465fe15`, used depth layers 22,23,24 and MLP keep ratio 0.99. It retained more quality, 92.1052%, but only reached 1.099697x throughput.

## Attention Candidate Outcomes

| Run | Attention form sampled | Samples | Completed | Failed/rejected | Pruned | Pareto finalists | Selected finalists | Materialized |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10.43 smoke | pure `self_attn`, `uniform_all_layer_attention` | 26 | 0 | 13 | 13 | 0 | 0 | 0 |
| 10.43 quality | `multiple`, `mixed` MLP plus attention | 834 | 0 | 407 | 427 | 0 | 0 | 0 |
| Prior 10k | pure `self_attn`, `uniform_all_layer_attention` | 6,781 | 0 | 84 | 6,697 | 0 | 0 | 0 |

The prior run's high attention sample count was mostly repeated sampling of the same single attention bundle. That produced duplicate pruning rather than useful NSGA-II pressure. The 10.43 quality run avoided repeated pure attention sampling but introduced mixed candidates that still never completed.

## Search And Finalist Comparison

| Metric | 10.43 smoke | 10.43 quality | Prior 10k comparison |
| --- | ---: | ---: | ---: |
| Trials | 500 | 10,000 | 10,000 |
| Completed trials | 251 | 5,326 | 2,543 |
| Failed trials | 64 | 498 | 528 |
| Pruned trials | 185 | 4,176 | 6,929 |
| Selection mode | throughput_first | throughput_first | throughput_first |
| Top-k finalists | 6 | 6 | 6 |
| Pareto finalists | 6 | 6 | 6 |
| Search parallelism | 8 | 8 | 8 |
| Search workers per GPU | 4 | 4 | 4 |
| Benchmark max new tokens | 64 | 64 | 64 |
| KD epochs | 200 | 300 | 300 |
| Width keep ratios | 0.95 | 0.99 | 0.95, 0.99 |
| Max groups per trial | 1 | 1 default, MLP 2, self-attn 1 | 2 default, MLP 2, self-attn 1 |
| Best finalist intervention | MLP; depth 24,25; keep 0.95; 28 groups | MLP; depth 22,23,24; keep 0.99; 56 groups | MLP; depth 17,18,19,20; keep 0.95; 56 groups |
| Best finalist retention | 99.0131% | 92.1052% | 86.5555% |
| Best finalist p95 latency | 1.335126 s | 1.326473 s | 1.262390 s |
| Best finalist throughput | 1.113978x | 1.099697x | 1.197912x |
| Best finalist tokens/sec | 96.491127 | 96.904419 | 101.919459 |

## Root Cause Assessment

The throughput miss is primarily search-space and selection pressure, not materialization behavior. All selected finalists in the 10.43 runs used structural tensor surgery and no dense fallback. Benchmark variance does not explain the miss: the prior run's best finalist had both higher relative throughput and higher absolute tokens/sec.

Attention was present and materialization-safe, but it was not a productive search dimension in these runs. There was only one pure uniform attention choice, so pure attention sampling cannot provide useful categorical diversity. Mixed MLP plus attention bundles were sampled in the quality run, but none passed far enough to become completed candidates.

The prior best result came from a more aggressive MLP-only region. The 10.43 quality run constrained width to keep ratio 0.99, which preserved more quality but did not remove enough work to reproduce the prior 1.20x throughput class.

## Recommendations

For the next quality run, restore the prior aggressive MLP recipe space while keeping structural-safe attention enabled:

| Setting | Recommended value |
| --- | --- |
| `SLM_QWEN_WIDTH_KEEP_RATIOS` | include `0.95,0.99`; consider `0.90` only if the quality gate permits lower retention |
| `SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET` | `mlp=2,self_attn=1` |
| `SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED` | `1` |
| `SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED` | `0` |
| `SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER` | `6` |
| `SLM_QWEN_FINALIST_SELECTION_MODE` | `throughput_first` |
| `SLM_QWEN_FINALIST_TOP_K` | `6` |
| `SLM_QWEN_PARETO_FINALIST_TOP_K` | `6` |

After issue 10.45 lands, use the saturated latency objective for the next quality run so the optimizer stops over-valuing quality above the configured target retention:

| Setting | Recommended value |
| --- | --- |
| `SLM_QWEN_OBJECTIVE_PRIORITY_MODE` | `quality_saturated_latency` |
| `SLM_QWEN_OBJECTIVE_QUALITY_TARGET_RETENTION` | `0.85` to `0.90` |
| `SLM_QWEN_OBJECTIVE_QUALITY_WEIGHT` | `1.0` |
| `SLM_QWEN_OBJECTIVE_LATENCY_WEIGHT` | `1.0` |

Add a follow-up implementation task if attention remains important as an independent intervention. The current pure attention search space has one materialization-safe choice, which is too small for NSGA-II to exploit as a categorical dimension. Either create more materialization-safe uniform attention variants or model attention as an explicit binary intervention combined with MLP recipes and report it separately.

## Validation

The counts and comparisons above were generated directly from the three JSON final reports listed in Evidence Sources. They satisfy the issue requirement to report attention catalog availability, attention attempt outcomes, finalist interventions, and the likely cause of the throughput miss.
