# Qwen Optimization Search Architecture

This document explains the Qwen optimization search process from structural width-group discovery through Optuna NSGA-II execution. It is the maintenance contract for changes that affect search-space construction, legality filtering, stratification, scoring, bundle creation, Optuna decision variables, adaptive search behavior, or search execution semantics.

## Version History

| Version | Date | Issue/PR | Author or change source | Summary | Affected optimization steps |
| --- | --- | --- | --- | --- | --- |
| 0.1 | 2026-06-07 | Issue #365 / implementation PR | Codex implementation from issue requirements | Initial architecture document and maintenance contract for Qwen optimization search. | 1-8 |
| 0.2 | 2026-06-11 | Issue #386 / implementation PR | Codex implementation from structural validation failure diagnosis | Documented global MLP structural recipes and the rejection of raw per-layer MLP choices under `hf_structural`. | 2-6 |
| 0.3 | 2026-06-15 | Issue #408 / PR #413 | Codex implementation from materialization replay requirements | Documented materialization replay semantics for completed-run report resolution, finalist re-selection, source trial artifacts, and source-model provenance. | 8 and reporting/materialization |
| 0.4 | 2026-06-15 | Issue #407 / PR #412 | Codex implementation from objective-priority controls | Documented objective priority modes, lean proxy quality scaling, and scoring of completed and pruned trials before Optuna/NSGA-II ranking and reporting. | 7-8 |
| 0.5 | 2026-06-17 | Issue #416 / PR #423 | Codex implementation from parallel per-trial materialization requirements | Documented that eligible Optuna search worker pools now support both `lean` and `per-trial` materialization while preserving lean resident evaluator reuse only inside lean workers. | 8 |
| 0.6 | 2026-06-18 | Issue #417 / PR #425 | Codex implementation from benchmark isolation requirements | Documented per-trial deployment benchmark isolation mode, deterministic sampling controls, CUDA device resolution, and applied/not-applied reporting semantics. | 8 and reporting |
| 0.7 | 2026-06-19 | Issue #436 / PR #440 | Codex implementation from split-aware tinyBenchmarks prompt requirements | Documented split-aware prompt resolution for quality proxy, KD, and benchmark inputs, including split lineage in reports and baseline reuse validation. | 8 and reporting |
| 0.8 | 2026-06-19 | Issue #437 / PR #439 | Codex implementation from deferred per-trial deployment benchmark requirements | Documented deferred per-trial deployment benchmark execution, temporary proxy objective latency, benchmark GPU assignment, and post-benchmark finalist/Pareto recomputation. | 8 and reporting |
| 0.9 | 2026-06-20 | Issue #443 / PR #444 | Codex implementation from benchmark microbatching requirements | Documented quality-proxy and generation benchmark prompt microbatching, shifted-label loss weighting, search latency semantics, and prompt-batch comparability for baseline reuse. | 8 and reporting |
| 1.0 | 2026-06-21 | Issue #449 / implementation PR | Codex implementation from per-trial materialized quality-gate requirements | Documented per-trial quality gate staging, post-KD materialized default behavior, masked-proxy telemetry, and per-trial artifact retention cleanup. | 8 and reporting/materialization |

## Scope

The current Qwen optimizer is a multi-objective search over candidate pruning recipes. By default, `objective_priority_mode=pareto` keeps the raw objective tuple:

```text
(benchmark_score, latency_p95_seconds)
```

Optuna maximizes `benchmark_score` and minimizes `latency_p95_seconds`. The production path uses Optuna's `NSGAIISampler`, where NSGA means Non-dominated Sorting Genetic Algorithm. NSGA-II maintains a population of candidate trials, ranks candidates by Pareto dominance, and uses crowding distance to preserve diversity along the quality-latency frontier.

When `objective_priority_mode=quality_saturated_latency`, the optimizer still collects and reports the raw benchmark and latency metrics, but it returns a transformed objective tuple to Optuna and NSGA-II:

```text
(objective_quality_score, objective_latency_score)
```

The quality component is saturated at:

```text
baseline_objective_quality_score * objective_quality_target_retention
```

and then multiplied by `objective_quality_weight`. The latency component is `latency_p95_seconds * objective_latency_weight`. This mode intentionally stops rewarding quality after the configured target retention is met, which lets latency dominate ranking among candidates that satisfy the quality floor. Reports and Pareto artifacts keep raw `benchmark_score` and `latency_p95_seconds` separate from `objective_quality_score` and `objective_latency_score` so dashboards and downstream analysis do not confuse transformed objective units with measured runtime latency.

The optimizer must generalize beyond one Qwen configuration. Model-specific facts such as Qwen GQA structure are used as legality checks, not as hard-coded preferences for good recipes. The search should discover useful patterns through measured quality and latency results while avoiding recipes that cannot produce real structural artifacts.

## Step 1: Structural Width-Group Discovery

Purpose: build the raw set of dependency-safe width groups that can be considered for width pruning.

Inputs:

- Qwen model configuration and loaded module shapes.
- Width targets such as `self_attn` and `mlp`.
- Runtime settings including `SLM_QWEN_WIDTH_TARGETS`, `SLM_QWEN_WIDTH_GROUP_DISCOVERY_MAX_WORKERS`, and `SLM_QWEN_WIDTH_GROUP_INCLUDE_WEIGHT_MAGNITUDE`.

Outputs:

- `qwen-width-pruning-group-map.json`.
- Group IDs, target family, layer index, group kind, channel indices, module-channel mappings, optional scores, and an artifact hash.

Important runtime settings:

- `SLM_QWEN_WIDTH_TARGETS`
- `SLM_QWEN_WIDTH_GROUP_DISCOVERY_MAX_WORKERS`
- `SLM_QWEN_WIDTH_GROUP_INCLUDE_WEIGHT_MAGNITUDE`
- `SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY`

Failure modes:

- Model loading fails before discovery.
- A target family has no discoverable groups.
- The group map is stale or does not match the model configuration.
- Optional score generation is requested but cannot produce scores.

Quality impact:

- Discovery defines the raw search universe. Missing legal groups can prevent the optimizer from finding good candidates.
- Overly broad discovery is acceptable only if later fast legality filters remove non-materializable choices before Optuna sees them.

## Step 2: Fast Legality Filtering

Purpose: remove choices that are invalid for the selected materialization policy before the expensive search starts.

Inputs:

- Raw width-group map.
- Materialization policy, currently `hf_structural` or `search_safe`.
- Attention-width feature flags such as `SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED` and `SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED`.
- Dense fallback policy through `SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK`.

Outputs:

- Filtered optimizer-facing width choices.
- `width_materialization_filter_summary` with raw, filtered, and excluded counts and skipped reasons.
- Generated globally balanced MLP choices and structural attention choices when enabled.

Important runtime settings:

- `SLM_QWEN_WIDTH_MATERIALIZATION_POLICY`
- `SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK`
- `SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED`
- `SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED`
- `SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER`

Failure modes:

- `hf_structural` filters all requested width choices.
- Per-layer MLP groups do not cover every layer with the same removed-channel count.
- Sparse attention choices are present without a structural attention path.
- GQA attention groups do not form complete materializable units.

Quality impact:

- Fast filtering prevents Optuna trials from wasting quality-gate and materialization time on recipes that cannot produce deployment-grade artifacts.
- `search_safe` can keep broader exploratory choices, but results that require dense fallback are not deployment-latency evidence.

Sparse attention heads are arbitrary subsets of attention heads within one or more layers. They are unsafe for structural GQA artifacts when they remove only part of a key/value sharing unit. Qwen uses grouped-query attention in the relevant configuration: multiple query heads share key/value projections. A materializable layer-local GQA attention choice must remove a complete KV-sharing unit so q, k, v, and o projection shapes remain consistent.

Global MLP choices are generated from discovered per-layer MLP channel groups by rank. A generated MLP choice expands into one concrete group per layer and removes the same number of intermediate channels from each layer, preserving the global `intermediate_size` field required by Hugging Face Qwen configs.

## Step 3: Width-Group Stratification

Purpose: organize legal groups into semantically useful buckets before catalog generation or sampling.

Inputs:

- Filtered width choices.
- Target family.
- Layer index.
- Optional score and score rank.
- Affected-channel count.
- Attention metadata such as uniform attention or layer-local GQA complete-KV-unit mode.

Outputs:

- Strata that can include target family, layer bucket, attention mode, score bucket, and affected-channel bucket.

Important runtime settings:

- `SLM_QWEN_WIDTH_GROUP_LAYER_MIN`
- `SLM_QWEN_WIDTH_GROUP_LAYER_MAX`
- `SLM_QWEN_WIDTH_GROUP_TARGETS`
- `SLM_QWEN_WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT`

Failure modes:

- Strata are too coarse and hide important differences.
- Strata are too fine and create many buckets with too little evidence.
- Layer range filters exclude all useful candidates.

Quality impact:

- Stratification gives NSGA-II reusable structure. It lets the optimizer learn that a family of choices is useful instead of treating every recipe as an unrelated string.

Layer bucket and layer index are related but not identical. Layer index is the exact transformer layer. Layer bucket is a coarse positional group such as early, middle, late, or global. Layer buckets let the search observe broad positional trends while preserving exact layer IDs in resolved recipes.

Score bucket groups choices by optional pre-search rank. Affected-channel bucket groups choices by the amount of structure removed, for example single, small, medium, or large. These buckets help separate tiny interventions from aggressive ones.

## Step 4: Optional Heuristic Scoring And Ranking

Purpose: use cheap pre-search signals to rank candidates before expensive quality evaluation.

Inputs:

- Discovered width groups.
- Static model weights or other local metadata.
- Settings such as `SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY=weight_magnitude` and `SLM_QWEN_WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET`.

Outputs:

- `score` and `score_rank` on width choices.
- Optional top-k filtering within target/layer buckets.

Important runtime settings:

- `SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY`
- `SLM_QWEN_WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET`
- `SLM_QWEN_WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED`

Failure modes:

- Scores are requested but absent.
- Scores become too influential and remove useful exploratory candidates.
- Static scores fail to predict actual quality-latency behavior.

Quality impact:

- Scores can exist before optimization because they are computed from model artifacts, not from trial outcomes.
- Scores should bias catalog ordering and candidate-pool bounds, not replace measured trial results.

## Step 5: Bounded Candidate Pool Selection

Purpose: keep the search space large enough to find useful recipes but small enough for a practical trial budget.

Inputs:

- Stratified legal width choices.
- Optional rank order.
- Catalog seed and per-stratum cap.
- Runtime defaults: seed `1347`, per-stratum cap `32`, ranked selection enabled.

Outputs:

- A deterministic candidate pool used for bundle creation.

Important runtime settings:

- `SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_SEED`
- `SLM_QWEN_WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT`
- `SLM_QWEN_WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED`

Failure modes:

- Per-stratum caps are too small and remove important candidates.
- Caps are too large and create a catalog that a 5000-trial job cannot cover well.
- Seeded order is not stable, making results hard to reproduce.

Quality impact:

- Bounded pools are a fast heuristic prefilter. They should use legality and cheap ranking, not hard-coded model-specific winning parameters.
- Seeded exploration is needed so unranked or lower-ranked strata still get representation.

## Step 6: Fully Realized Recipe Bundle Creation

Purpose: create concrete width recipes that can be sampled directly.

Inputs:

- Candidate pool from step 5.
- Width keep ratios.
- Global and per-target group caps, such as `SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL` and `SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET`.
- Overlap checks using expanded raw group IDs.
- Materialization policy.

Outputs:

- Fully realized recipe bundles with stable `width_recipe_bundle_id`.
- Concrete `width_group_choice_ids` and expanded `width_group_ids`.
- Bundle metadata: trait key, target family, layer bucket, attention mode, score bucket, affected-channel bucket, realized group count, scores, and score ranks.

Important runtime settings:

- `SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL`
- `SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET`
- `SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_TARGET`
- `SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP`

Failure modes:

- No eligible bundle exists for a requested target or width budget.
- Bundles contain overlapping groups.
- Bundles exceed per-target caps.
- A bundle uses a choice that was legal for search but not materializable under the current policy.

Quality impact:

- A candidate width group is one selectable structural unit. A fully realized recipe bundle is the complete set of units that will be applied in one trial.
- Bundles should be "greedy" only in the sense that generation fills a bounded valid catalog deterministically from high-priority and seeded candidates. Greedy catalog creation can fail if it overfills early strata and starves later strata, so catalog summaries and per-stratum limits must be monitored.

Example valid bundles:

- Global MLP bundle: `target=mlp`, `layer=global`, `attention=global_mlp`, `width_group_choice_ids=[global-mlp-rank1-channels-per-layer-1-...]`, `width_group_ids=[layer0-mlp-channel0, ..., layerN-mlp-channel0]`.
- GQA layer-local attention bundle: `target=self_attn`, `attention=gqa_layer_local_attention`, `width_group_choice_ids=[layer20.self_attn.gqa_kv_unit0]`, `width_group_ids=[layer20-attn-head0, layer20-attn-head1]`.

Example invalid bundles:

- Per-layer MLP bundle that removes `layer20-mlp-channel0` without removing the same channel count from every other layer.
- Sparse GQA bundle that removes only `layer20-attn-head0` when that head shares KV projections with another query head.
- Mixed bundle with the same expanded raw group selected through both a uniform attention choice and a layer-local choice.
- `self_attn` bundle when per-target cap is `self_attn=0`.

## Step 7: Stable Categorical Optuna NSGA-II Search Variables

Purpose: expose choices to Optuna in a way that preserves categorical meaning and keeps each parameter's value space stable.

Inputs:

- Depth search settings.
- Width keep ratio settings.
- Fully realized recipe catalog.
- Hierarchical trait metadata.

Outputs:

- Stable categorical variables such as `width_target_family`, `width_recipe_trait_key`, and trait-scoped `width_recipe_bundle_id`.
- Resolved candidate params with exact `width_group_ids`.

Important runtime settings:

- `SLM_QWEN_WIDTH_GROUP_SEARCH_MODE`
- `SLM_QWEN_WIDTH_KEEP_RATIOS`
- `SLM_QWEN_WIDTH_KEEP_RATIOS_BY_TARGET`
- `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHTS_ENABLED`

Failure modes:

- Dynamic categorical value spaces reuse the same parameter name with different choices across trials.
- Integer indexes are used as surrogates for nominal choices and mislead the sampler about ordering.
- One flat `recipe_id` categorical becomes too large for NSGA-II to learn useful structure.

Quality impact:

- Nominal categorical semantics matter because width groups and bundles are labels, not ordered numeric values. `bundle_9` is not "near" `bundle_10`.
- Indexed surrogate sampling is useful as an emergency stability pattern, but it is insufficient long-term because it hides nominal identity behind arbitrary integer order.
- Flat recipe IDs are weak for very large catalogs because NSGA-II cannot easily preserve or recombine useful structure across unrelated labels.
- Hierarchical categorical traits help by giving the genetic search stable higher-level building blocks, such as target family or attention mode, while the bundle ID records the exact recipe.

## Step 8: NSGA-II Optimization Execution

Purpose: evaluate candidates and evolve toward the Pareto frontier.

Inputs:

- Stable search-space variables.
- Optuna `NSGAIISampler`.
- Trial count, population size, seed, and storage configuration.
- Quality evaluator, materialization policy, adaptive reject/search states, and latency benchmark settings.

Outputs:

- Completed, failed, and pruned trial records.
- Pareto frontier and finalist selection.
- MLflow runs, JSON/CSV reports, Prometheus textfile metrics, and candidate artifacts.

Important runtime settings:

- `SLM_QWEN_MULTI_TRIALS`
- `SLM_QWEN_OPTUNA_STORAGE_URL`
- `SLM_QWEN_SEARCH_PARALLELISM`
- `SLM_QWEN_SEARCH_GPU_DEVICES`
- `SLM_QWEN_OBJECTIVE_PRIORITY_MODE`
- `SLM_QWEN_OBJECTIVE_QUALITY_TARGET_RETENTION`
- `SLM_QWEN_OBJECTIVE_QUALITY_WEIGHT`
- `SLM_QWEN_OBJECTIVE_LATENCY_WEIGHT`
- `SLM_QWEN_ADAPTIVE_REJECT_LEARNING_ENABLED`
- `SLM_QWEN_ADAPTIVE_REJECT_PRUNING_ENABLED`
- `SLM_QWEN_BENCHMARK_ISOLATION_MODE`
- `SLM_QWEN_BENCHMARK_ISOLATION_INTERVAL_TRIALS`
- `SLM_QWEN_BENCHMARK_ISOLATION_SAMPLE_RATE`

Failure modes:

- Trial budget is too small relative to catalog size.
- Population size is too small for the number of useful strata.
- Objective noise causes NSGA-II to preserve poor candidates or discard promising families.
- Quality-gate rejects dominate a region before enough successful samples exist.
- Runtime failures are misclassified as search evidence.

Quality impact:

- NSGA-II can succeed when the catalog has reusable structure, enough population diversity, and enough trials to revisit promising regions.
- NSGA-II can fail when the catalog is effectively random labels, when half the catalog is never sampled in a fixed trial budget, or when legal but poor candidates dominate early generations.

Parallel search execution:

- The search worker pool is used when Optuna is enabled, `SLM_QWEN_SEARCH_GPU_DEVICES` contains one or more devices, the effective search parallelism for the trial count is greater than 1, and the default `run_tinybenchmarks` runner is in use.
- Both `materialization_policy=lean` and `materialization_policy=per-trial` can use this worker pool. The coordinator performs the width-pruning preflight before dispatch, then schedules Optuna trial params to workers assigned from `search_gpu_devices`.
- Each search worker sets `CUDA_VISIBLE_DEVICES` to its assigned search GPU before executing the trial path and restores the previous value when the worker exits. Worker assignment metrics and logs continue to identify worker index, GPU device, start time, end time, and worker wall-clock seconds.
- Lean workers initialize and reuse a resident quality evaluator inside each worker process so multiple trials on the same worker can share the loaded lean evaluator. The coordinator does not keep a resident lean evaluator for parallel lean search.
- Per-trial workers do not instantiate the lean resident evaluator. They execute the normal per-trial lifecycle independently with `resident_quality_evaluator=None`, so per-trial materialization, benchmarking, KD, and tinyBenchmarks behavior remains owned by each trial run.
- Deterministic non-Optuna search remains serial through the coordinator path. Parallel search dispatch is an Optuna execution behavior, not a separate runtime flag.

Prompt split resolution:

- Before baseline reuse, search execution, replay materialization, or finalist benchmarking use prompt-dependent metrics, the optimizer resolves prompt inputs through `SLM_QWEN_PROMPT_SOURCE`.
- `prompt_source=prompt_file` keeps the historical single prompt file behavior. The normalized prompt file supplies the quality proxy prompts and also provides KD and benchmark prompts unless those split-specific files are configured.
- `prompt_source=tinybenchmarks` builds deterministic `quality_proxy`, `kd`, and `benchmark` prompt splits from the configured tinyBenchmarks datasets, dataset weights, split ratios, seed, version, and optional source file.
- The quality proxy split feeds search quality scoring through `heldout_prompts`. The KD split feeds finalist or per-trial KD recovery. The benchmark split feeds search/deployment latency benchmarking and baseline benchmark comparability checks.
- Split metadata is written to `qwen-prompt-split-manifest.json`, run parameters, MLflow summary params, and final reports. The recorded lineage includes prompt source, split datasets, dataset weights, split ratios, split seed/version/source file, split counts, split counts by dataset, eligible counts by dataset, and KD/benchmark prompt count/hash values.
- Baseline reuse treats benchmark prompt count and hash as part of the reusable baseline contract. A skipped baseline may only be reused without warning or failure when the current job and source baseline use the same normalized benchmark prompt set.
- When `prompt_source` is not `prompt_file`, stale `SLM_QWEN_HELDOUT_PROMPT_FILE` values are cleared from downstream quality-search configs after split resolution so the resolved split, not an unrelated file, controls search quality prompts.
- Replay resolves prompt splits before materialization so replay benchmarks do not inherit an empty dataclass default prompt tuple.

Prompt microbatching:

- `SLM_QWEN_QUALITY_PROXY_BATCH_SIZE` controls held-out quality-proxy prompt batching during search. The proxy loss is aggregated by shifted valid-label token count, matching causal language-model next-token loss semantics instead of weighting each microbatch equally.
- `SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE` controls prompt batching for Qwen generation latency benchmarks. The default is `1`, which records latency semantics as `per_prompt_generation_complete`. Values above `1` record `per_microbatch_generation_complete` because each latency sample is the completion time for a prompt microbatch, not a single prompt.
- Search latency rows must carry the semantics measured by the quality-search path into multi-objective JSON, CSV, Markdown, MLflow, and Prometheus artifacts. This keeps masked search-proxy latency distinguishable from deployment benchmark latency when prompt batching changes.
- Baseline reuse treats the benchmark prompt batch size as part of the benchmark equivalence contract. A reused baseline benchmark is valid only when prompt identity, max tokens, benchmark iterations, torch dtype, device semantics, and prompt batch size are compatible with the current run.

Deferred per-trial deployment benchmarking:

- `SLM_QWEN_PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE` controls when deployment latency is measured for `materialization_policy=per-trial`. The supported modes are `deferred`, `inline`, and `disabled`; the default is `deferred`.
- In deferred mode, the search trial still materializes and quality-scores an accepted candidate, but it does not immediately run the deployment benchmark in the search worker loop. This keeps the expensive deployment latency phase batchable after search.
- While deployment benchmarks are deferred, `SLM_QWEN_DEFERRED_BENCHMARK_OBJECTIVE_LATENCY_SOURCE` chooses the temporary latency objective used by Optuna. `search_proxy` uses the masked search latency and `placeholder` uses the failed-trial latency sentinel until the deferred benchmark phase replaces it.
- `SLM_QWEN_PER_TRIAL_OPTIMIZER_LATENCY_SOURCE=materialized_probe` adds a hybrid deferred mode: after materialization, optional KD, and the materialized quality gate, the trial runs a lightweight latency probe against the actual materialized artifact and returns that p95 latency to Optuna while the full deployment benchmark remains deferred. `search_proxy` is the default for backward compatibility.
- Materialized probe fidelity is controlled by `SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_ITERATIONS`, `SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_WARMUP_ITERATIONS`, and `SLM_QWEN_MATERIALIZED_PROBE_MAX_NEW_TOKENS`. When unset, these inherit the effective search benchmark settings.
- After search ranking is initially computed, the deferred deployment benchmark phase benchmarks all completed deferred per-trial candidates, updates deployment latency/throughput metrics, records benchmark contracts, and then recomputes Pareto membership, retained Pareto finalists, extra finalists, and ranked report annotations from the post-benchmark results.
- Deferred benchmark results can fail a candidate. Failed candidates must not remain marked as Pareto or finalists after the recomputation step.
- `SLM_QWEN_BENCHMARK_GPU_DEVICES` and `SLM_QWEN_BENCHMARK_MAX_PARALLELISM` control the deferred benchmark worker pool. Parallel workers pin `CUDA_VISIBLE_DEVICES` to their assigned benchmark GPU; serial deferred runs use the first configured benchmark GPU when one is configured, so one-candidate runs preserve the same GPU assignment semantics.
- Reports, MLflow, and CSV artifacts expose per-trial deferred benchmark state through `per_trial.deployment_benchmark.*` metrics and `benchmark_gpu_device` fields so operators can distinguish search-proxy latency from measured deployment latency.

Per-trial materialized quality gates:

- `SLM_QWEN_PER_TRIAL_QUALITY_GATE_STAGE` controls where per-trial quality acceptance is enforced. Supported values are `masked_proxy`, `post_materialization`, `post_kd_materialized`, and `disabled`.
- The empty default is policy-aware: `lean` keeps historical `masked_proxy` behavior, while `per-trial` resolves to `post_kd_materialized`. This prevents per-trial structural candidates from being rejected solely by the masked proxy before tensor surgery and KD have run.
- The masked proxy is still always measured and reported. Metrics such as `quality.proxy.accepted`, `quality.proxy.loss_regression`, and `per_trial.quality_gate.masked_proxy_rejection_deferred` distinguish proxy diagnostics from the final materialized quality decision.
- In `post_materialization`, the candidate is structurally materialized before heldout loss is evaluated against the configured quality gate. In `post_kd_materialized`, KD runs first and the KD-updated materialized candidate is evaluated. `disabled` skips hard quality gating while preserving telemetry.
- Per-trial reports and summary metrics record the configured stage, materialized gate application count, materialized quality rejections, and non-retained local artifact deletion count. After deferred deployment benchmarking and final ranking, only selected top-k or retained Pareto per-trial artifacts remain marked as retained; local materialization directories for non-retained candidates are deleted.

Benchmark isolation controls:

- Per-trial deployment benchmarks can request isolation with `SLM_QWEN_BENCHMARK_ISOLATION_MODE`. The canonical mode values are `none`, `cache_clear`, and `full_unload`; accepted aliases are normalized before reporting.
- The default `none` mode leaves benchmark execution on the cheap path and records no per-trial isolation application.
- `cache_clear` performs CUDA allocator cleanup and a short CUDA warmup before the deployment benchmark only when the benchmark device resolves to CUDA. It does not allocate a CUDA warmup tensor for explicit CPU benchmarks or CPU-only `device=auto` smoke runs.
- `full_unload` preserves the strongest per-trial isolation behavior by adding host garbage collection before the CUDA cache cleanup path, but it is still reported as applied only when CUDA cleanup can run.
- `SLM_QWEN_BENCHMARK_ISOLATION_INTERVAL_TRIALS` and `SLM_QWEN_BENCHMARK_ISOLATION_SAMPLE_RATE` deterministically sample which per-trial deployment benchmarks request isolation for a given run ID and trial number.
- Reports, MLflow, and Prometheus separate configured mode from application. They record the canonical configured mode plus per-trial `benchmark.isolation.applied`, `benchmark.isolation.cache_clear`, and `benchmark.isolation.full_unload` metrics so CPU-only or CUDA-unavailable runs do not inflate applied isolation counts.

Objective priority impact:

- In `pareto` mode, completed and pruned trials are scored with the raw `(benchmark_score, latency_p95_seconds)` tuple before Optuna ranking, reporting, and MLflow logging.
- In `quality_saturated_latency` mode, completed and pruned trials are scored with the saturated weighted objective tuple before Optuna ranking, reporting, and MLflow logging.
- Lean search uses a proxy baseline quality score of `1.0` until a finalist has final TinyBenchmarks. After final TinyBenchmarks are available, finalist rescoring refreshes objective metrics and MLflow tags using the real baseline scale.
- Persistent Optuna studies store an objective configuration signature that includes the priority mode, materialization policy, and for `quality_saturated_latency`, the target retention, quality weight, latency weight, and baseline quality scale. Resume is rejected when the stored signature is incompatible with the requested run configuration.
- Replay hydrates objective settings and objective scores from the source report before selection and materialization so replay uses the same ranking semantics as the original run.

The current Qwen multi-objective path uses a small bounded population relative to trial count. Population size controls how many candidates participate in each generation. With a population of 8 and 5000 trials, the sampler can run many generations but only sees recipes it actually samples. If the catalog contains 10000 recipe bundles and the job runs 5000 trials, at least half the catalog will never be directly evaluated. Which unseen candidates are skipped is influenced by the sampler and seed; it is not proof that skipped candidates are bad.

## Materialization Replay Path

Purpose: start from a completed Qwen multi-objective run and materialize finalists without running a new Optuna search.

Inputs:

- A completed source report named `qwen-multi-objective-report.json`.
- Source priority configuration that resolves the report from MLflow, a job output directory, or a fallback order between those sources.
- Replay selection mode: explicit trial numbers or the same heuristic finalist selection path used by normal reports.
- Current replay run settings for finalist counts, materialization, benchmarking, KD, output location, and allowed user overrides.

Outputs:

- A new replay report with `stop_reason=replay_materialization_complete`.
- Replay metadata that records source type, source report path, source run ID, selected trial numbers, source config warnings, user overrides, baseline decision, source model ID, requested model ID, and effective model ID.
- Materialized finalist artifacts, benchmark reports, MLflow summary artifacts, and runbook-visible provenance.

Replay deliberately bypasses steps 1-8 search execution. It does not create new candidate recipes, update the Optuna study, or treat replay results as fresh search evidence. Instead, it loads completed source trials from the resolved report, re-selects finalists from those trials, and materializes the selected recipes.

Source resolution is part of replay semantics. When MLflow is the resolved source, replay downloads the selected trial quality artifacts from MLflow and must not silently use a configured local job directory as the source artifact root. When a job directory is the resolved source, replay copies the selected trial quality directories into the replay output before materialization so the source job is not mutated.

The effective replay materialization config uses the source report's base model identity when available. This prevents a replay job launched with a different default `--model-id` from materializing copied source trial metadata against the wrong model. The replay report keeps both `requested_model_id` and `effective_model_id` so intentional user overrides and source-derived behavior remain auditable.

Failure modes:

- Neither MLflow nor the configured job directory contains the required source report.
- Explicit trial numbers are missing, not complete, or lack materialization parameters.
- Required source quality artifacts cannot be downloaded or copied for selected trials.
- Source run parameters are missing or malformed, especially source model identity.
- User overrides make the source recipe incompatible with the replay materialization policy.

Quality impact:

- Replay is useful for changing finalist selection counts, benchmarking/KD settings, or explicitly materializing known trial numbers without spending another search budget.
- Replay does not improve the Pareto frontier by itself. It can reveal deployment performance for existing trials, but any new optimization learning must come from a separate search run.

## 5000-Trial / 10000-Recipe Examples

Successful case:

- The catalog has 10000 bundles, but traits divide it into meaningful groups.
- Early trials find that middle-layer MLP small-channel bundles retain quality and improve latency.
- NSGA-II preserves those traits, recombines them with adjacent layer buckets and keep ratios, and explores enough nearby bundles to improve the Pareto frontier.
- The final 5000 trials do not cover every recipe, but they cover enough useful regions to produce strong finalists.

Failing case:

- The catalog is a flat list of 10000 opaque recipe IDs.
- Early random samples overrepresent high-reject attention choices.
- NSGA-II has little structure to recombine, so later generations keep sampling labels with weak relation to prior outcomes.
- Good attention or MLP bundles exist but are never sampled because the fixed 5000-trial budget covers only part of the catalog.

Mixed case:

- Trait-level structure is useful, but the population is too small relative to the number of high-value strata.
- NSGA-II learns a few good families but loses diversity and converges too early.
- Increasing catalog quality, reducing catalog size, or increasing population size can help more than simply increasing trial count.

## Default Tuning Guidance

Use these as starting defaults, not model-specific constants:

- Catalog mode: keep `structured` unless a run is explicitly validating `prefiltered_categorical_bundles`.
- Bundle seed: `1347` for repeatability.
- Diagnostic catalog target: `2000` to `5000`.
- Longer search catalog target: `10000` to `25000` after diagnostics confirm legal bundle diversity.
- Hard cap: `50000`.
- Per-stratum cap: `16` to `64`, with `32` as the default.
- Ranked selection: enabled when trustworthy scores exist; disable it when static scores are absent or suspected to overfit.
- 5000-trial jobs: keep catalog size close enough that important strata receive repeated samples. A 10000-bundle catalog can still work if traits are meaningful, but the job will not evaluate every bundle.
- Population size: increase when there are many meaningful strata and diversity is collapsing; keep it modest when trial count is low because large populations delay generational pressure.

## Operating And Maintenance Contract

Every optimization change should update this document when it changes any step in the eight-step process. The version table entry should name the issue and PR, summarize the behavioral change, and list the affected steps.

When reviewing changes, check:

- Whether new search variables preserve categorical semantics.
- Whether legality checks happen before Optuna sees invalid choices.
- Whether materialization policy is reflected in the search space, reports, and runbooks.
- Whether reported `width_group_ids` are the concrete deployed intervention.
- Whether adaptive search feedback is using true quality/search evidence rather than runtime infrastructure failures.
- Whether catalog size and population-size guidance still match observed job behavior.
