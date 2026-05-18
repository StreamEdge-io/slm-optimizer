# Optuna multi-objective NAS runbook

Issue #57 introduces the Optuna NAS primitive for the v5 optimization loop. The implementation lives in `src/slm_optimizer/optimization/nas.py` and is intentionally stacked on #56 because it consumes the pruning and KD surfaces introduced by #55 and #56.

## Study Contract

`create_optuna_study()` creates the real study with:

- `directions=["maximize", "minimize"]`
- `NSGAIISampler(population_size=<configured>, seed=<configured>)`
- PostgreSQL-backed storage through `NASConfig.storage_url`

Install the optional runtime dependencies before creating a real Optuna study:

```bash
python -m pip install '.[nas]'
```

The default storage URL is a Kubernetes-safe placeholder:

```text
postgresql://$(OPTUNA_POSTGRES_USER):$(OPTUNA_POSTGRES_PASSWORD)@postgresql.slm-training.svc.cluster.local:5432/optuna
```

Provide the actual value through environment-specific configuration or a Kubernetes Secret. Do not commit concrete database passwords.

## Search Space

`sample_search_space()` samples the v5 development variables:

- pruning: `width_pruning_ratio`, `depth_pruning_count`
- KD: `kd_temperature`, `kd_alpha`, `kd_loss_config`
- calibration: `calibration_dataset`
- layer alignment: `layer_alignment`
- runtime: `runtime_batch_size`
- quantization and precision: `quantization`, `precision`

Development search excludes FP8. `SearchSpaceConfig(quantization=(..., "fp8"))` raises because FP8 is deferred to Phase 6 p5/H100 hardware.

## Smoke Validation

`run_nas_smoke()` runs a deterministic local study without requiring Optuna or PostgreSQL. It records three completed trials plus a simulated failed worker trial, computes the Pareto frontier for `benchmark_score` maximization and `latency_p95` minimization, and emits dashboard-shaped records.

```bash
python -m unittest tests/test_nas.py
```

The smoke output validates that failed trials remain recorded without corrupting completed trial state or the Pareto frontier.

## Dashboard Export

`export_pareto_dashboard_records()` emits one record per Pareto point with:

- `study_name`
- `trial_number`
- `benchmark_score`
- `latency_p95`
- `artifact_uri`
- sampled `params`

These records are shaped for later Optuna Experiment Dashboard export or MLflow artifact persistence.
