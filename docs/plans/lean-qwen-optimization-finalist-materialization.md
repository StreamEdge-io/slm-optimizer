# Lean Qwen Optimization And Finalist Materialization

Epic: [#154 EPIC 10: Lean Qwen Optimization And Finalist Materialization](https://github.com/StreamEdge-io/slm-optimizer/issues/154)

## Summary

This plan captures the storage-safe operating model for Qwen optimization on toaster k3s. The optimizer should default to lean optimization: Optuna trials store candidate recipes and metrics during search, then only selected finalists are materialized into deployable artifacts. Latency calibration runs after finalist selection and before final reports close.

The existing per-trial materialization behavior remains available as an explicit compatibility and debugging mode, but it should no longer be the default because it can exhaust disk space and trigger `KubeletHasDiskPressure`.

## Problem

Materializing every trial model during multi-objective Qwen optimization consumes too much local storage. During toaster validation, this caused pods to become stuck in Pending because kubelet reported disk pressure. The optimizer needs to preserve real candidate search, MLflow lineage, and deployable finalist artifacts without retaining a full model directory for every trial.

## Decision

- Default materialization policy: `lean`.
- Lean trial behavior: store recipe, search metrics, quality metrics, tinyBenchmarks score, proxy latency, failure state, and finalist status.
- Finalization behavior: select finalists after search, materialize finalists, benchmark deployable artifacts, and retain only finalist artifacts.
- Compatibility behavior: preserve `per-trial` materialization as an explicit mode for debugging and regression comparison.
- Calibration behavior: enabled by default after finalist selection and before final reports close.
- Latency claims: deployment latency claims require materialized finalist benchmarks. Search latency is a proxy unless calibration shows it is reliable for the current run shape.

## Planned Interfaces

- `--materialization-policy lean|per-trial`
- `--disable-latency-calibration`
- `--latency-calibration-count`
- `--finalist-top-k`
- `--min-free-disk-gb`
- `SLM_QWEN_MATERIALIZATION_POLICY=lean`
- `SLM_QWEN_LATENCY_CALIBRATION_ENABLED=1`
- `SLM_QWEN_LATENCY_CALIBRATION_COUNT=3`
- `SLM_QWEN_FINALIST_TOP_K=3`
- `SLM_QWEN_MIN_FREE_DISK_GB=50`

## Calibration Flow

Calibration occurs after Optuna search completes and after finalists are selected. It runs before aggregate reports close so the final report can distinguish proxy search latency from measured deployment latency.

Default calibration includes all finalists first. If fewer candidates are needed to reach the configured calibration count, representative non-finalists may be temporarily materialized to estimate proxy error. Calibration materializes one candidate at a time. Finalist artifacts are retained; non-finalist calibration artifacts are deleted after benchmarking.

Calibration metrics should include:

- Search/proxy latency.
- Deployment latency.
- Proxy error in seconds.
- Proxy error percentage.
- Proxy rank correlation when enough samples exist.

## Storage Safety

Lean optimization should retain only finalist model artifacts. Non-finalist trials keep recipes, metrics, and reports. Non-finalist calibration candidates are temporary and must be deleted after benchmarking.

The implementation should add a default free-disk guard of `50 GiB` through `SLM_QWEN_MIN_FREE_DISK_GB=50`, fail early with a clear diagnostic when storage is below threshold, and clean temporary materialization directories on success and failure.

Previous toaster optimization tests may have left materialized model artifacts behind. [#163](https://github.com/StreamEdge-io/slm-optimizer/issues/163) tracks the operational cleanup of those prior artifacts, including inventory, safe deletion, disk evidence, and runbook updates.

## Issue Breakdown

- [#155 10.1 Add lean Qwen optimization materialization policy](https://github.com/StreamEdge-io/slm-optimizer/issues/155)
- [#156 10.2 Persist trial recipes and finalist selection metadata](https://github.com/StreamEdge-io/slm-optimizer/issues/156)
- [#157 10.3 Materialize only finalist Qwen candidates](https://github.com/StreamEdge-io/slm-optimizer/issues/157)
- [#158 10.4 Add default latency calibration workflow](https://github.com/StreamEdge-io/slm-optimizer/issues/158)
- [#159 10.5 Add disk-pressure guards and cleanup](https://github.com/StreamEdge-io/slm-optimizer/issues/159)
- [#160 10.6 Update MLflow reports and observability for lean optimization](https://github.com/StreamEdge-io/slm-optimizer/issues/160)
- [#161 10.7 Add external S3-compatible artifact storage support](https://github.com/StreamEdge-io/slm-optimizer/issues/161)
- [#163 10.8 Clean up materialized models from previous toaster optimization tests](https://github.com/StreamEdge-io/slm-optimizer/issues/163)

## Documentation Expectations

Every implementation issue must determine whether runbook or operational documentation updates are necessary. If documentation is needed, the implementation must update or create the appropriate runbook. If no documentation change is needed, the PR must explicitly state why.

Expected documentation surfaces include:

- `docs/runbooks/qwen-multi-objective-tinybenchmarks.md`
- `docs/runbooks/qwen-optimization-soak.md`
- `docs/runbooks/qwen-candidate-materialization.md`
- Any new focused runbook needed to keep operator instructions clear.

## Deferred Work

[#161](https://github.com/StreamEdge-io/slm-optimizer/issues/161) tracks first-class external S3-compatible artifact storage support and is labeled `on-hold`. Existing support is partial through `artifact_root`, MLflow S3 settings, and toaster-local MinIO. This deferred issue should not be implemented until the `on-hold` label is removed.

## Validation Expectations

Implementation work should include:

- Unit coverage for materialization policy selection, finalist selection, recipe persistence, calibration sample selection, cleanup, and disk guards.
- Report fixture coverage showing recipe-only trials with no artifact URI.
- Toaster smoke evidence showing lean runs avoid per-trial model artifacts.
- MLflow evidence showing trial recipes, finalists, calibrated candidates, and retained artifact URIs.
- Disk evidence before and after a low-count lean run.
