# Qwen Optimization Dashboard

Issue #140 provisions a Grafana dashboard for Qwen optimization progress and health during smoke and soak runs.

## Dashboard

Manifest:

```bash
infra/k3s/monitoring/grafana-qwen-optimization-dashboard.yaml
```

Dashboard UID:

```text
qwen-optimization-health
```

The dashboard uses toaster's existing observability sources:

- Prometheus for Kubernetes, Kueue, and DCGM GPU metrics
- Loki for Qwen pipeline logs and JSON metric payloads
- MLflow links and artifact URI log panels where practical

## Panels

The dashboard covers:

- model quality: heldout loss, perplexity, best/current loss regression
- candidate progress: candidate count, pass/fail signals, pipeline stage progress, and the current optimization stage
- search metrics: trial volume, unique and duplicate recipes, finalist/materialization/calibration counts, failures, quality-gate rejects, generation-complete latency, token-budget context, run duration, exit health, and disk guardrails
- adaptive reject learning: learning/pruning flags, quality-gate rejects observed by the learner, biased/pruned region counts, reject-rate risk by depth and width region, and highest-risk region samples/rejects/actions
- adaptive search weights: model-local depth/width sampling weights learned from reward, reject, coverage, and uncertainty evidence
- candidate performance: latency p95 and throughput
- Qwen KD: mode, device strategy, teacher/student placement, loss progress, duration, teacher-logit transfer p95/count/bytes, CUDA peer access, and KD memory peaks
- resource health: GPU utilization and framebuffer memory
- cluster health: pod phase, job duration, Kueue admission state
- failures: failure modes, tracebacks, CUDA/load errors
- MLflow links and candidate artifact URIs

## Search Prometheus Panels

The Search Metrics section reads gauges emitted by the optimizer Prometheus textfile report, normally written as `qwen-optimizer-metrics.prom` under the configured output directory. The k3s job mounts that output path for collection by the node/textfile collector.

Use these panels to confirm whether the search is making forward progress:

- `Search Volume Counts`: total trials, unique candidates, duplicate candidates, duplicate-pruned candidates, and pruned candidates.
- `Search Candidate Outcomes`: finalists, materialized finalists, calibrated finalists, failed trials, quality-gate rejects, and benchmark worker failures.
- `Search Space Efficiency`: unique candidate rate, duplicate-pruned rate, completed/unique rate, estimated effective recipe count, and the search-space efficiency warning flag.
- `Generation-Complete Latency P95`: p95 full-generation latency by source and candidate, with legends such as `search p95 @ 64 max tokens`.
- `Generation Max Tokens Context`: effective generated-output `max_tokens`, benchmark iteration count, and source context for latency samples.
- `Generation Throughput`: tokens/sec by latency source and token budget.
- `Generation Latency By Token Budget`: all generation-complete latency quantiles with `latency_source`, `quantile`, and `max_tokens` labels.
- `Trial Failure Classifications`: normalized failure counts grouped by `category` and `classification`.
- `Search Exit Health`: optimizer exit code plus classified and unclassified failures that contributed to the exit decision.
- `Disk Guardrails`: free disk GB next to the configured minimum free disk GB.
- `Trial Milestones And Checkpoints`: per-trial finalist/materialized/calibrated/checkpoint flags plus checkpoint attempts and retained checkpoints.

For quality runs, a high `duplicate-pruned rate` means the configured trial count is consuming repeated recipes instead of evaluating new candidates. The optimizer also emits a search-space efficiency warning when duplicate-pruned rate is high, the recipe-bundle target was missed, or the estimated recipe capacity is low relative to the requested trial count.

## Adaptive Reject Learning Panels

The Adaptive Reject Learning section uses the metrics introduced by issue #345. Boolean-like fields render as `True` or `False` rather than raw `0` or `1`.

Interpretation:

- `Adaptive Reject Learning Flags` shows whether the learner is enabled and whether high-confidence regions can be hard-pruned.
- `Adaptive Reject Summary` shows quality-gate rejects observed by the learner and how many regions are currently biased or pruned.
- `Adaptive Reject Depth Risk` ranks depth-layer and depth-bucket regions by reject rate.
- `Adaptive Reject Width Risk` ranks width-group id, width-group layer, and width target family regions by reject rate.
- `Adaptive Reject Highest-Risk Regions` shows samples, rejects, reject-rate confidence, and applied `bias` or `prune` actions for the highest-risk regions. Treat small-sample high rates as leads for inspection; the learner only acts after the configured minimum sample count and confidence threshold are met.

## Adaptive Search Weight Panels

The Adaptive Search Weight panels use the model-general weighting metrics from issue #351. These panels show what the optimizer learned during the current run; they do not encode Qwen-specific layer or target-family rules.

Interpretation:

- `Adaptive Search Weight Summary` shows whether soft weighting is enabled and how many regions are currently observed, damped, or boosted.
- `Adaptive Search Depth Weights` shows learned weights for `depth_removed_count`, `depth_bucket`, and `depth_layer` regions. A lower weight means current run evidence reduced sampling pressure; it does not mean the layer is globally invalid for other models.
- `Adaptive Search Width Weights` shows learned weights for `width_keep_ratio`, `width_target_family`, and `width_group_layer` regions.
- Compare these panels with adaptive reject risk and finalist quality. High-reject but high-reward regions should remain explorable; low-reward, high-reject regions should gradually damp after enough samples.

## Apply

```bash
kubectl apply -f infra/k3s/monitoring/grafana-qwen-optimization-dashboard.yaml
```

## Validate

```bash
scripts/k3s/validate-qwen-optimization-dashboard-toaster.sh
```

The validation script:

- applies the dashboard ConfigMap
- port-forwards Prometheus, Grafana, and Loki
- confirms the dashboard loads by UID
- queries DCGM GPU utilization and framebuffer memory
- queries pod phase and Kueue admission metrics
- queries Loki for Qwen optimization stage logs, including `qwen_optimizer_stage` and `qwen_width_pruning_discovery` JSON events
- confirms the dashboard JSON includes the Search Metrics and Adaptive Reject Learning Prometheus panels

To capture evidence under `/tmp`:

```bash
K3S_QWEN_DASHBOARD_EVIDENCE_DIR=/tmp/slm-optimizer-issue-140-dashboard \
  scripts/k3s/validate-qwen-optimization-dashboard-toaster.sh
```

During a live smoke or soak run, the Loki panels update from Qwen optimizer logs while the Prometheus/DCGM panels show pod, queue, and GPU resource activity.

## Validation Evidence

For the #140 implementation branch:

- `python3 -m unittest tests/test_qwen_optimization_dashboard.py` passed.
- `bash -n scripts/k3s/validate-qwen-optimization-dashboard-toaster.sh` passed.
- Dashboard JSON parses successfully from the Kubernetes ConfigMap.
- `kubectl apply --dry-run=server -f infra/k3s/monitoring/grafana-qwen-optimization-dashboard.yaml` returned `configmap/grafana-dashboard-qwen-optimization created (server dry run)`.
- Live toaster validation applied the ConfigMap, loaded Grafana dashboard UID `qwen-optimization-health`, queried Loki successfully, and confirmed Prometheus DCGM metrics for the GT 1030 and two TITAN RTX devices.
- The dashboard uses only the existing `prometheus` and `loki` Grafana data source UIDs and includes DCGM, Kubernetes, Kueue, Qwen quality, benchmark, failure, and MLflow/artifact panels.
