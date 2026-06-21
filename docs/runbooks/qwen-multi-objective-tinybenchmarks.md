# Qwen multi-objective tinyBenchmarks optimization

Issue #142 implements the Epic 8 per-trial multi-objective mode for `Qwen/Qwen2-1.5B`.
Issue #155 adds an explicit materialization policy. The default policy is now `lean`; use `per-trial` only when a run intentionally needs the legacy behavior that materializes every trial.
Issue #156 adds structured trial recipes and finalist metadata so recipe-only trials can be inspected and materialized later.
Issue #157 changes lean mode to materialize retained artifacts only after search completes and only for selected finalists.
Issue #158 adds default latency calibration. Calibration benchmarks all finalists first and then representative non-finalists up to the configured calibration count.
Issue #159 adds a disk free-space guard so long toaster runs fail early before exhausting local storage.
Issue #160 adds aggregate MLflow summary fields and a Prometheus textfile metrics artifact for lean optimization observability.
Issue #194 adds an optional width-pruning group discovery preflight. When any configured width keep ratio is below `1.0`, the optimizer loads the model metadata before Optuna starts, discovers dependency-compatible pruning groups, writes `qwen-width-pruning-group-map.json`, and emits structured `qwen_width_pruning_discovery` and `qwen_optimizer_stage` log events for Loki.
Issue #200 adds width keep-ratio and target controls to the multi-objective CLI and toaster runner so short width-random soaks can be launched through the standard runner.
Issue #202 adds a k3s GPU Job launch path so short soaks execute inside the toaster cluster instead of requiring CUDA-visible shell access on the launcher.
Issue #210 adds k3s Job safety rails for long soaks: CPU/memory requests and limits, active deadlines, persistent host output roots, and server-side dry-run validation before apply.
Issue #209 adds lifecycle validation evidence for short soaks so repeated model loads, RSS growth, and Prometheus scrape failures are caught before longer unattended runs.
Issue #212 changes width-pruned search to sample structured width-group variables from the preflight artifact instead of relying only on one flat `recipe_id` categorical.
Issue #219 adds optional checkpoint finalist materialization for long lean soaks so deployable candidate artifacts can be produced before the final search deadline.
Issue #222 adds an original-model baseline pass so every run records unmodified Qwen quality and latency metrics before candidate search.
Issue #246 adds `SLM_QWEN_KD_MODE` and `SLM_QWEN_KD_EPOCHS` so finalist artifacts can run real Qwen teacher-student KD before tinyBenchmarks and deployment latency benchmarking. `SLM_QWEN_KD_MLFLOW_LOG_INTERVAL` controls KD loss-curve MLflow metric history density; it defaults to `1`, rejects values over `1000`, uses `kd.train_loss` with epoch steps, and always includes the final epoch.

The objective tuple is:

```text
(benchmark_score, latency_p95_seconds)
```

Optuna directions are `maximize` for `benchmark_score` and `minimize` for `latency_p95_seconds`.

`benchmark_score` is produced by tinyBenchmarks. `lm-evaluation-harness` is only the execution harness for tinyBenchmarks tasks; full lm-eval benchmark suites remain future finalist validation work.

## Local command

```bash
PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_multi_objective \
  --run-id issue-142-local-smoke \
  --output-dir /tmp/slm-optimizer-issue-142-local-smoke \
  --device cuda \
  --trial-count 2 \
  --tinybenchmarks-tasks tinyBenchmarks \
  --width-keep-ratios 1.0 \
  --width-targets self_attn,mlp \
  --benchmark-iterations 3 \
  --benchmark-prompt-batch-size 1 \
  --quality-proxy-batch-size 8 \
  --materialization-policy lean \
  --finalist-top-k 3 \
  --latency-calibration-count 3 \
  --latency-calibration-pct-gap-threshold 2.0 \
  --min-free-disk-gb 50 \
  --mlflow-tracking-uri http://127.0.0.1:15000 \
  --mlflow-experiment-name issue-142-qwen-multi-objective
```

## Qwen prompt microbatching

Use `SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE` or `--benchmark-prompt-batch-size` for Qwen generation latency benchmarks in baseline, search proxy, per-trial deployment, finalist deployment, and replay materialization runs. The default is `1` to preserve request-like p50/p95 latency. Larger values are useful when a diagnostic run needs lower memory fragmentation or fewer generation calls, but reported latency becomes microbatch-completion latency.

Use `SLM_QWEN_QUALITY_PROXY_BATCH_SIZE` or `--quality-proxy-batch-size` for quality-proxy heldout loss. The default is `8`. The optimizer aggregates heldout loss by valid label tokens, not by averaging batch losses, so uneven prompt lengths and uneven final microbatches do not bias the quality proxy.

For memory-safe toaster runs, start with:

```bash
SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE=1
SLM_QWEN_QUALITY_PROXY_BATCH_SIZE=8
```

Raise `SLM_QWEN_QUALITY_PROXY_BATCH_SIZE` only after observing stable GPU memory during search. Keep `SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE=1` when comparing latency to prior jobs unless the report explicitly calls out the changed latency semantics.

For compatibility testing of the original per-trial path, set:

```bash
--materialization-policy per-trial
```

## Preferred Toaster k3s Job Command

Use the k3s Job launcher for toaster soak validation. This path runs the optimizer inside a pod with `runtimeClassName: nvidia`, requests `nvidia.com/gpu`, uses in-cluster MLflow/MinIO services, and reads MinIO keys from the namespace-local `Secret/slm-training/mlflow-stack-secrets`.

### Preferred containerd-native runtime image build

The toaster validation image is built from the tracked runtime recipe in `infra/images/slm-optimizer-qwen-runtime.Containerfile`. Prefer `scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh` so the image is built directly into the k3s containerd image store and the large CUDA/vLLM layers do not need Docker tar export or local registry duplication.

Use an immutable tag. Do not use `latest`.

```bash
IMAGE="$(scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh --image slm-optimizer:qwen-runtime --print-image)"
scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh --image "$IMAGE"
sudo -n /usr/local/bin/k3s ctr --address /run/k3s/containerd/containerd.sock --namespace k8s.io images ls | rg "$IMAGE"
```

The containerd-native helper defaults to the `vllm/vllm-openai:v0.21.0` base image, installs `.[nas,tracking,benchmarks]`, sets `PYTHONPATH=/workspace/slm-optimizer/src`, targets `/run/k3s/containerd/containerd.sock` in namespace `k8s.io`, and verifies `import slm_optimizer` inside the built image. `--image` is an image prefix; the helper appends `-<short-sha>-<UTC timestamp>` and prints the exact image reference. The printed reference can be passed back to `--image` without adding another suffix. Use `--short-sha` and `--timestamp` only when a reproducible suffix is required. Override `SLM_QWEN_RUNTIME_IMAGE`, `SLM_QWEN_RUNTIME_BASE_IMAGE`, `SLM_QWEN_RUNTIME_INSTALL_EXTRAS`, `SLM_QWEN_CONTAINERD_ADDRESS`, or `SLM_QWEN_CONTAINERD_NAMESPACE` only when intentionally validating a different runtime contract. The equivalent flags are `--image`, `--base-image`, `--install-extras`, `--containerd-address`, and `--containerd-namespace`.

The older `scripts/k3s/build-qwen-runtime-image-toaster.sh` Docker build helper remains available only as an explicit fallback when containerd-native tooling is unavailable. The Docker transfer path that uses `docker save ... | k3s ctr images import -` is deprecated for the large toaster Qwen runtime image because it has hung on the vLLM/optimizer image layer chain. To intentionally use the fallback, set `SLM_QWEN_ALLOW_DEPRECATED_DOCKER_IMAGE_BUILD=1` or pass `--allow-deprecated-docker-build`, and record why the containerd-native path could not be used.

### Containerd-native image lifecycle

Use this checklist when a toaster job needs a fresh Qwen runtime image.

1. Dry-run the tracked build command:

```bash
IMAGE="$(scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh --image slm-optimizer:qwen-runtime --print-image)"
scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh --image "$IMAGE" --dry-run
```

The dry-run prints the image-list, BuildKit worker check, build, and runtime verification commands along with whether each command uses `sudo -n`. It does not require `nerdctl`, `buildctl`, BuildKit, or the k3s containerd socket to exist.

2. Build directly into k3s containerd:

```bash
scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh --image "$IMAGE"
```

The build script is the primary preflight. Before the long image build starts, it verifies that the k3s containerd socket exists, `k3s ctr images ls` can query the configured address/namespace, `nerdctl` and `buildctl` exist, `buildctl debug workers` reaches the BuildKit daemon, and every configured `sudo -n` path is passwordless. If any check fails, fix the host tooling, BuildKit service, sudoers entry, or pass the corresponding override flag shown in the error.

Record the exact image reference and image ID or digest printed by the containerd image listing. The build helper verifies `import slm_optimizer` by running the image through `nerdctl` unless `--skip-runtime-verify` or `SLM_QWEN_RUNTIME_VERIFY=0` is set for a deliberate diagnostic run.

3. Verify k3s can see the image:

```bash
sudo -n /usr/local/bin/k3s ctr --address /run/k3s/containerd/containerd.sock --namespace k8s.io images ls | rg "$IMAGE"
scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh --image "$IMAGE" --verify-only
```

`--verify-only` only needs the configured k3s/containerd image-listing path. It intentionally does not require `nerdctl`, `buildctl`, or BuildKit because it is used after a build to prove that k3s can see an exact image reference.

4. Optional diagnostics for toaster prerequisites:

```bash
ssh streamedge@toaster 'command -v nerdctl && command -v buildctl'
ssh streamedge@toaster 'sudo -n buildctl debug workers >/dev/null'
ssh streamedge@toaster 'test -S /run/k3s/containerd/containerd.sock'
ssh streamedge@toaster 'sudo -n /usr/local/bin/k3s ctr --address /run/k3s/containerd/containerd.sock --namespace k8s.io images ls | head -3'
```

These commands are for diagnostics when the script reports a failed preflight. `nerdctl` with BuildKit support must be installed and able to target `/run/k3s/containerd/containerd.sock` in namespace `k8s.io`. `buildctl debug workers` must reach a running BuildKit daemon; checking only that `buildctl` or `buildkitd` exists is not enough. The k3s image-listing command must work without an interactive password and with the same containerd address/namespace so automation can verify the image after build.

5. Customize the build when validating a different runtime contract:

```bash
scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh \
  --image "slm-optimizer:qwen-runtime-custom" \
  --base-image "vllm/vllm-openai:v0.21.0" \
  --install-extras "nas,tracking,benchmarks"
```

Use flags for one-off invocations. Use the `SLM_QWEN_RUNTIME_IMAGE`, `SLM_QWEN_RUNTIME_BASE_IMAGE`, and `SLM_QWEN_RUNTIME_INSTALL_EXTRAS` environment variables only when a wrapper script needs persistent defaults.

6. Override non-toaster k3s/containerd paths:

```bash
scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh \
  --image "slm-optimizer:qwen-runtime" \
  --containerd-address "/run/k3s/containerd/containerd.sock" \
  --containerd-namespace "k8s.io" \
  --k3s-bin "/usr/local/bin/k3s" \
  --nerdctl-bin "nerdctl" \
  --buildctl-bin "buildctl"
```

Add `--no-sudo-k3s-ctr`, `--no-sudo-nerdctl`, or `--no-sudo-buildctl` only when the host grants direct containerd/BuildKit access. Use `--sudo-k3s-ctr`, `--sudo-nerdctl`, or `--sudo-buildctl` to make sudo usage explicit.

7. Disable runtime import verification only for a deliberate diagnostic:

```bash
scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh --image "$IMAGE" --skip-runtime-verify
```

The image will still be built and listed in k3s containerd, but the helper will not run `python3 -c 'import slm_optimizer'` inside the image.

8. Launch a short smoke job with the verified image:

```bash
RUN_ID="qwen-containerd-image-smoke-$(date -u +%Y%m%dT%H%M%SZ)"

K3S_QWEN_MULTI_OBJECTIVE_IMAGE="$IMAGE" \
K3S_QWEN_MULTI_OBJECTIVE_IMAGE_PULL_POLICY=IfNotPresent \
SLM_QWEN_MULTI_RUN_ID="$RUN_ID" \
SLM_QWEN_MULTI_TRIALS=1 \
SLM_QWEN_FINALIST_TOP_K=1 \
SLM_QWEN_PARETO_FINALIST_TOP_K=1 \
SLM_QWEN_LATENCY_CALIBRATION_COUNT=1 \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

For validation notes, record the image reference, image ID or digest, build command, rendered Job name, pod name, pod completion status, and the output report path.

6. Clean up duplicate or obsolete local image copies after validation:

```bash
docker image ls 'slm-optimizer*'
sudo -n /usr/local/bin/k3s ctr --address /run/k3s/containerd/containerd.sock --namespace k8s.io images ls | rg 'slm-optimizer'
# Remove only obsolete images after confirming no active Job references them.
sudo -n /usr/local/bin/k3s ctr --address /run/k3s/containerd/containerd.sock --namespace k8s.io images rm "$IMAGE"
```

Do not remove the image for an active or restartable Job. Keep the exact image tag in the run report so cleanup decisions are traceable.

7. Fallback policy:

- Prefer fixing containerd-native prerequisites over using Docker fallback.
- Use `scripts/k3s/build-qwen-runtime-image-toaster.sh` only when containerd-native tooling is unavailable and the user explicitly accepts the fallback.
- Set `SLM_QWEN_ALLOW_DEPRECATED_DOCKER_IMAGE_BUILD=1` or pass `--allow-deprecated-docker-build` for the fallback helper.
- Do not start or push a local registry for large GPU images without explicit user approval because it creates another copy of CUDA/vLLM layers.

Current toaster validation on June 18, 2026: `sudo -n /usr/local/bin/k3s ctr --address /run/k3s/containerd/containerd.sock --namespace k8s.io images ls` works, but `nerdctl`, `buildctl`, and `buildkitd` are not installed on toaster. The documented build and smoke job steps cannot complete until that builder prerequisite is installed.

Before launching the Job, run the MLflow stack deploy path from 12.11 so the MinIO-only client Secret is synced into the training namespace:

```bash
scripts/k3s/deploy-mlflow-stack-toaster.sh
kubectl get secret -n slm-training mlflow-stack-secrets
```

Do not point the Job at `mlflow/mlflow-stack-secrets`; Kubernetes Secrets are namespace-scoped and pods cannot read Secret refs across namespaces.

```bash
K3S_QWEN_MULTI_OBJECTIVE_IMAGE=slm-optimizer:local \
SLM_QWEN_MULTI_RUN_ID=width-random-k3s-short-soak-$(date -u +%Y%m%dT%H%M%SZ) \
SLM_QWEN_MULTI_TRIALS=2 \
SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS=256 \
SLM_QWEN_WIDTH_KEEP_RATIOS=0.95 \
SLM_QWEN_WIDTH_TARGETS=self_attn,mlp \
SLM_QWEN_MATERIALIZATION_POLICY=lean \
SLM_QWEN_KD_MODE=qwen-teacher-student \
SLM_QWEN_KD_EPOCHS=100 \
SLM_QWEN_FINALIST_TOP_K=2 \
SLM_QWEN_LATENCY_CALIBRATION_COUNT=2 \
SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD=2.0 \
SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK=1 \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

The launcher verifies `slm-training/mlflow-stack-secrets` exists with `minio-access-key-id` and `minio-secret-access-key`, renders `infra/k3s/orchestrator/qwen-multi-objective-job.yaml`, applies it to the `slm-training` namespace, waits for completion, and prints pod logs. The default Job performs a CUDA preflight inside the pod before the optimizer starts and fails if any visible GPU is below `SLM_QWEN_MIN_CUDA_COMPUTE_CAPABILITY`, which defaults to `7.0`.

Before replacing the Job, the launcher runs `kubectl apply --dry-run=server -f <rendered-manifest>` so resource, deadline, volume, and Secret wiring issues fail before execution starts.

The k3s Job resource defaults are intentionally configurable for toaster:

- `K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT=2`
- `K3S_QWEN_MULTI_OBJECTIVE_CPU_REQUEST=4`
- `K3S_QWEN_MULTI_OBJECTIVE_CPU_LIMIT=16`
- `K3S_QWEN_MULTI_OBJECTIVE_MEMORY_REQUEST=32Gi`
- `K3S_QWEN_MULTI_OBJECTIVE_MEMORY_LIMIT=96Gi`
- `K3S_QWEN_MULTI_OBJECTIVE_HOST_OUTPUT_ROOT=/var/lib/slm-optimizer/qwen-multi-objective`
- `SLM_QWEN_SEARCH_GPU_DEVICES=0,1` when `K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT=2`
- `SLM_QWEN_SEARCH_PARALLELISM=2` when `K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT=2`
- `SLM_QWEN_BASELINE_MAX_PARALLELISM=2` when `K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT=2`
- `SLM_QWEN_BENCHMARK_MAX_PARALLELISM=2` when `K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT=2`

### Reusing a verified baseline benchmark

Set `SLM_QWEN_SKIP_BASELINE_BENCHMARK=1` when a new optimizer run should reuse baseline metrics from a prior job instead of re-benchmarking the unchanged baseline model. The reuse check validates the model identity, local model config hash when `config.json` is available, tinyBenchmarks settings, latency benchmark settings, torch dtype policy, baseline GPU settings, and the saved baseline benchmark contract. The default mismatch policy is `fail`; use `warn` only when the operator accepts that the new run may be compared against a non-identical baseline.

Strict reuse example:

```bash
SOURCE_JOB=qwen-categorical-medium-smoke-20260610T021500Z
HOST_OUTPUT_ROOT=/var/lib/slm-optimizer/qwen-multi-objective
SOURCE_DIR=$HOST_OUTPUT_ROOT/$SOURCE_JOB
RUN_ID=qwen-categorical-medium-smoke-reuse-baseline-$(date -u +%Y%m%dT%H%M%SZ)

K3S_QWEN_MULTI_OBJECTIVE_JOB_NAME="$RUN_ID" \
K3S_QWEN_MULTI_OBJECTIVE_HOST_OUTPUT_ROOT="$HOST_OUTPUT_ROOT" \
SLM_QWEN_MULTI_RUN_ID="$RUN_ID" \
SLM_QWEN_MULTI_ROOT="$HOST_OUTPUT_ROOT/$RUN_ID" \
SLM_QWEN_SKIP_BASELINE_BENCHMARK=1 \
SLM_QWEN_BASELINE_REUSE_SOURCE_JOB="$SOURCE_JOB" \
SLM_QWEN_BASELINE_REUSE_SOURCE_DIR="$SOURCE_DIR" \
SLM_QWEN_BASELINE_REUSE_MISMATCH_POLICY=fail \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

Warning-mode reuse example:

```bash
SLM_QWEN_SKIP_BASELINE_BENCHMARK=1 \
SLM_QWEN_BASELINE_REUSE_SOURCE_JOB="$SOURCE_JOB" \
SLM_QWEN_BASELINE_REUSE_SOURCE_DIR="$SOURCE_DIR" \
SLM_QWEN_BASELINE_REUSE_MISMATCH_POLICY=warn \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

When reuse fails, inspect `baseline/qwen-baseline-reuse-validation.json` in the new run output. The diagnostics include a reason code, current value, source value, explanation, and remediation. Common hard-fail reasons include missing source reports, model identifier mismatch, model config hash mismatch, tinyBenchmarks task or limit mismatch, benchmark max-token mismatch, benchmark iteration mismatch, torch dtype mismatch, and baseline GPU parallelism mismatch.

After a successful Job, the launcher runs `scripts/k3s/validate-qwen-multi-objective-soak-lifecycle-toaster.sh` by default. Set `K3S_QWEN_LIFECYCLE_VALIDATE=0` only for local manifest debugging when Prometheus is intentionally unavailable.

## Recommended Run Profiles

Use these profiles as the starting point for current categorical recipe-bundle runs. All toaster profiles should use two GPUs and two-way phase parallelism when `K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT=2`; using one-wide baseline, search, or finalist benchmarking wastes available toaster resources and makes run timing harder to compare.

| profile | purpose | trials | top-k finalists | Pareto finalists | KD epochs | tinyBenchmarks |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| short smoke | launch/config/categorical-space sanity | 120 | 1 | 1 | 1 | enabled, token-capped |
| medium smoke | diagnostic confidence across known categorical failure points | 500 | 2 | 2 | 100 | enabled, token-capped |
| quality materialization | quality finalist artifacts and final comparison | 5000 | 3 | 3 | 300 | enabled, token-capped |
| throughput-biased quality materialization | lower-latency finalists from aggressive depth and throughput-first extra top-k selection | 10000 | 6 | 6 | 300 | enabled, 64-token comparable |

Export this common categorical bundle block before running any profile:

```bash
export SLM_QWEN_WIDTH_GROUP_SEARCH_MODE=prefiltered_categorical_bundles
export SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_SEED=1347
export SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_TARGET=5000
export SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP=50000
export SLM_QWEN_WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT=32
export SLM_QWEN_WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED=1
export SLM_QWEN_WIDTH_MATERIALIZATION_POLICY=hf_structural
export SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK=0
export SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY=weight_magnitude
export SLM_QWEN_WIDTH_KEEP_RATIOS=0.95,0.99
export SLM_QWEN_WIDTH_KEEP_RATIOS_BY_TARGET='self_attn=0.95,0.99;mlp=0.90,0.95,0.99'
export SLM_QWEN_WIDTH_TARGETS=self_attn,mlp
export SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL=2
export SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET='mlp=2;self_attn=1'
export SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED=0
export SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED=1
export SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER=6
```

Export this common toaster parallelism block before running any profile:

```bash
export K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT=2
export SLM_QWEN_SEARCH_GPU_DEVICES=0,1
export SLM_QWEN_SEARCH_PARALLELISM=2
export SLM_QWEN_SEARCH_WORKERS_PER_GPU=1
export SLM_QWEN_BASELINE_GPU_DEVICES=0,1
export SLM_QWEN_BASELINE_MAX_PARALLELISM=2
export SLM_QWEN_BENCHMARK_GPU_DEVICES=0,1
export SLM_QWEN_BENCHMARK_MAX_PARALLELISM=2
```

## Per-trial benchmark isolation

Per-trial materialization runs can isolate deployment latency benchmarks with `SLM_QWEN_BENCHMARK_ISOLATION_MODE`. The default is `none`, which keeps the cheap path for high-volume search. Isolation only applies to per-trial deployment benchmarks; lean finalist calibration keeps its existing behavior.

| mode | cost band | behavior | recommended use |
| --- | --- | --- | --- |
| `none` | lowest | No extra pre-benchmark cleanup beyond normal benchmark warmup. | Default for large searches and 2x24GB runs where full unload cost is not justified. |
| `cache_clear` | low | Clears CUDA allocator cache, runs a short CUDA context warmup, then benchmarks without an intentional full model unload/reload cycle. | Use for routine per-trial validation when allocator residue is a concern but 12-18 seconds per trial is too expensive. |
| `full_unload` | highest | Runs the strongest pre-benchmark cleanup boundary before the benchmark helper reloads the materialized model. | Use for small confirmation runs, suspected memory contamination, or final comparisons where benchmark rigor is more important than throughput. |

Sampled application is controlled by:

```bash
export SLM_QWEN_BENCHMARK_ISOLATION_MODE=cache_clear
export SLM_QWEN_BENCHMARK_ISOLATION_INTERVAL_TRIALS=5
export SLM_QWEN_BENCHMARK_ISOLATION_SAMPLE_RATE=1.0
```

This applies isolation on trial numbers `0, 5, 10, ...`. For deterministic sampling across all per-trial deployment benchmarks, keep the interval at `1` and set a sample rate:

```bash
export SLM_QWEN_BENCHMARK_ISOLATION_MODE=full_unload
export SLM_QWEN_BENCHMARK_ISOLATION_INTERVAL_TRIALS=1
export SLM_QWEN_BENCHMARK_ISOLATION_SAMPLE_RATE=0.10
```

The sampler is deterministic for a given run ID and trial number. Reports and MLflow record `benchmark_isolation_mode`, `benchmark_isolation_interval_trials`, `benchmark_isolation_sample_rate`, and per-trial `benchmark_isolation_applied`; Prometheus textfile output includes aggregate applied/cache-clear/full-unload counts.

For throughput-biased quality materialization, override search parallelism after the common block:

```bash
export SLM_QWEN_SEARCH_PARALLELISM=8
export SLM_QWEN_SEARCH_WORKERS_PER_GPU=4
```

This keeps `SLM_QWEN_SEARCH_GPU_DEVICES=0,1` as the two in-pod CUDA ordinals and assigns workers in the sequence `0,1,0,1,0,1,0,1`. Do not repeat GPU IDs in `SLM_QWEN_SEARCH_GPU_DEVICES`; use `SLM_QWEN_SEARCH_WORKERS_PER_GPU` to express worker density. Confirm the final report shows `search_parallelism=8`, `search_workers_per_gpu=4`, `search_worker_gpu_density` with four workers on each GPU, and no worker OOM or abrupt-exit failures before treating throughput comparisons as usable.

Short smoke:

```bash
RUN_ID=qwen-categorical-short-smoke-$(date -u +%Y%m%dT%H%M%SZ)

K3S_QWEN_MULTI_OBJECTIVE_JOB_NAME="$RUN_ID" \
SLM_QWEN_MULTI_RUN_ID="$RUN_ID" \
SLM_QWEN_MULTI_ROOT="/var/lib/slm-optimizer/qwen-multi-objective/$RUN_ID" \
SLM_QWEN_MULTI_EXPERIMENT="$RUN_ID" \
SLM_QWEN_MULTI_STUDY="$RUN_ID" \
SLM_QWEN_MULTI_TRIALS=120 \
SLM_QWEN_MATERIALIZATION_POLICY=lean \
SLM_QWEN_FINALIST_TOP_K=1 \
SLM_QWEN_PARETO_FINALIST_TOP_K=1 \
SLM_QWEN_LATENCY_CALIBRATION_COUNT=1 \
SLM_QWEN_KD_MODE=qwen-teacher-student \
SLM_QWEN_KD_EPOCHS=1 \
SLM_QWEN_TINYBENCH_TASKS=tinyBenchmarks \
SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS=16 \
SLM_QWEN_BENCHMARK_ITERATIONS=10 \
SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS=16 \
SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION=0 \
SLM_QWEN_MIN_FREE_DISK_GB=50 \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

Medium smoke:

```bash
RUN_ID=qwen-categorical-medium-smoke-$(date -u +%Y%m%dT%H%M%SZ)

K3S_QWEN_MULTI_OBJECTIVE_JOB_NAME="$RUN_ID" \
SLM_QWEN_MULTI_RUN_ID="$RUN_ID" \
SLM_QWEN_MULTI_ROOT="/var/lib/slm-optimizer/qwen-multi-objective/$RUN_ID" \
SLM_QWEN_MULTI_EXPERIMENT="$RUN_ID" \
SLM_QWEN_MULTI_STUDY="$RUN_ID" \
SLM_QWEN_MULTI_TRIALS=500 \
SLM_QWEN_MATERIALIZATION_POLICY=lean \
SLM_QWEN_FINALIST_TOP_K=2 \
SLM_QWEN_PARETO_FINALIST_TOP_K=2 \
SLM_QWEN_LATENCY_CALIBRATION_COUNT=2 \
SLM_QWEN_KD_MODE=qwen-teacher-student \
SLM_QWEN_KD_EPOCHS=100 \
SLM_QWEN_TINYBENCH_TASKS=tinyBenchmarks \
SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS=16 \
SLM_QWEN_BENCHMARK_ITERATIONS=10 \
SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS=16 \
SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION=0 \
SLM_QWEN_MIN_FREE_DISK_GB=50 \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

Quality materialization:

```bash
RUN_ID=qwen-categorical-quality-5000-$(date -u +%Y%m%dT%H%M%SZ)

K3S_QWEN_MULTI_OBJECTIVE_JOB_NAME="$RUN_ID" \
K3S_QWEN_MULTI_OBJECTIVE_ACTIVE_DEADLINE_SECONDS= \
SLM_QWEN_MULTI_RUN_ID="$RUN_ID" \
SLM_QWEN_MULTI_ROOT="/var/lib/slm-optimizer/qwen-multi-objective/$RUN_ID" \
SLM_QWEN_MULTI_EXPERIMENT="$RUN_ID" \
SLM_QWEN_MULTI_STUDY="$RUN_ID" \
SLM_QWEN_MULTI_TRIALS=5000 \
SLM_QWEN_MATERIALIZATION_POLICY=lean \
SLM_QWEN_FINALIST_TOP_K=3 \
SLM_QWEN_PARETO_FINALIST_TOP_K=3 \
SLM_QWEN_LATENCY_CALIBRATION_COUNT=3 \
SLM_QWEN_KD_MODE=qwen-teacher-student \
SLM_QWEN_KD_EPOCHS=300 \
SLM_QWEN_KD_DEVICE_STRATEGY=auto \
SLM_QWEN_KD_OPTIMIZER=sgd \
SLM_QWEN_TINYBENCH_TASKS=tinyBenchmarks \
SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS=16 \
SLM_QWEN_BENCHMARK_ITERATIONS=10 \
SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS=16 \
SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION=0 \
SLM_QWEN_MIN_FREE_DISK_GB=50 \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

For the quality profile, run the launcher from a long-lived shell or background supervisor. Do not rely on the default client wait timeout for a 5000-trial job.

Throughput-biased quality materialization:

```bash
RUN_ID=qwen-throughput-biased-quality-10000-64tok-p8-$(date -u +%Y%m%dT%H%M%SZ)

K3S_QWEN_MULTI_OBJECTIVE_JOB_NAME="$RUN_ID" \
K3S_QWEN_MULTI_OBJECTIVE_ACTIVE_DEADLINE_SECONDS= \
SLM_QWEN_MULTI_RUN_ID="$RUN_ID" \
SLM_QWEN_MULTI_ROOT="/var/lib/slm-optimizer/qwen-multi-objective/$RUN_ID" \
SLM_QWEN_MULTI_EXPERIMENT="$RUN_ID" \
SLM_QWEN_MULTI_STUDY="$RUN_ID" \
SLM_QWEN_MULTI_TRIALS=10000 \
SLM_QWEN_MAX_DEADLINE_TRIALS=100000 \
SLM_QWEN_MATERIALIZATION_POLICY=lean \
SLM_QWEN_DEPTH_LAYER_MIN=16 \
SLM_QWEN_DEPTH_LAYER_MAX=27 \
SLM_QWEN_DEPTH_LAYER_COUNTS=1,2,3,4 \
SLM_QWEN_MAX_LOSS_REGRESSION=0.10 \
SLM_QWEN_FINALIST_SELECTION_MODE=throughput_first \
SLM_QWEN_FINALIST_TOP_K=6 \
SLM_QWEN_PARETO_FINALIST_TOP_K=6 \
SLM_QWEN_LATENCY_CALIBRATION_COUNT=3 \
SLM_QWEN_DISABLE_LATENCY_CALIBRATION=0 \
SLM_QWEN_KD_MODE=qwen-teacher-student \
SLM_QWEN_KD_EPOCHS=300 \
SLM_QWEN_KD_DEVICE_STRATEGY=auto \
SLM_QWEN_KD_OPTIMIZER=sgd \
SLM_QWEN_TINYBENCH_TASKS=tinyBenchmarks \
SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS=64 \
SLM_QWEN_BENCHMARK_ITERATIONS=10 \
SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS=64 \
SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS=10 \
SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS=1 \
SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS=64 \
SLM_QWEN_SEARCH_PARALLELISM=8 \
SLM_QWEN_SEARCH_WORKERS_PER_GPU=4 \
SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY=weight_magnitude \
SLM_QWEN_WIDTH_MATERIALIZATION_POLICY=hf_structural \
SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK=0 \
SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED=1 \
SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED=0 \
SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER=6 \
SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION=0 \
SLM_QWEN_MIN_FREE_DISK_GB=50 \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

This profile deliberately shifts the search and finalist-review balance toward latency and token throughput. `SLM_QWEN_MAX_LOSS_REGRESSION=0.10` allows candidates with larger search-time quality loss into the evaluated population, and `SLM_QWEN_FINALIST_SELECTION_MODE=throughput_first` changes only the extra top-k finalist ranking after retained Pareto finalists are selected. Pareto computation remains the same multi-objective frontier over quality and latency; the mode does not remove or reorder the retained Pareto finalist cap.

Lower KD recovery is acceptable for this experiment only when the finalist grid makes the trade explicit: compare `KD recovery`, final tinyBenchmarks accuracy, `Latency/base`, `Throughput/base`, and `Selection`. A lower-recovery finalist should be promoted only if the measured deployment-latency or throughput gain is large enough for the target use case and the baseline/finalist benchmark contract is equivalent.

Use the 64-token settings together. `SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS=64` controls baseline and finalist deployment-latency benchmarks, `SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS=64` controls the search proxy latency objective, and `SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS=64` caps tinyBenchmarks generation. Keeping all three aligned makes this profile comparable to prior 64-token quality runs and prevents max-token changes from masquerading as latency gains.

tinyBenchmarks options:

- Keep `SLM_QWEN_TINYBENCH_TASKS=tinyBenchmarks` for medium smoke and quality materialization so search quality and final reports remain comparable.
- Use `SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS=16` when isolating search/materialization changes from token-budget changes. Increase it only when the test explicitly studies longer generation.
- Do not use `SLM_QWEN_TINYBENCH_LIMIT` with the `tinyBenchmarks` task group for quality evidence; the IRT aggregation expects the full selected item set.
- `SLM_QWEN_CHECKPOINT_TINYBENCHMARKS=0` disables tinyBenchmarks only for periodic checkpoint materializations. It does not disable baseline scoring, search scoring, or final finalist scoring.
- `SLM_QWEN_KD_MODE=disabled` skips KD only. It is not a tinyBenchmarks disable switch.
- There is no global operator switch that disables all tinyBenchmarks scoring while preserving comparable optimizer quality metrics. For fast validation, use the short smoke profile and token cap; for quality materialization, keep tinyBenchmarks enabled.

Profile acceptance checks:

- The Job requests two GPUs and reports `search_parallelism=2`, `search_workers_per_gpu=1`, `baseline_max_parallelism=2`, and `benchmark_max_parallelism=2`.
- The run stops with `trial_count_reached` unless intentionally run in deadline/min-duration mode.
- Logs contain no Optuna dynamic categorical-space errors such as `does not support dynamic value space`.
- `qwen-width-recipe-bundle-catalog.json` exists, `bundle_count=5000`, `catalog_target_reached=true`, and `catalog_hard_cap_reached=false`.
- Finalists materialize without dense fallback: `materialization.width_dense_fallback=0`.
- Medium and quality profiles retain finalist benchmark artifacts, latency calibration artifacts, KD telemetry, and `qwen-finalist-summary.md`.
- Throughput-biased quality runs report `max_loss_regression=0.10`, `finalist_selection_mode=throughput_first`, `finalist_top_k=6`, `pareto_finalist_top_k=6`, and `benchmark/search/tinyBenchmarks` max-token settings of `64`.
- Throughput-biased quality finalist tables include the `Selection` column. Retained Pareto rows should show `pareto`; extra top-k rows selected by the mode should show `top_k_throughput_first`.
- A lower KD recovery finalist is useful evidence only when the same row shows an explicit deployment-latency or throughput gain and the benchmark equivalence summary is passing.

## Host-Local Toaster Command

```bash
CUDA_VISIBLE_DEVICES=1,2 \
SLM_QWEN_MULTI_TRIALS=2 \
SLM_QWEN_TINYBENCH_TASKS=tinyBenchmarks \
SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS=256 \
SLM_QWEN_WIDTH_KEEP_RATIOS=1.0 \
SLM_QWEN_WIDTH_TARGETS=self_attn,mlp \
SLM_QWEN_MATERIALIZATION_POLICY=lean \
SLM_QWEN_FINALIST_TOP_K=3 \
SLM_QWEN_LATENCY_CALIBRATION_COUNT=3 \
SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD=2.0 \
SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION=0 \
SLM_QWEN_MIN_FREE_DISK_GB=50 \
scripts/k3s/run-qwen-multi-objective-toaster.sh
```

The host-local toaster script starts local MLflow and MinIO port-forwards, reads MinIO credentials from `Secret/mlflow-stack-secrets`, and does not print decoded credentials. It runs Python in the invoking shell, so it requires shell-visible CUDA. Use this path only for local debugging; use the k3s Job path for cluster GPU validation.

On toaster, use physical `nvidia-smi` GPU indices `1,2` for Qwen optimizer runs. GPU `0` is the local display GPU. The toaster script sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` before Python starts so `CUDA_VISIBLE_DEVICES=1,2` maps to the two Titan RTX cards, then prints the visible CUDA devices and fails early if any visible GPU is below `SLM_QWEN_MIN_CUDA_COMPUTE_CAPABILITY`, which defaults to `7.0`. The preflight uses compute capability rather than hard-coded GPU model names. When `SLM_QWEN_MULTI_DEVICE=auto` and no CUDA device is available, the preflight is skipped so CPU fallback smoke runs still work.

`SLM_QWEN_MATERIALIZATION_POLICY` accepts `lean` or `per-trial`. If the variable is unset, the script uses `lean`.
`SLM_QWEN_KD_MODE` accepts `qwen-teacher-student`, `primitive`, or `disabled`. The default is `qwen-teacher-student`. In lean mode, Qwen teacher-student KD runs after retained finalist materialization and before tinyBenchmarks and deployment latency benchmarking. In per-trial mode, it runs after each candidate is materialized and before that trial's benchmarks. `primitive` runs the existing synthetic linear teacher-student KD primitive for regression evidence only and does not modify or validate a deployable Qwen artifact. `disabled` skips KD and preserves the previous search/materialization/benchmark behavior.
`SLM_QWEN_KD_EPOCHS` controls KD training epochs. The default is `100`.
`SLM_QWEN_KD_DEVICE_STRATEGY` accepts `auto`, `single`, or `split`. The default is `auto`, which uses split teacher/student placement when two visible CUDA devices are available and otherwise uses single-device KD.
`SLM_QWEN_KD_TEACHER_DEVICE` and `SLM_QWEN_KD_STUDENT_DEVICE` can explicitly place the teacher and student, for example `cuda:0` and `cuda:1` after `CUDA_VISIBLE_DEVICES=1,2` maps toaster's Titan RTX cards to visible ordinals.
`SLM_QWEN_KD_OPTIMIZER` accepts `sgd` or `adamw`. The default is `sgd` to avoid allocating full AdamW optimizer state for the student during finalist KD. Use `adamw` only when memory headroom has been validated.
`SLM_QWEN_KD_TORCH_DTYPE` accepts `auto`, `default`, `float16`, `bfloat16`, or `float32`. `auto` loads KD models in fp16 on CUDA and leaves CPU dtype at the framework default.
`SLM_QWEN_KD_ALLOW_HIGH_MEMORY=1` is required for high-memory single-GPU KD paths such as single-device AdamW.
Qwen teacher-student KD emits structured `qwen_kd_telemetry` logs and MLflow metrics for KD mode, device strategy, teacher/student placement, optimizer, dtype, loss progress, wall-clock duration, CUDA memory peaks, CUDA peer-access availability, and teacher-logit transfer latency. Transfer latency metrics are nonzero only when teacher and student are on different devices:

- `kd.teacher_logits_transfer_latency_p50_seconds`
- `kd.teacher_logits_transfer_latency_p95_seconds`
- `kd.teacher_logits_transfer_latency_max_seconds`
- `kd.teacher_logits_transfer_count`
- `kd.teacher_logits_transfer_bytes`

Use `nvidia-smi topo -m` as validation evidence when evaluating whether NVLink is expected to help. The optimizer reports measured transfer p95 plus CUDA peer-access context; do not infer NVLink usage from GPU model names alone.
`SLM_QWEN_WIDTH_KEEP_RATIOS` accepts comma-separated global width keep ratios. Any value below `1.0` enables width-pruning group discovery before search.
`SLM_QWEN_WIDTH_KEEP_RATIOS_BY_TARGET` optionally overrides those global ratios for specific target families using semicolon-separated entries, for example `self_attn=0.95,0.99;mlp=0.90,0.95`. Targets not listed in this map fall back to `SLM_QWEN_WIDTH_KEEP_RATIOS`.
`SLM_QWEN_WIDTH_TARGETS` accepts comma-separated width targets. The default is `self_attn,mlp`.
`SLM_QWEN_WIDTH_MATERIALIZATION_POLICY` accepts `hf_structural` or `search_safe`. The default is `hf_structural`, which exposes only width groups that can materialize as real Hugging Face structural artifacts without dense fallback. It filters raw per-layer `mlp_intermediate_channel` and sparse per-layer `attention_head` groups, then replaces them with generated structural choices when possible: globally balanced all-layer MLP recipes and, when enabled, all-layer attention-head patterns. Use `search_safe` only for exploratory search runs where dense fallback is explicitly acceptable and the resulting artifacts are not deployment-latency claim evidence.
Under `hf_structural`, MLP width pruning must preserve Qwen's global `intermediate_size` invariant. The optimizer therefore exposes generated global MLP choices that remove the same number of intermediate channels from every layer. Raw per-layer MLP choices remain filtered because they can save a model with different layer-local MLP tensor shapes while `config.intermediate_size` is global, which standard Hugging Face reload and tinyBenchmarks validation reject. Review `qwen_global_mlp_width_generation`, `width_materialization_filter_summary.global_mlp_summary`, MLflow summary fields, and Prometheus metrics such as `slm_qwen_optimizer_global_mlp_generated_choices`, `slm_qwen_optimizer_global_mlp_layer_count`, and `slm_qwen_optimizer_global_mlp_rank_count`.
`SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED=1` exposes deployment-compatible all-layer attention-head pruning choices under `hf_structural`. The optimizer samples a high-level uniform pattern, such as one materializable attention unit removed per layer, then expands it into concrete discovered `attention_head` group IDs covering every Qwen layer before quality search and materialization. For MHA models, one materializable unit is normally one query head. For GQA models, one materializable unit is the complete set of query heads that share the same K/V projection channels, so Qwen2-1.5B-style 12-query/2-KV attention requires removing query heads in groups of 6 per layer. This is different from sparse attention exploration: every selected pattern must remove the same materializable attention shape in every layer so the artifact can update global Qwen attention metadata without dense fallback. MQA-specific attention width pruning is intentionally out of scope.
`SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER` controls the nonzero uniform query-head counts exposed to search when uniform attention pruning is enabled. The default is `1`; on GQA models this may be skipped if it is not a complete K/V-share unit. Review `qwen_uniform_attention_width_generation` log events, `width_materialization_filter_summary.uniform_attention_summary`, MLflow summary fields, and Prometheus metrics such as `slm_qwen_optimizer_uniform_attention_width_mode`, `slm_qwen_optimizer_uniform_attention_availability_status`, `slm_qwen_optimizer_uniform_attention_query_heads_per_kv`, `slm_qwen_optimizer_uniform_attention_filtered_choices`, `slm_qwen_optimizer_uniform_attention_materialization_safe`, and `slm_qwen_optimizer_uniform_attention_generated_choices` to confirm whether the run is using MHA-style single heads or GQA complete KV-share units.
Uniform attention availability is explicit in reports. `available` means at least one materialization-safe all-layer attention recipe entered the categorical catalog. `filtered_no_materializable_uniform_choice` means the requested head-count choices were evaluated and removed before search because none represented a complete structural attention unit for the current model. `unsupported_mqa` and `unavailable_no_attention_head_groups` mean the search surface did not expose a valid uniform attention path. Use `slm_qwen_optimizer_uniform_attention_samples`, `slm_qwen_optimizer_uniform_attention_passes`, `slm_qwen_optimizer_uniform_attention_rejects`, `slm_qwen_optimizer_uniform_attention_finalists`, and `slm_qwen_optimizer_uniform_attention_materialized` to distinguish "not sampled" from "sampled but rejected" and "sampled but not selected."
`SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED=1` exposes layer-local complete-KV-unit attention choices under `hf_structural`. This is the deployable attention exploration path for GQA models: the optimizer samples one materializable K/V-share unit in one layer, then expands that high-level choice into all concrete query-head group IDs that share the same K/V projection channels. Raw sparse attention-head groups remain filtered because selecting only part of a GQA K/V unit is not structurally materializable. Review `qwen_layer_local_attention_width_generation`, `width_materialization_filter_summary.layer_local_attention_summary`, MLflow summary fields, and Prometheus metrics such as `slm_qwen_optimizer_layer_local_attention_width_mode`, `slm_qwen_optimizer_layer_local_attention_query_heads_per_kv`, `slm_qwen_optimizer_layer_local_attention_generated_choices`, and `slm_qwen_optimizer_attention_width_mode_samples{mode="gqa_layer_local_structural_attention"}`.
Before a full 3000-trial run with layer-local attention enabled, run a 300-500 trial diagnostic with `SLM_QWEN_WIDTH_MATERIALIZATION_POLICY=hf_structural`, `SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK=0`, matching benchmark/tinyBenchmarks max-token settings, and the intended KD epoch count. Confirm the final report has nonzero layer-local attention generated choices, nonzero sampled GQA layer-local attention trials, and a rejection rate that is not saturated before expanding the search budget.
`SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET` optionally overrides the global group cap per target using semicolon-separated entries, for example `mlp=2;self_attn=0`. A target cap of `0` disables that target family in structured width sampling while preserving the global fallback for unlisted targets. This is useful for allowing multi-layer MLP structural pruning while excluding sparse attention-head width choices under the default `hf_structural` policy.
`SLM_QWEN_WIDTH_GROUP_SLOTS_ENABLED=1` enables multi-slot structured width-group selection. In this mode, the WKR-derived group budget becomes the total number of slots for the trial, capped by `SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL`. Each slot samples an explicit target family, layer bucket, and dependency-safe group ID, so one trial can prune groups across `self_attn` and `mlp` or across multiple layers when the configured `SLM_QWEN_WIDTH_GROUP_TARGETS`, `SLM_QWEN_WIDTH_GROUP_LAYER_MIN`, and `SLM_QWEN_WIDTH_GROUP_LAYER_MAX` allow it.
Slot mode preserves canonical recipe identity by sorting the final `width_group_ids` set before creating `recipe_id`; selecting the same groups in a different slot order is treated as a duplicate recipe. The original slot choices are still retained in `width_group_slots` for auditability. Duplicate slot selections, missing groups, or incompatible buckets fail with actionable errors instead of being silently repaired.
Set `SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK=1` only for smoke validation of width-pruned finalist materialization or `search_safe` exploratory runs. Dense fallback defaults to off in the k3s launcher; fallback artifacts are marked as `dense_mask_fallback` and are not deployment-latency claim evidence.
`SLM_QWEN_FINALIST_TOP_K` controls how many additional top-quality candidates are marked as finalists beyond the Pareto set. The default is `3`.
`SLM_QWEN_FINALIST_SELECTION_MODE` controls how those extra top-k finalists are ranked after retained Pareto finalists are selected. `quality_first` preserves the historical quality-descending ranking. `latency_first` ranks lower-latency candidates first. `throughput_first` ranks higher-throughput candidates first and is intended for explicit latency/throughput tradeoff experiments. `balanced` ranks by quality divided by latency. These modes do not change Pareto-front computation or the retained Pareto finalist cap.
`SLM_QWEN_PARETO_FINALIST_TOP_K` optionally caps how many Pareto candidates are retained for final materialization and benchmarking. Leave it unset to keep all Pareto candidates, set it to `0` to retain no Pareto candidates, or set a positive value to retain the top Pareto candidates ranked by quality descending, latency ascending, and trial number ascending.
`SLM_QWEN_LATENCY_CALIBRATION_COUNT` controls the default calibration sample count. The default is `3`.
`SLM_QWEN_LATENCY_CALIBRATION_PCT_GAP_THRESHOLD` controls the tolerance-aware calibration pair analysis. The default is `2.0` percentage points. Final reports compare the relative pair gaps from search p95 latency and deployment p95 latency, count pairs whose gap is within the threshold, summarize mean/p50/p95/min/max gap statistics, and report near-tie pairs where both relative deltas are below the threshold. Use this practical interpretation with the existing directional agreement, rank correlation, R-squared, and absolute error fields when deciding whether tiny pair-order flips are meaningful.
Set `SLM_QWEN_DISABLE_LATENCY_CALIBRATION=1` or pass `--disable-latency-calibration` to disable non-finalist calibration.
Generation latency in the optimizer reports means generation-complete latency: elapsed wall-clock time for the full local generation or deployment benchmark call to complete. It is not time-to-first-token. The effective operator-facing token budget is `max_tokens`, which maps to Transformers `max_new_tokens`. Search proxy latency can use cheaper settings than baseline/finalist deployment latency: set `SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS`, `SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS`, and `SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS` for the GPU-resident masked search proxy. If these are unset, search falls back to `SLM_QWEN_BENCHMARK_ITERATIONS`, the quality-search default warmup, and `SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS` for backward-compatible behavior. Baseline and finalist/deployment benchmarks continue to use `SLM_QWEN_BENCHMARK_ITERATIONS`, the candidate benchmark default warmup, and `SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS`. Always compare p95 latency with the adjacent source-specific `max_tokens`, `benchmark_iterations`, `benchmark_warmup_iterations`, generated-token count when available, and throughput fields because a larger max-token budget or different warmup count can legitimately change generation-complete latency.
The Prometheus textfile schema intentionally moved from old path-specific metric names to stable names with labels. New runs emit `slm_qwen_optimizer_generation_latency_seconds{latency_source="<source>",quantile="<quantile>",max_tokens="<tokens>",benchmark_iterations="<count>",benchmark_warmup_iterations="<count>"}` plus `slm_qwen_optimizer_generation_throughput_tokens_per_second` and `slm_qwen_optimizer_generation_latency_context` with the same benchmark-context labels. Historical `.prom` artifacts may still contain the old `slm_qwen_optimizer_trial_search_latency_p95_seconds` and `slm_qwen_optimizer_trial_deployment_latency_p95_seconds` names, but new dashboards and runbooks should query the labeled generation-latency metrics.
`SLM_QWEN_ADAPTIVE_REJECT_LEARNING_ENABLED` controls adaptive learning from quality-gate rejects. The default is `1`, which records reject distributions and down-weights future candidates in regions that exceed `SLM_QWEN_ADAPTIVE_REJECT_MIN_SAMPLES` and `SLM_QWEN_ADAPTIVE_REJECT_CONFIDENCE_THRESHOLD`. `SLM_QWEN_ADAPTIVE_REJECT_PRUNING_ENABLED` defaults to `0`; set it to `1` only when high-confidence reject regions should be hard-pruned before evaluation. The defaults are `SLM_QWEN_ADAPTIVE_REJECT_MIN_SAMPLES=50`, `SLM_QWEN_ADAPTIVE_REJECT_CONFIDENCE_THRESHOLD=0.85`, and `SLM_QWEN_ADAPTIVE_REJECT_MAX_BIAS_MULTIPLIER=0.5`.
`SLM_QWEN_ADAPTIVE_SEARCH_WEIGHTS_ENABLED` controls model-local adaptive search weighting for depth and width pruning choices. The default is `1`. Unlike reject-only feedback, adaptive search weights combine quality-gate reject rate, pass rate, best observed reward, Pareto/finalist contribution, coverage pressure, and low-sample uncertainty so the optimizer can discover model-specific high-risk and high-upside regions without hard-coded layer IDs or Qwen-specific pruning preferences. `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_DIMENSIONS` defaults to `depth_removed_count,depth_bucket,depth_layer,width_keep_ratio,width_target_family,width_group_layer`; exact `width_group_id` is intentionally excluded because it is usually too sparse early in a run.
The default soft-weighting controls are `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_SAMPLES=50`, `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REWARD_WEIGHT=1.0`, `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_REJECT_WEIGHT=0.75`, `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_EXPLORATION_WEIGHT=0.5`, `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_COVERAGE_WEIGHT=0.75`, `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MIN_WEIGHT=0.20`, and `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_MAX_WEIGHT=2.50`. These defaults let the search damp weak regions and boost promising or under-sampled regions while preserving exploration. `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNING_ENABLED` defaults to `0`; when enabled it requires `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_MIN_SAMPLES=200` and `SLM_QWEN_ADAPTIVE_SEARCH_WEIGHT_HARD_PRUNE_REJECT_RATE=0.95` before a region can be assigned a zero sampling weight.
Use the adaptive search weight summary and Grafana panels to understand what the optimizer learned during a run. A damped depth or width region means run evidence made it less attractive, not that the region is globally bad for every model. A boosted region means the run has reward, coverage, or uncertainty evidence supporting more exploration. Compare future model runs by these learned metrics rather than carrying forward Qwen-specific layer or family assumptions.
For host-local toaster runs, set `CUDA_VISIBLE_DEVICES=1,2` before launching Python so the local display GPU is not exposed. For k3s Job runs, set search and benchmark worker devices with in-container CUDA ordinals, not host physical GPU IDs. A pod that requests two GPUs normally sees them as `0,1`, even when the host physical devices are `1,2`.

Search parallelism, baseline parallelism, and finalist benchmark parallelism are separate controls:

- `SLM_QWEN_SEARCH_GPU_DEVICES=0,1`, `SLM_QWEN_SEARCH_PARALLELISM=2`, and `SLM_QWEN_SEARCH_WORKERS_PER_GPU=1` run two Optuna search trials concurrently in the optimizer pod. The coordinator process owns Optuna suggestions, duplicate-recipe pruning, deadline/trial stop conditions, and checkpoint materialization. Worker processes each keep a resident model evaluator on their assigned in-pod CUDA ordinal and return trial results to the coordinator for MLflow/report logging.
- `SLM_QWEN_SEARCH_WORKERS_PER_GPU` allows multiple search workers to share each configured search GPU when there is memory headroom. For example, `SLM_QWEN_SEARCH_GPU_DEVICES=0,1`, `SLM_QWEN_SEARCH_PARALLELISM=4`, and `SLM_QWEN_SEARCH_WORKERS_PER_GPU=2` derive internal worker assignments `0,1,0,1`; do not set duplicate GPU IDs in `SLM_QWEN_SEARCH_GPU_DEVICES` itself. Start with `2` only after a smoke run confirms memory headroom, because each worker keeps a resident model evaluator and excessive density can surface as worker OOM failures.
- `SLM_QWEN_BASELINE_GPU_DEVICES=0,1` and `SLM_QWEN_BASELINE_MAX_PARALLELISM=2` run baseline tinyBenchmarks accuracy and original-model latency/throughput workers concurrently before search. When the tinyBenchmarks task list contains multiple task names, the optimizer shards those tasks across baseline workers; when the configured task is a single indivisible group such as `tinyBenchmarks`, workers run replicated baseline measurements on each GPU and the report preserves per-GPU metrics under `baseline.gpu.<device>.*`.
- `SLM_QWEN_FINALIST_MATERIALIZATION_PARALLELISM=2` runs retained finalist materialization and KD in isolated worker subprocesses before finalist benchmarking. `SLM_QWEN_KD_GPU_DEVICES=0,1` sets the CUDA devices visible to each materialization/KD worker; leave it unset to preserve the pod's existing CUDA visibility. In v1 every materialization worker receives the same KD GPU device set, so use this only after confirming memory headroom for concurrent KD workers.
- `SLM_QWEN_BENCHMARK_GPU_DEVICES=0,1` and `SLM_QWEN_BENCHMARK_MAX_PARALLELISM=2` benchmark retained finalist candidates concurrently after search and finalist KD complete. Use these for deployment-latency benchmarking; they do not change how many search trials run at the same time and do not change KD device placement.

In lean mode, finalist KD and finalist benchmarking are isolated phases. The optimizer first materializes selected candidates and runs KD with `SLM_QWEN_KD_DEVICE_STRATEGY`, `SLM_QWEN_KD_TEACHER_DEVICE`, `SLM_QWEN_KD_STUDENT_DEVICE`, and optionally `SLM_QWEN_KD_GPU_DEVICES`. With `SLM_QWEN_FINALIST_MATERIALIZATION_PARALLELISM=1`, this phase is serial. With a value greater than one, each worker writes JSONL evidence under `materialization-worker-evidence/` and a failed worker marks only its assigned candidates as materialization failures. After candidates are KD-complete, benchmark workers load finalized artifacts with one `CUDA_VISIBLE_DEVICES=<device>` assignment per worker. This keeps deployment-latency measurements isolated from KD training activity.

If `SLM_QWEN_BASELINE_GPU_DEVICES` or `SLM_QWEN_BENCHMARK_GPU_DEVICES` is unset and the k3s launcher requests more than one GPU with the corresponding max parallelism greater than one, the launcher derives `0,1,...` from `K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT`. Search devices and search parallelism are also derived from `K3S_QWEN_MULTI_OBJECTIVE_GPU_COUNT`, so the default two-GPU toaster Job uses `SLM_QWEN_SEARCH_GPU_DEVICES=0,1`, `SLM_QWEN_SEARCH_PARALLELISM=2`, and `SLM_QWEN_SEARCH_WORKERS_PER_GPU=1`, while an explicitly requested one-GPU pod safely uses `SLM_QWEN_SEARCH_GPU_DEVICES=0` and `SLM_QWEN_SEARCH_PARALLELISM=1`. Final reports, MLflow summary params, and Prometheus metrics expose `search_workers_per_gpu`, effective worker assignments, per-GPU worker density, requested/effective finalist materialization parallelism, KD GPU device count, and materialization worker failures so the observed run can be audited after launch.

Before launching a smoke run that exercises parallel finalist materialization, confirm there is no active Qwen optimizer job in the target namespace with `kubectl get jobs -n slm-training` and no running Qwen optimizer pod with `kubectl get pods -n slm-training`.
Set `SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION=1` for long lean soaks that should periodically materialize current top candidates before the run finishes. Use `SLM_QWEN_CHECKPOINT_INTERVAL_TRIALS`, `SLM_QWEN_CHECKPOINT_INTERVAL_SECONDS`, `SLM_QWEN_CHECKPOINT_TOP_K`, and `SLM_QWEN_CHECKPOINT_RETENTION_LIMIT` to control trigger frequency, selected candidates, and retained local checkpoint generations.
Set `SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS` for short soaks to bound `generate_until` tasks such as `tinyGSM8k`. Leave it unset when preserving the tinyBenchmarks task defaults is more important than predictable soak duration.
`SLM_QWEN_MIN_FREE_DISK_GB` controls the minimum free disk guard. The default is `50` GiB.

Every Qwen optimization job must declare its prompt source. There is no built-in heldout prompt fallback. Set `SLM_QWEN_PROMPT_SOURCE=prompt_file` with `SLM_QWEN_HELDOUT_PROMPT_FILE=/path/to/quality-prompts.txt` for file-backed quality proxy prompts. Optional `SLM_QWEN_KD_PROMPT_FILE` and `SLM_QWEN_BENCHMARK_PROMPT_FILE` can split KD and reserved benchmark prompt manifests; when omitted, the heldout prompt file is reused for those split manifests.

Set `SLM_QWEN_PROMPT_SOURCE=tinybenchmarks` to derive deterministic `quality_proxy`, `kd`, and `benchmark` prompt splits from tinyBenchmarks source rows. Configure `SLM_QWEN_TINYBENCHMARK_SPLIT_DATASETS`, for example `mmlu,winogrande,gsm8k`; optionally set equal-or-normalized `SLM_QWEN_TINYBENCHMARK_SPLIT_DATASET_WEIGHTS`, `SLM_QWEN_TINYBENCHMARK_SPLIT_RATIOS` such as `quality_proxy=0.20,kd=0.30,benchmark=0.50`, `SLM_QWEN_TINYBENCHMARK_SPLIT_SEED`, `SLM_QWEN_TINYBENCHMARK_SPLIT_VERSION`, and `SLM_QWEN_TINYBENCHMARK_SPLIT_SOURCE_FILE` for a local JSON/JSONL manifest. The run writes `qwen-prompt-split-manifest.json` and reports requested datasets, weights, split ratios, eligible counts, split counts by dataset, and split hashes in final reports and MLflow summary params. Startup fails if the source is missing, invalid, empty, or creates overlapping split instances.

Resident search workers cache the tokenized heldout prompts and left-padded search benchmark prompts when the evaluator is created. Repeated candidate evaluations reuse those device-resident tensors when prompt text is unchanged, which removes repeated tokenization and host-to-device transfer from the search hot path without changing candidate masks, Optuna suggestions, quality-gate semantics, or report lineage. If a caller changes heldout or benchmark prompts for a later evaluator call, the evaluator prepares a matching one-off batch for that call and reports the cache miss in the quality-search report `prompt_cache` field.

## Width-pruning group discovery

Width-pruning group discovery is enabled by default and is skipped when all configured width keep ratios are `1.0`. When enabled, it runs once before Optuna or deterministic trial search and produces:

- `qwen-width-pruning-group-map.json`: immutable preflight artifact with model ID, discovery config, layers, group IDs, channel indices, and artifact hash
- report fields: `width_pruning_group_map_path` and `width_pruning_group_map_hash`
- Loki-friendly JSON logs with `event=qwen_width_pruning_discovery` for start, per-layer discovery, and completion
- high-level optimizer stage logs with `event=qwen_optimizer_stage`

Use `--disable-width-group-discovery` only for compatibility/debug runs. Use `--width-group-discovery-max-workers` to constrain parallel per-layer discovery, and `--width-group-include-weight-magnitude` to add static weight-magnitude scores to discovered groups.

When width pruning is active and a group map is available, the optimizer samples explicit structured decision variables:

- `width_keep_ratio` for global WKR mode, or `width_keep_ratio__target_<target>` when `SLM_QWEN_WIDTH_KEEP_RATIOS_BY_TARGET` is set
- `width_target_family`
- `width_layer_index`
- `width_group_combo_index__...`, keyed by the selected target, layer, and derived group count

The resolved candidate params and recipe still include `width_keep_ratio`, `width_keep_ratio_source`, `width_keep_ratio_target_family`, `width_keep_ratio_by_target`, `width_group_count`, and the exact `width_group_ids` used by the trial. Group IDs are selected only from the discovered dependency-safe map; unknown group references fail validation before objective evaluation. The search space can constrain width group layer range, target family, and maximum groups per trial through `QwenMultiObjectiveSearchSpace`.

Global WKR remains the default and preserves legacy Optuna parameter names and recipe keys. Target-specific WKR samples `width_target_family` first, then selects the ratio from that target's configured list or from the global fallback. Target-specific recipe keys include `width_source=target` and `width_target=<target>` so duplicate detection, MLflow params, candidate recipes, and reports can distinguish otherwise similar recipes across `self_attn` and `mlp`.

`width_keep_ratio` now defines the requested structured width-pruning budget for the selected target/layer bucket. The optimizer computes `1.0 - width_keep_ratio` as the requested prune ratio, converts that into a target affected-channel budget for the bucket, derives a target group count, and then applies `width_group_max_groups_per_trial` as an upper safety cap. For equal-size groups this behaves like a group-count budget. For unequal-size groups, the affected-channel budget is primary and the realized affected channels may differ from the target depending on which dependency-safe groups are selected.

For materialized structural width finalists, manifest and report fields use the actual selected surgery groups as the canonical intervention. `width_group_count`, `width_selected_group_count`, `width_selected_group_ids`, and `width_budget_realized_group_count` describe the groups that were structurally removed. Broad or historical search-mask counts remain available under `search_width_mask_*` fields, such as `search_width_mask_group_count`, so they cannot be mistaken for the deployable candidate intervention.

During timed quality search, selected structured `width_group_ids` are exclusive masks. In this mode `width_keep_ratio` is retained as budget metadata and does not also apply broad dense ratio masks across every matching module. Ratio-only candidates with no `width_group_ids` continue to use the legacy broad ratio mask path. Search artifacts expose `width_keep_ratio_role`, `structured_group_count`, `structured_module_mask_count`, and `broad_ratio_group_count` so operators can confirm which mask path was used.

Candidate params, recipes, MLflow params, and report artifacts record requested versus realized budget fields:

- `width_prune_ratio_requested`
- `width_budget_total_affected_channels`
- `width_budget_target_affected_channels`
- `width_budget_target_group_count`
- `width_budget_realized_group_count`
- `width_budget_realized_affected_channels`
- `width_budget_group_count_cap`
- `width_budget_cap_applied`

For example, with `width_keep_ratio=0.95`, a bucket with 100 one-channel groups requests a 5-channel budget. If `width_group_max_groups_per_trial=3`, only 3 groups can be selected, `width_budget_cap_applied=true`, and reports show the realized 3-channel budget rather than implying a full 5-channel prune occurred.

Width-group slot order is only an Optuna parameterization detail. The optimizer samples later `width_group_id_N` slots from the remaining groups in the selected target/layer bucket, so one trial cannot select the same group twice. After sampling, the resolved mask set is canonicalized by the discovered group ordinal before building `width_group_ids` and `recipe_id`; for example, selecting `groupA` then `groupB` and selecting `groupB` then `groupA` both represent the same mask set and produce the same recipe key. `width_group_count` is capped to the selected bucket size, even when `width_group_max_groups_per_trial` is larger than the available groups.

`SLM_QWEN_WIDTH_GROUP_SEARCH_MODE=prefiltered_categorical_bundles` switches width selection from slot-indexed choices to a deterministic catalog of fully realized, prefiltered recipe bundles. The catalog is built after materialization filtering, so `hf_structural` runs only expose bundles made from MLP-compatible groups, uniform all-layer attention choices, or layer-local complete-GQA-unit attention choices that survived preflight. The optimizer samples `width_recipe_trait_key` and a trait-specific `width_recipe_bundle_id` with native Optuna categorical distributions, preserving nominal semantics for width choices while keeping each parameter's value space stable across the study.

Bundle traits summarize target family, layer bucket, attention mode, score bucket, and affected-channel bucket. The bundle itself records the concrete `width_group_choice_ids`, expanded `width_group_ids`, realized group count, affected-channel budget, scores, and score ranks. Reports include `width_group_search_mode`, `width_recipe_bundle_catalog_summary`, and trial-level `width_recipe_*` fields in JSON, CSV, candidate recipes, MLflow summary params, and `qwen-finalist-summary.md`. Runs also write `qwen-width-recipe-bundle-catalog.json`, which records the deterministic catalog summary and the sampled bundles observed during the run.

Recommended starting controls for this mode are the defaults unless a diagnostic run needs a smaller catalog: seed `1347`, catalog target `5000`, hard cap `50000`, per-stratum limit `32`, and ranked selection enabled. Use `SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_TARGET=2000` for short diagnostic jobs and `10000` to `25000` for longer search jobs after the catalog shape has been validated. Ranked selection uses static group scores when available; otherwise the catalog order is seeded and repeatable.

Finalist report intervention summaries show the selected width group IDs, not only the group count. For example, `width mlp keep 0.99 group_ids [layer20-mlp-channel0]` means that exact discovered group was pruned; if a legacy or partial trial record has no `width_group_ids`, the summary falls back to `group_count <n>`.

The CLI and toaster runners expose the same structured constraints:

- `--width-group-layer-min` / `SLM_QWEN_WIDTH_GROUP_LAYER_MIN`
- `--width-group-layer-max` / `SLM_QWEN_WIDTH_GROUP_LAYER_MAX`
- `--width-group-targets` / `SLM_QWEN_WIDTH_GROUP_TARGETS`
- `--width-group-max-groups-per-trial` / `SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL`
- `--width-group-max-groups-per-trial-by-target` / `SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL_BY_TARGET`
- `--width-group-search-mode` / `SLM_QWEN_WIDTH_GROUP_SEARCH_MODE`
- `--width-recipe-bundle-catalog-seed` / `SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_SEED`
- `--width-recipe-bundle-catalog-target` / `SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_TARGET`
- `--width-recipe-bundle-catalog-hard-cap` / `SLM_QWEN_WIDTH_RECIPE_BUNDLE_CATALOG_HARD_CAP`
- `--width-recipe-bundle-per-stratum-limit` / `SLM_QWEN_WIDTH_RECIPE_BUNDLE_PER_STRATUM_LIMIT`
- `--disable-width-recipe-bundle-ranked-selection` / `SLM_QWEN_WIDTH_RECIPE_BUNDLE_RANKED_SELECTION_ENABLED=0`
- `--width-materialization-policy` / `SLM_QWEN_WIDTH_MATERIALIZATION_POLICY`
- `--enable-uniform-attention-width-pruning` / `SLM_QWEN_UNIFORM_ATTENTION_WIDTH_PRUNING_ENABLED`
- `--uniform-attention-heads-removed-per-layer` / `SLM_QWEN_UNIFORM_ATTENTION_HEADS_REMOVED_PER_LAYER`
- `--enable-layer-local-attention-width-pruning` / `SLM_QWEN_LAYER_LOCAL_ATTENTION_WIDTH_PRUNING_ENABLED`

By default, the k3s Job launcher uses the Kubernetes Job name as the MLflow experiment name and `SLM_QWEN_MULTI_RUN_ID` as the Optuna study name. This keeps each Job in its own MLflow experiment while preserving the optimizer run id for lineage. Candidate MLflow runs are named by candidate id, for example `trial-0688-660774e`; the baseline and summary runs are named `baseline-original` and `lean-summary`.

## Width-Random Short Soak

Use this command for a 2-trial seeded-random width-pruning smoke after 12.1 is available. It keeps lean finalist materialization enabled and allows the current dense fallback explicitly until structural width compaction lands in Epic 12 (#184). This is the preferred k3s Job path.

```bash
K3S_QWEN_MULTI_OBJECTIVE_IMAGE=slm-optimizer:local \
SLM_QWEN_MULTI_RUN_ID=width-random-short-soak-$(date -u +%Y%m%dT%H%M%SZ) \
SLM_QWEN_MULTI_ROOT=/tmp/slm-optimizer-width-random-k3s-short-soak \
SLM_QWEN_MULTI_EXPERIMENT=width-random-short-soak \
SLM_QWEN_MULTI_STUDY=width-random-short-soak \
SLM_QWEN_MULTI_TRIALS=2 \
SLM_QWEN_TINYBENCH_TASKS=tinyBenchmarks \
SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS=256 \
SLM_QWEN_WIDTH_KEEP_RATIOS=0.95 \
SLM_QWEN_WIDTH_TARGETS=self_attn,mlp \
SLM_QWEN_MATERIALIZATION_POLICY=lean \
SLM_QWEN_FINALIST_TOP_K=2 \
SLM_QWEN_LATENCY_CALIBRATION_COUNT=2 \
SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK=1 \
SLM_QWEN_MIN_FREE_DISK_GB=50 \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

## Short-soak lifecycle gates

A 2-trial width-random short soak is only ready to promote into a longer soak when the k3s Job completes and lifecycle evidence is collected under `K3S_QWEN_LIFECYCLE_EVIDENCE_DIR`, defaulting to `/tmp/slm-optimizer-qwen-soak-lifecycle-evidence`.

The lifecycle validator records:

- `qwen-model-load-evidence.json`: model-load log evidence from the Job pod. Lean search should show at most one load sequence for the resident runtime. Override `K3S_QWEN_MODEL_LOAD_REGEX` if the model runtime changes its log wording.
- `qwen-pod-rss-trend.json`: `container_memory_rss` samples after dropping warmup samples. Use this to confirm RSS is not climbing unboundedly after warmup.
- `prometheus-pod-rss-range.json` and `prometheus-pod-working-set-range.json`: raw Prometheus range-query evidence for pod memory.
- `qwen-prometheus-scrape-health.json`: active Prometheus target health for apiserver, kubelet, node-exporter, DCGM, and kube-state-metrics matching `K3S_QWEN_REQUIRED_PROM_TARGET_REGEX`.
- `qwen-multi-objective-job.log`: complete pod log evidence for trial count, width-pruning discovery, materialization, tinyBenchmarks, and cleanup review.

Short-soak checklist before scheduling a long soak:

- Model lifecycle: `observed_model_load_count <= K3S_QWEN_EXPECTED_MODEL_LOAD_COUNT_MAX`, default `1`.
- Memory lifecycle: RSS has enough post-warmup samples and does not show obvious unbounded growth over the short run.
- Scrape health: required Prometheus targets are present and `up` during the run window.
- Artifact retention: finalist materialization artifacts are retained and non-finalist calibration artifacts are cleaned according to the materialization policy.
- Memory cleanup: per-trial mask application and temporary materialization cleanup complete without leaked active trial directories.
- Output persistence: `qwen-multi-objective-report.json`, `qwen-multi-objective-trials.csv`, Pareto/ranking reports, MLflow runs, and lifecycle evidence are available outside the pod.
- Kubernetes resources: the Job requests and limits GPU resources, and long-soak resource limits are reviewed before increasing duration.

## Thorough 100-Trial E2E Smoke

Use this profile after the 2-trial width-random short soak passes and before scheduling a multi-hour unattended soak. It is intentionally more thorough than the short smoke and is expected to run longer than one hour because it combines 100 search trials, checkpoint materialization, 200 finalist KD epochs, finalist tinyBenchmarks, and 10-iteration deployment latency benchmarking.

The profile keeps checkpoint materialization enabled so the run can preserve deployable best-so-far artifacts before final finalist selection. Checkpoint tinyBenchmarks are intentionally disabled to reduce checkpoint runtime and disk pressure; final finalist tinyBenchmarks remain enabled.

```bash
RUN_ID=qwen-e2e-100trial-hfcache-$(date -u +%Y%m%dT%H%M%SZ)

K3S_QWEN_MULTI_OBJECTIVE_JOB_NAME="$RUN_ID" \
SLM_QWEN_MULTI_RUN_ID="$RUN_ID" \
SLM_QWEN_MULTI_ROOT="/var/lib/slm-optimizer/qwen-multi-objective/$RUN_ID" \
SLM_QWEN_MULTI_EXPERIMENT="$RUN_ID" \
SLM_QWEN_MULTI_STUDY="$RUN_ID" \
SLM_QWEN_MULTI_TRIALS=100 \
SLM_QWEN_MAX_DEADLINE_TRIALS=100000 \
SLM_QWEN_MATERIALIZATION_POLICY=lean \
SLM_QWEN_WIDTH_KEEP_RATIOS=0.90,0.95,0.99 \
SLM_QWEN_WIDTH_KEEP_RATIOS_BY_TARGET= \
SLM_QWEN_WIDTH_TARGETS=self_attn,mlp \
SLM_QWEN_WIDTH_GROUP_TARGETS=self_attn,mlp \
SLM_QWEN_WIDTH_GROUP_MAX_GROUPS_PER_TRIAL=1 \
SLM_QWEN_WIDTH_GROUP_LAYER_MIN= \
SLM_QWEN_WIDTH_GROUP_LAYER_MAX= \
SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY=none \
SLM_QWEN_WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET= \
SLM_QWEN_KD_MODE=qwen-teacher-student \
SLM_QWEN_KD_EPOCHS=200 \
SLM_QWEN_KD_DEVICE_STRATEGY=auto \
SLM_QWEN_KD_TEACHER_DEVICE= \
SLM_QWEN_KD_STUDENT_DEVICE= \
SLM_QWEN_KD_OPTIMIZER=sgd \
SLM_QWEN_KD_TORCH_DTYPE=auto \
SLM_QWEN_KD_ALLOW_HIGH_MEMORY=0 \
SLM_QWEN_KD_GPU_DEVICES=0,1 \
SLM_QWEN_FINALIST_MATERIALIZATION_PARALLELISM=2 \
SLM_QWEN_FINALIST_TOP_K=2 \
SLM_QWEN_PARETO_FINALIST_TOP_K=2 \
SLM_QWEN_LATENCY_CALIBRATION_COUNT=2 \
SLM_QWEN_DISABLE_LATENCY_CALIBRATION=0 \
SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION=1 \
SLM_QWEN_CHECKPOINT_INTERVAL_TRIALS=30 \
SLM_QWEN_CHECKPOINT_INTERVAL_SECONDS=0 \
SLM_QWEN_CHECKPOINT_TOP_K=1 \
SLM_QWEN_CHECKPOINT_RETENTION_LIMIT=1 \
SLM_QWEN_CHECKPOINT_SELECTION_MODE=best_so_far \
SLM_QWEN_CHECKPOINT_TINYBENCHMARKS=0 \
SLM_QWEN_TINYBENCH_TASKS=tinyBenchmarks \
SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS=256 \
SLM_QWEN_BENCHMARK_ITERATIONS=10 \
SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS=64 \
SLM_QWEN_BENCHMARK_GPU_DEVICES=0,1 \
SLM_QWEN_BENCHMARK_MAX_PARALLELISM=2 \
SLM_QWEN_ALLOW_WIDTH_DENSE_FALLBACK=1 \
SLM_QWEN_MIN_FREE_DISK_GB=50 \
SLM_QWEN_MIN_CUDA_COMPUTE_CAPABILITY=7.0 \
SLM_QWEN_RUN_UNTIL= \
SLM_QWEN_MIN_DURATION_SECONDS= \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

Before launch, confirm the rendered k3s Job manifest contains the requested environment values, especially `SLM_QWEN_CHECKPOINT_TINYBENCHMARKS=0`, `SLM_QWEN_KD_EPOCHS=200`, `SLM_QWEN_BENCHMARK_ITERATIONS=10`, and `SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS=64`.

Expected outputs:

- original-model baseline quality and latency metrics before search starts
- up to 100 search trials unless the run fails or exhausts the configured search space
- best-so-far checkpoint materialization around completed trials 30, 60, and 90
- checkpoint metrics showing `checkpoint.tinybenchmarks_skipped=1`
- finalist Qwen teacher-student KD with 200 epochs
- finalist tinyBenchmarks results
- finalist and checkpoint deployment latency benchmarks using 10 measured iterations and 64 max new tokens
- MLflow candidate runs plus summary metrics for search, checkpoint, finalist, KD, tinyBenchmarks, and latency stages
- `qwen-multi-objective-report.json`, `qwen-multi-objective-trials.csv`, `qwen-checkpoint-materialization-report.json`, Pareto/ranking reports, and lifecycle evidence

Post-run checklist:

- `kubectl get job -n slm-training "$RUN_ID"` shows a completed Job or the failure is explained by pod logs.
- The MLflow experiment named by the Kubernetes Job name, or by explicit `SLM_QWEN_MULTI_EXPERIMENT` override, contains the `baseline-original` run, `trial-{trial #}-{hash}` candidate runs, and `lean-summary` metrics.
- `qwen-checkpoint-materialization-report.json` exists when at least one checkpoint interval is reached.
- Finalist candidate directories contain deployable artifacts and manifests.
- Benchmark reports record `max_new_tokens=64` and 10 measured iterations.
- Local disk remains above the configured free-space guard, and retained checkpoint artifacts are limited by `SLM_QWEN_CHECKPOINT_RETENTION_LIMIT=1`.

## Materialization policies

- `lean`: default. Trials run quality search and record recipe/quality metadata without calling candidate materialization for every trial. After search and finalist selection complete, only finalist trials are materialized, evaluated with tinyBenchmarks, and benchmarked for deployable latency. Non-finalist trials keep recipe and metric data with an empty artifact URI.
- `per-trial`: compatibility/debug mode. Every accepted trial is materialized, evaluated with tinyBenchmarks, and latency benchmarked before the objective returns. This mode can consume substantial disk and should not be used for long toaster runs unless that behavior is intentional.

## Checkpoint finalist materialization

Checkpoint materialization is disabled by default. Enable it for long lean soaks where partial deployable artifacts are useful if the job is interrupted before final finalist materialization.

Example:

```bash
SLM_QWEN_ENABLE_CHECKPOINT_MATERIALIZATION=1 \
SLM_QWEN_CHECKPOINT_INTERVAL_TRIALS=25 \
SLM_QWEN_CHECKPOINT_INTERVAL_SECONDS=1800 \
SLM_QWEN_CHECKPOINT_TOP_K=2 \
SLM_QWEN_CHECKPOINT_RETENTION_LIMIT=1 \
SLM_QWEN_CHECKPOINT_SELECTION_MODE=best_so_far \
SLM_QWEN_CHECKPOINT_TINYBENCHMARKS=1 \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

Trigger controls are OR conditions: a checkpoint runs when either a trial-number interval or wall-clock interval is reached. `SLM_QWEN_CHECKPOINT_SELECTION_MODE` controls what gets materialized when a checkpoint triggers:

- `best_so_far` is the default operational mode. Trial-number and wall-clock checkpoints rank completed trials with the same Pareto-plus-top-quality policy used for final finalists, materialize the current top-K candidates, evaluate tinyBenchmarks, benchmark deployment latency, and update the existing optimizer-owned MLflow candidate run. Use this mode for long unattended soaks where checkpointing should preserve the best deployable candidates found so far.
- `interval_aligned` is a diagnostic mode for trial-number checkpoints. Trial-number checkpoints are tied to the exact nonzero trial number that is evenly divisible by `SLM_QWEN_CHECKPOINT_INTERVAL_TRIALS`; for example, an interval of `30` targets trials `30`, `60`, `90`, and so on. If that interval-aligned trial produced an accepted candidate, the checkpoint materializes only that trial. If the interval-aligned trial was rejected or failed, the checkpoint records a skipped entry with the target trial number and reason instead of materializing a different top-ranked trial. Wall-clock checkpoints continue to use ranked best-so-far selection.

Set `SLM_QWEN_CHECKPOINT_TINYBENCHMARKS=0` to skip tinyBenchmarks for periodic checkpoint materializations only. Deployment latency benchmarking still runs for checkpoint candidates so retained checkpoint artifacts keep latency evidence.

Checkpoint outputs are clearly separated from final finalists:

- filesystem directories use `trial-*/checkpoint-XXXX-materialization`, `trial-*/checkpoint-XXXX-tinybenchmarks`, and `trial-*/checkpoint-XXXX-benchmark`
- aggregate metadata is written to `qwen-checkpoint-materialization-report.json`, including `trigger_type`, `interval_boundary`, `target_trial_number`, `selected_trials`, and `skipped_trials`; `target_trial_number` is populated only for interval-aligned trial checkpoints
- trial metrics include `checkpoint.materialized`, `checkpoint.rank`, `checkpoint.completed_trial_count`, and `checkpoint.retained`
- MLflow candidate runs receive the same checkpoint metrics and artifact URI updates without helper-owned duplicate runs

`SLM_QWEN_CHECKPOINT_RETENTION_LIMIT` bounds local checkpoint disk use by retaining only the latest N checkpoint generations. Pruned checkpoints keep their metadata in `qwen-checkpoint-materialization-report.json`, including candidate recipe, trial number, artifact URI/path, rank, trigger, and failure modes.

Set `SLM_QWEN_CHECKPOINT_TINYBENCHMARKS=0` to skip tinyBenchmarks for checkpoint materializations while still materializing checkpoint artifacts and preserving final finalist tinyBenchmarks. Checkpoint trial metrics include `checkpoint.tinybenchmarks_enabled`, `checkpoint.tinybenchmarks_ran`, and `checkpoint.tinybenchmarks_skipped` so MLflow and the checkpoint report show whether the expensive checkpoint quality benchmark was intentionally skipped.

## Materialization replay

Use replay when a completed search already exists and only finalist selection/materialization should be rerun. Replay does not rerun Optuna search and does not mutate the original job. The canonical replay input is `qwen-multi-objective-report.json`; CSV and table artifacts are diagnostic only.

Source priority is controlled by `SLM_QWEN_REPLAY_SOURCE_PRIORITY`:

- `mlflow_then_job_dir` is the default. It tries the MLflow summary run artifact first, then the completed job directory.
- `job_dir_then_mlflow` checks the completed job directory first, then MLflow.
- `mlflow_only` fails if MLflow does not contain `qwen-multi-objective-report.json`.
- `job_dir_only` fails if the completed job directory does not contain `qwen-multi-objective-report.json`.

Configure source identity with `SLM_QWEN_REPLAY_SOURCE_MLFLOW_RUN_ID` and/or `SLM_QWEN_REPLAY_SOURCE_JOB_DIR`. If neither configured source contains the report, replay fails with the checked source identifiers, source priority, and required artifact name.

MLflow replay sources use the summary run's root `qwen-multi-objective-report.json` artifact plus the selected trials' candidate-run quality artifacts. Replay-aware candidate runs log `qwen-quality-search-report.json` and `qwen-width-pruning-group-map.json` under `qwen-candidates/<candidate_id>/`; replay downloads those files into the replay output before materialization so the completed source run remains unchanged.

Trial selection modes:

- Explicit replay: set `SLM_QWEN_REPLAY_TRIAL_NUMBERS=12,87,203`. Selection defaults to `explicit`, or set `SLM_QWEN_REPLAY_SELECTION_MODE=explicit`. Each requested trial must exist, be `COMPLETE`, and contain materialization parameters.
- Heuristic replay: leave trial numbers empty or set `SLM_QWEN_REPLAY_SELECTION_MODE=heuristic`. Replay reconstructs completed trials from the source report and uses the same Pareto plus top-k finalist selection path as normal optimization, honoring current `SLM_QWEN_FINALIST_TOP_K`, `SLM_QWEN_PARETO_FINALIST_TOP_K`, and `SLM_QWEN_FINALIST_SELECTION_MODE`.

Replay uses current code defaults plus source report configuration context and explicit `SLM_QWEN_*` overrides from the replay job. Override examples include `SLM_QWEN_FINALIST_TOP_K=6`, `SLM_QWEN_PARETO_FINALIST_TOP_K=6`, `SLM_QWEN_FINALIST_SELECTION_MODE=throughput_first`, `SLM_QWEN_KD_EPOCHS=600`, and `SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS=64`. The replay report records source parameters, effective parameters, and detected user overrides. Set `SLM_QWEN_REPLAY_STRICT_SOURCE_CONFIG=1` to fail on missing source report sections that would otherwise be warnings.

Replay job names should include `replay`, for example `qwen-replay-<source-job>-<timestamp>`. Replay reports and MLflow summary tags include `slm.run_type=replay`, source run/job identifiers, source report path, selection mode, selected trial numbers, source config warnings, and baseline reuse decision.

## Objective priority controls

The optimizer uses Optuna with NSGA-II for two objectives: maximize quality and minimize latency. The default objective mode is `pareto`, which sends the raw search quality score and raw search p95 latency to NSGA-II. This preserves historical behavior and keeps existing quality/latency comparisons stable.

Use `SLM_QWEN_OBJECTIVE_PRIORITY_MODE=quality_saturated_latency` when the run should stop rewarding quality after a baseline-relative retention target and spend more search pressure on latency. In this mode, set `SLM_QWEN_OBJECTIVE_QUALITY_TARGET_RETENTION`, for example `0.85`, so quality is capped at `baseline_quality * target_retention` before the value is returned to NSGA-II. This makes candidates above the target retention comparable on latency instead of continuing to dominate solely because of small quality gains.

Optional multipliers are available:

- `SLM_QWEN_OBJECTIVE_QUALITY_WEIGHT` scales the transformed quality objective. Default: `1.0`.
- `SLM_QWEN_OBJECTIVE_LATENCY_WEIGHT` scales the transformed latency objective. Default: `1.0`.

Positive scaling alone does not change Pareto dominance in NSGA-II; the quality saturation target is the primary mechanism for shifting the search toward lower latency once quality is good enough. The final reports preserve raw `benchmark_score` and `latency_p95_seconds` and add `objective_quality_score`, `objective_latency_score`, `objective_quality_retention`, `objective_quality_saturated`, and `objective_priority_mode` to trial artifacts. MLflow summary params/metrics and Prometheus gauges expose the configured mode, weights, target retention, and saturated-trial count.

## Width-group importance scoring

Width-group discovery can attach deterministic local importance scores to dependency-safe width groups before search. This is separate from raw channel pruning: Optuna still selects dependency-safe groups, and scoring only changes which discovered groups are exposed to the search space.

Set `SLM_QWEN_WIDTH_GROUP_SCORE_STRATEGY=weight_magnitude` to score groups by the magnitude of their associated model weights during discovery. This automatically enables weight-magnitude capture even when `SLM_QWEN_WIDTH_GROUP_INCLUDE_WEIGHT_MAGNITUDE` is not set. The default `none` preserves the unscored structured baseline.

Set `SLM_QWEN_WIDTH_GROUP_SCORE_TOP_K_PER_BUCKET=N` with `weight_magnitude` to retain only the top N scored groups within each `(target_family, layer_index)` bucket. Leave it empty to rank all discovered groups without filtering.

Set `SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_MODE` to control persistent discovery caching. The default `auto` reads a valid model-local cache first, computes discovery on cache miss, and writes the computed group map back to cache. `disabled` bypasses persistent cache reads and writes. `overwrite` recomputes discovery and atomically replaces an existing cache entry.

Set `SLM_QWEN_WIDTH_GROUP_DISCOVERY_ORDER` to control source priority. The default `cache,cuda,cpu` uses a valid cache when available, otherwise attempts CUDA vectorized scoring before CPU vectorized scoring. Use `cache,cpu` to keep discovery scoring off the GPU.

Set `SLM_QWEN_WIDTH_GROUP_DISCOVERY_CACHE_DIR` only when the default model-local cache directory is not appropriate. By default, remote Hugging Face model IDs cache under the local model cache, such as `<HF_HOME>/hub/models--Qwen--Qwen2-1.5B/slm-optimizer/width-discovery/`; local model paths cache under `<model_path>/slm-optimizer/width-discovery/`.

Selected trial metadata includes `width_group_scores` and `width_group_score_ranks` in the candidate recipe, architecture descriptor, `qwen-multi-objective-trials.csv`, and `qwen-ranked-tradeoff-table.json`. Use these fields to compare scored selection against the structured baseline and to confirm whether selected groups came from the highest-ranked groups in their target/layer bucket.


## Standalone tinyBenchmarks for materialized candidates

Use this path when candidate models already exist and only the task-quality benchmark stage needs to be rerun. This is useful after a long lean search has produced checkpoint or finalist artifacts, or after the Hugging Face dataset cache has been repaired. Running this stage independently does not restart Optuna search, does not create new pruning recipes, and does not disturb the end-to-end optimization Job.

Prerequisites:

- The candidate directory exists on the node and contains `config.json`, tokenizer files, `model.safetensors` or model shards, `manifest.json`, and `pruning_metadata.json`.
- The pod can see a CUDA-capable GPU that satisfies the same compute-capability requirement as optimizer jobs. On toaster, expose only Titan RTX GPUs and do not expose the GT 1030 display GPU.
- The model cache and datasets cache are mounted into the pod. For offline/reproducible runs, pre-populate `/home/streamedge/.cache/huggingface/datasets` with all tinyBenchmarks datasets.
- Leave `SLM_QWEN_TINYBENCH_LIMIT` unset. tinyBenchmarks IRT aggregation requires the full selected item set.

The helper CLI is:

```bash
PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_tinybenchmarks \
  --run-id <candidate-run-id>-tinybenchmarks \
  --model-path <candidate-dir> \
  --output-dir <candidate-output-dir>/tinybenchmarks-rerun \
  --tasks tinyBenchmarks \
  --device cuda \
  --generation-max-tokens 256
```

By default, `--model-path` is treated as a local path with `local_files_only=True`. Do not pass `--allow-downloads` when benchmarking a materialized candidate directory; some `lm-eval` and `transformers` versions can then treat an absolute local path as a Hub repo ID. If the benchmark datasets need to be downloaded, enable network access through the environment and cache mount, but keep the model path local-files-only.

For toaster k3s, run the benchmark as a separate Job so it can use the second Titan RTX while a long optimizer Job continues on the first Titan RTX. This example benchmarks the two retained checkpoint candidates from one run and writes reports next to their trial artifacts:

```bash
ROOT=/var/lib/slm-optimizer/qwen-multi-objective/<run-id>
JOB=qwen-checkpoint-tinybench-retry-$(date -u +%Y%m%d%H%M%S)

kubectl delete job -n slm-training "$JOB" --ignore-not-found --wait=true
cat <<YAML | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: $JOB
  namespace: slm-training
  labels:
    app.kubernetes.io/name: slm-optimizer
    app.kubernetes.io/component: qwen-tinybenchmarks-retry
    slm.streamedge.io/run-type: checkpoint-tinybenchmarks-retry
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      runtimeClassName: nvidia
      nodeSelector:
        nvidia.com/gpu.present: "true"
      containers:
        - name: tinybenchmarks-retry
          image: localhost:5000/slm-optimizer:<tag>
          imagePullPolicy: IfNotPresent
          command: ["bash", "-lc"]
          args:
            - |
              set -euo pipefail
              export HF_HOME=/root/.cache/huggingface
              export HF_DATASETS_CACHE=/root/.cache/huggingface/datasets
              unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
              common=(--tasks tinyBenchmarks --device cuda --generation-max-tokens 256)

              PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_tinybenchmarks \
                --run-id <run-id>-trial-0542-7388d64-checkpoint-0003-rerun \
                --model-path "$ROOT/trial-0542/checkpoint-0003-materialization/trial-0542-7388d64" \
                --output-dir "$ROOT/trial-0542/checkpoint-0003-tinybenchmarks-rerun" \
                "${common[@]}"

              PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_tinybenchmarks \
                --run-id <run-id>-trial-0610-b5f07b7-checkpoint-0003-rerun \
                --model-path "$ROOT/trial-0610/checkpoint-0003-materialization/trial-0610-b5f07b7" \
                --output-dir "$ROOT/trial-0610/checkpoint-0003-tinybenchmarks-rerun" \
                "${common[@]}"
          env:
            - name: NVIDIA_VISIBLE_DEVICES
              value: GPU-d7dee215-0252-e4c1-0fee-7adfcbb754f8
            - name: NVIDIA_DRIVER_CAPABILITIES
              value: compute,utility
            - name: PYTHONPATH
              value: src
          volumeMounts:
            - name: qwen-output-root
              mountPath: /var/lib/slm-optimizer/qwen-multi-objective
            - name: hf-cache
              mountPath: /root/.cache/huggingface
          resources:
            requests:
              cpu: "4"
              memory: 24Gi
            limits:
              cpu: "12"
              memory: 64Gi
      volumes:
        - name: qwen-output-root
          hostPath:
            path: /var/lib/slm-optimizer/qwen-multi-objective
            type: DirectoryOrCreate
        - name: hf-cache
          hostPath:
            path: /home/streamedge/.cache/huggingface
            type: DirectoryOrCreate
YAML

kubectl get job -n slm-training "$JOB" -o wide
kubectl logs -n slm-training "job/$JOB" --tail=120 -f
```

If this stage fails with `Couldn't reach 'tinyBenchmarks/...' on the Hub (OfflineModeIsEnabled)`, populate or mount the Hugging Face datasets cache and rerun only this standalone stage. Once cached, future checkpoint and finalist tinyBenchmarks phases can run with offline mode enabled.

Outputs for each candidate are written under the supplied `--output-dir`:

- `qwen-tinybenchmarks-report.json`: normalized score, task scores, failure modes, runtime observations, and paths
- `qwen-tinybenchmarks-raw-results.json` or an lm-eval result subdirectory
- `qwen-tinybenchmarks-stdout.log`
- `qwen-tinybenchmarks-stderr.log`

Use `benchmark_score` and per-task entries in `task_scores` as candidate task-quality metrics. A non-empty `failure_modes` list means the candidate does not yet have valid task-quality evidence, even if the materialized model artifact itself exists.

## Latency calibration

Latency calibration is enabled by default in lean mode. The calibration sample includes all finalists first, then representative complete non-finalists until `latency_calibration_count` is reached. Calibration materializes selected candidates first, then benchmarks benchmark-ready artifacts serially or with benchmark workers when `SLM_QWEN_BENCHMARK_GPU_DEVICES` and `SLM_QWEN_BENCHMARK_MAX_PARALLELISM` enable parallel benchmarking. Finalist model artifacts are retained; non-finalist calibration model artifacts are deleted after benchmarking while their reports and metrics remain available.

Reports distinguish masked search latency, stage wall-clock time, and deployment latency with these fields:

- `baseline.latency_p95_seconds`
- `search_wall_clock_seconds`
- `search_latency_p95_seconds`
- `deployment_latency_p95_seconds`

The metric semantics are:

- `baseline.latency_p95_seconds`: p95 latency of the original, unmodified model. It is measured once before search with `SLM_QWEN_BENCHMARK_ITERATIONS` and `SLM_QWEN_BENCHMARK_MAX_NEW_TOKENS`.
- `search.latency_p95_seconds`: p95 latency of the masked, GPU-resident model during search. It uses search proxy settings from `SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS`, `SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS`, and `SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS` when set, otherwise it falls back to the deployment benchmark settings for compatibility.
- `deployment.latency_p95_seconds`: p95 latency of the materialized optimized model artifact after it is loaded from the candidate directory and benchmarked.
- `objective.latency_p95_seconds`: the latency value currently used by the optimizer objective. In lean search before materialization this is masked-search latency; after finalist materialization, and in `per-trial` mode, this is deployment latency. Source flags are logged with `objective.latency_source.search_masked` and `objective.latency_source.deployment`.
- `search.wall_clock_seconds`: operational stage duration for quality search. It includes setup and quality-evaluation work and is not a latency objective.

Benchmark model dtype is controlled by `SLM_QWEN_BENCHMARK_TORCH_DTYPE` and `--benchmark-torch-dtype`. The default `auto` resolves to `float16` for CUDA benchmark paths and `float32` for CPU benchmark paths. This setting is passed to baseline latency benchmarking, deployment latency benchmarking, and tinyBenchmarks model loading. Reports record `benchmark_torch_dtype` in run parameters and tinyBenchmarks artifacts record `requested_torch_dtype` and `resolved_torch_dtype` so operators can confirm baseline and finalist quality runs did not silently fall back to an unintended dtype.

Deployment benchmark equivalency is enforced by a `qwen-generation-benchmark-contract-v1` block emitted in each `qwen-candidate-benchmark-report.json` candidate row. The contract records prompt hash/count, max new tokens, warmup iterations, benchmark iterations, requested and resolved torch dtype, device, tokenizer padding side, generation kwargs, and latency semantics. Final reports compare the baseline deployment benchmark contract with every finalist or calibration deployment benchmark contract. A mismatch or missing deployment contract sets `benchmark_equivalence_summary.equivalent=false`, emits `qwen_benchmark_equivalence_failure` in logs, publishes `slm_qwen_optimizer_benchmark_equivalence_*` Prometheus gauges, and causes the optimizer exit reason `benchmark_equivalence_failed`. Search proxy benchmarks are intentionally excluded because they may use lighter token or iteration settings.

By default the baseline materialization report points at the original source model artifact instead of saving another copy. Set `SLM_QWEN_SAVE_BASELINE_ARTIFACT=1` or pass `--save-baseline-artifact` only when a run needs a persisted local baseline copy for forensic comparison. Keeping the default disabled avoids duplicate baseline model storage while still benchmarking the same source artifact with the same deployment benchmark contract.

Generation benchmark GPU memory fields are allocator-local measurements from the process that loads and benchmarks the model. They should be compared with DCGM residency metrics as complementary signals, not identical measurements:

- `gpu_memory_model_loaded_mb`: allocator memory after tokenizer/model load and before generation.
- `gpu_memory_model_load_delta_mb`: allocator increase from before model load to the loaded-model checkpoint.
- `gpu_memory_generation_peak_delta_mb`: allocator peak increase during the generation loop after the generation peak counter is reset.
- `gpu_memory_peak_mb`: allocator peak during generation after peak reset. This is the legacy field and does not include the full phase residency before the reset.
- `gpu_memory_reserved_mb`: allocator-reserved memory after generation, when available from PyTorch.
- `gpu_memory_peak_scope`: scope label for `gpu_memory_peak_mb`, currently `generation_allocator_after_reset`.

Calibration metrics include search-to-deployment error seconds, search-to-deployment error percent, and search-to-deployment rank correlation when at least two calibrated samples are available.

Latency proportionality analysis extends calibration by asking whether differences between masked search proxy latencies track differences between materialized deployment latencies. The optimizer writes `qwen-latency-calibration-analysis.json`, `qwen-latency-calibration-pairs.csv`, and `qwen-latency-calibration-proxy-vs-deployment.png` when reports are generated. These artifacts compare calibrated candidates pairwise and summarize whether the search proxy is directionally and proportionally useful for optimization.

Quality calibration analysis asks a narrower question: whether the masked search quality proxy preserves the ordering of materialized tinyBenchmarks quality. The optimizer writes `qwen-quality-calibration-analysis.json`, `qwen-quality-calibration-summary.csv`, and `qwen-quality-calibration-pairs.csv` when reports are generated. Because `quality.proxy_score` and `tinybenchmarks.composite_score` are mismatched units, this analysis reports only rank correlation, directional agreement, sample and pair counts, and health status. It intentionally does not compute R-squared, absolute error, residual, or proportionality metrics for quality.

Calibration health is classified as `strong`, `weak`, or `insufficient`. Defaults classify calibration as weak when `relative_gap_aligned_rate < 0.5`, `directional_agreement_rate < 0.6`, or `r_squared < 0.25`; fewer than three calibrated samples is `insufficient` because a single pair can only provide direction-limited evidence. The report records `calibration_health_status`, `weak_calibration`, `calibration_health_warning`, and the exact `calibration_health_reasons`. MLflow and Prometheus expose the same warning state with metrics such as `latency.calibration.weak_calibration`, `latency.calibration.calibration_health_warning`, `slm_qwen_optimizer_latency_calibration_weak`, and `slm_qwen_optimizer_latency_calibration_health_status`.

Quality calibration health uses the same `strong`, `weak`, and `insufficient` labels, but fewer than two samples is the insufficient state because one materialized candidate cannot support pairwise ordering or rank correlation. Weak quality calibration is triggered by unavailable or below-threshold directional agreement or rank correlation. The final report surfaces this as `quality_calibration_analysis_summary`, `quality_calibration_artifacts`, MLflow params such as `quality_calibration_health_status`, MLflow metrics such as `quality.calibration.rank_correlation` and `quality.calibration.directional_agreement_rate`, and Prometheus metrics such as `slm_qwen_optimizer_quality_calibration_weak` and `slm_qwen_optimizer_quality_calibration_health_status`.

When calibration is weak, deployment benchmark results should be treated as the source of truth for finalist latency and throughput claims. `SLM_QWEN_ENABLE_DEPLOYMENT_CONFIRMED_FINALIST_RANKING=1` or `--enable-deployment-confirmed-finalist-ranking` changes the finalist report ordering after deployment benchmarks are available, ranking finalized candidates by deployment throughput and latency while keeping the original search proxy metrics and selection reasons visible. The default is warn-and-annotate only.

Key proportionality fields:

- `latency.calibration.directional_agreement_rate`: share of calibrated candidate pairs where the search proxy and deployment benchmark agree on which candidate is slower or faster. Higher means search latency is directionally useful.
- `latency.calibration.pearson_correlation`: linear correlation between search p95 and deployment p95. Higher means absolute latency values move together.
- `latency.calibration.rank_correlation`: rank correlation between search p95 and deployment p95. Higher means ordering is preserved even if the relationship is not linear.
- `latency.calibration.linear_slope` and `latency.calibration.linear_intercept`: fitted relationship `deployment ~= slope * search + intercept`. A nonzero intercept can indicate fixed deployment overhead that search does not capture.
- `latency.calibration.r_squared`: how much deployment-latency variation is explained by the fitted search-latency relationship. Low R-squared means the search proxy is not proportional enough for strong latency claims.
- `latency.calibration.mean_absolute_error_seconds` and `latency.calibration.mean_absolute_percentage_error`: average absolute gap between search proxy latency and deployment latency.

Interpretation guidance:

- Strong rank correlation with weak R-squared means the proxy may pick relatively faster candidates but should not be used to estimate deployment latency magnitude.
- Strong R-squared with a nonzero intercept means the proxy tracks deployment latency proportionally, but deployment has a fixed overhead shift.
- Poor directional agreement means the proxy is not reliable for latency optimization in that run shape.
- `weak_non_comparable_tracking` means the run had at least three calibrated samples but no comparable candidate pairs. Pairwise calibration compares `search_delta = search_latency_a - search_latency_b` with `deployment_delta = deployment_latency_a - deployment_latency_b`; if either side is zero, that pair provides no directional evidence because the proxy or deployment benchmark did not say which candidate was faster. When all pairs are tied or flat on search p95 or deployment p95, rank correlation, R-squared, and directional agreement can be unavailable, so the run must be treated as weak proxy tracking rather than moderate evidence.
- Fewer than two calibrated samples cannot support correlation or pairwise analysis. Two samples can show one directional comparison, but three or more samples are needed before treating proportionality as meaningful.

## Baseline comparison

Each optimizer run first evaluates `baseline-original`, the unmodified `Qwen/Qwen2-1.5B` model. The baseline uses the same model ID, local-files policy, device, tinyBenchmarks task list, benchmark iteration count, and generation token count as the candidate run.

The baseline output is written under `baseline/`, including `baseline/qwen-baseline-report.json`, and is also included in `qwen-multi-objective-report.json` as `baseline_metrics`.

Baseline metrics include:

- `baseline.heldout_loss` and `baseline.perplexity`
- `baseline.tinybenchmarks.composite_score`
- `baseline.latency_p50_seconds` and `baseline.latency_p95_seconds`
- `baseline.tokens_per_second`, `baseline.gpu_memory_peak_mb`, `baseline.gpu_memory_model_loaded_mb`, `baseline.gpu_memory_generation_peak_delta_mb`, `baseline.gpu_memory_reserved_mb`, and `baseline.load_time_seconds`
- `baseline.parallel_enabled`, `baseline.parallel_worker_count`, and per-GPU `baseline.gpu.<device>.*` metrics when baseline parallelism is enabled

Parallel baseline aggregation rules:

- Per-GPU metrics are always preserved under `baseline.gpu.<device>.*`.
- `baseline.tinybenchmarks.composite_score` and `baseline.objective.benchmark_score` are weighted by each worker's assigned tinyBenchmarks task coverage. For example, if GPU 0 runs two requested task names and GPU 1 runs one requested task name, GPU 0 contributes twice the weight to the aggregate composite. When `SLM_QWEN_TINYBENCH_TASKS=tinyBenchmarks`, the task group is treated as one indivisible replicated measurement on each worker, so each worker has equal weight.
- Weighted composite example: if GPU 0 covers two task names with composite `0.80` and GPU 1 covers one task name with composite `1.00`, the aggregate is `((0.80 * 2) + (1.00 * 1)) / (2 + 1) = 0.866667`.
- Task-specific tinyBenchmarks metrics such as `baseline.tinybenchmarks.<task>.score` are averaged only across workers that emit that specific metric.
- `baseline.latency_p95_seconds` uses the same benchmark prompt set on each participating GPU. If per-GPU p95 latency spread is at most 10%, the aggregate is the mean p95 across workers. If spread exceeds 10%, the aggregate uses the slower GPU p95 and records `baseline.gpu.latency_p95_spread_warning=1.0`.
- `baseline.latency_p50_seconds`, `baseline.tokens_per_second`, and `baseline.load_time_seconds` are averaged across workers. Baseline allocator memory fields use the maximum observed worker value so the aggregate preserves the highest per-GPU residency or generation peak observed by any worker.

Candidate records include baseline-relative deltas when the paired metrics are available:

- `deployment.latency_p95_delta_seconds`: candidate deployment p95 latency minus original-model p95 latency
- `deployment.latency_p95_delta_percent`: latency delta divided by original-model p95 latency
- `tinybenchmarks.composite_score_delta`: candidate task score minus original-model task score
- `quality.heldout_loss_delta_percent`: candidate heldout-loss change divided by original-model heldout loss

## Disk guard and cleanup

The optimizer checks free space under the output root before starting and again before each materialization. If free space is below `SLM_QWEN_MIN_FREE_DISK_GB`, the run fails early with `free_disk_below_threshold` and writes `qwen-disk-guard-failure.json` with the checked path, free GiB, configured threshold, and failure mode.

Lean calibration materializes and KD-processes candidates sequentially, then benchmarks the resulting benchmark-ready artifacts serially or through benchmark workers. Finalist model artifacts are retained. Non-finalist calibration materialization directories are deleted after benchmark success or failure; their tinyBenchmarks and benchmark reports remain for diagnostics.

Do not set `SLM_QWEN_TINYBENCH_LIMIT` for tinyBenchmarks tasks. The IRT aggregation requires the full selected item set.

For pipeline validation soaks, set `SLM_QWEN_TINYBENCH_GENERATION_MAX_TOKENS` to cap `lm-eval --gen_kwargs max_gen_toks=<value>`. This avoids one masked finalist consuming most of the Job deadline when a generative task does not emit its stop string promptly. The tinyBenchmarks report includes `wall_clock_seconds`, `raw_total_evaluation_time_seconds`, and parsed runtime observations from the `lm-eval` progress log to help identify future duration outliers.

Per-layer structural width-pruned finalists require the optimizer's manifest-aware loader because generic Hugging Face loading cannot represent layer-specific tensor dimensions in the global Qwen config. For those finalists, the optimizer skips generic final tinyBenchmarks, preserves the search quality proxy, and still runs manifest-aware KD and deployment latency benchmarking. Metrics include `tinybenchmarks.skipped=1` and `tinybenchmarks.skipped_structural_manifest_loader=1` for this path.

## Search space uniqueness

The default Qwen search space keeps width pruning disabled for latency claims with `width_keep_ratio=1.0`, and expands depth pruning across one-layer and two-layer removal recipes. Optuna suggests a canonical `recipe_id` directly, and the optimizer expands that recipe into `depth_layers`, `depth_removed_layer_count`, `width_keep_ratio`, and `width_targets`; candidate reports and trade-off tables preserve the complete removed-layer set.

The optimizer tracks recipe uniqueness across a run. If Optuna or deterministic smoke sampling repeats a recipe, the duplicate is reported but is not silently rewritten into a different evaluated recipe. This keeps Optuna's stored `trial.params` aligned with objective values. Reports include `unique_candidate_count`, `duplicate_candidate_count`, and `exhausted_search_space`; MLflow summary metrics mirror those fields with `summary.unique_candidate_count`, `summary.duplicate_candidate_count`, and `summary.exhausted_search_space`.

Search-space efficiency diagnostics summarize whether the configured trial budget is well matched to the effective categorical recipe space. Reports include `search_space_efficiency_summary` with unique, duplicate, and duplicate-pruned rates; estimated search-space size; recipe-bundle catalog target status; and warning reasons. Defaults are warning-only: `SLM_QWEN_SEARCH_SPACE_EFFICIENCY_DUPLICATE_PRUNED_RATE_WARNING=0.20` and `SLM_QWEN_SEARCH_SPACE_EFFICIENCY_MIN_CAPACITY_MULTIPLIER=2.0`. Set `SLM_QWEN_STRICT_SEARCH_SPACE_EFFICIENCY=1` only when a run should fail during preflight if the recipe-bundle target is missed or estimated capacity is too low for the requested trial count.

## Deadline and minimum-duration soaks

Fixed trial-count mode remains the default. If `--trial-count` / `SLM_QWEN_MULTI_TRIALS` is not set, the optimizer runs `2` trials and stops with `stop_reason=trial_count_reached` after finalist materialization and reporting complete. For long toaster soaks, set `SLM_QWEN_RUN_UNTIL` to an ISO-8601 timestamp or epoch seconds, or set `SLM_QWEN_MIN_DURATION_SECONDS` to keep launching additional trials until the requested duration is satisfied. `SLM_QWEN_MAX_DEADLINE_TRIALS` is a safety cap for deadline/min-duration runs.

For a 200-trial Qwen KD run with 100 KD epochs, set both the trial count and deadline safety cap:

```bash
SLM_QWEN_MULTI_TRIALS=200 \
SLM_QWEN_MAX_DEADLINE_TRIALS=200 \
SLM_QWEN_KD_MODE=qwen-teacher-student \
SLM_QWEN_KD_EPOCHS=100 \
scripts/k3s/run-qwen-multi-objective-job-toaster.sh
```

For k3s long soaks, if `SLM_QWEN_MULTI_ROOT` is unset and either `SLM_QWEN_RUN_UNTIL` or `SLM_QWEN_MIN_DURATION_SECONDS` is set, the launcher defaults the output root to `$K3S_QWEN_MULTI_OBJECTIVE_HOST_OUTPUT_ROOT/$SLM_QWEN_MULTI_RUN_ID` instead of `/tmp`. The manifest mounts `K3S_QWEN_MULTI_OBJECTIVE_HOST_OUTPUT_ROOT` as a hostPath `DirectoryOrCreate` volume.

When a deadline or minimum duration is configured, the launcher renders `activeDeadlineSeconds` automatically from the requested duration plus `K3S_QWEN_ACTIVE_DEADLINE_BUFFER_SECONDS`, default `1800`. Set `K3S_QWEN_MULTI_OBJECTIVE_ACTIVE_DEADLINE_SECONDS` to override this value for a specific soak.

The optimizer finishes the current trial before stopping and still writes a complete report. Deadline reports include `requested_duration_seconds`, `effective_duration_gate`, `actual_duration_seconds`, `stop_reason`, `completed_count`, finalist count, and materialized count. If both `SLM_QWEN_RUN_UNTIL` and `SLM_QWEN_MIN_DURATION_SECONDS` are set, the later gate controls the run and `effective_duration_gate` records which gate was controlling. Expected stop reasons include `trial_count_reached`, `deadline_reached`, `min_duration_satisfied`, `search_space_exhausted`, and `max_deadline_trials_reached`.

## Stage success and stopping conditions

For a run with no configured time limit, `SLM_QWEN_MULTI_TRIALS` / `--trial-count` controls search duration. The default is `2` trials. The normal successful stop reason is `trial_count_reached`; `search_space_exhausted` is also a successful early stop when all available recipes have already been sampled.

Startup and validation conclude successfully when config validation passes, the output directory exists, and free disk is at or above `SLM_QWEN_MIN_FREE_DISK_GB`. The run fails before search if config validation fails, the output root cannot be created, or the disk guard writes `qwen-disk-guard-failure.json`.

`baseline_evaluation` concludes successfully when the baseline helper returns metrics and emits `baseline_evaluation complete`. Baseline quality, tinyBenchmarks, or latency failures are recorded as `baseline.*.failed` metrics when handled by the helper; only uncaught setup/runtime errors stop the run.

`width_group_discovery` concludes successfully when discovery is disabled, no width pruning is needed, an existing group map loads and validates, or model-based discovery writes `qwen-width-pruning-group-map.json` and records its hash. The run stops if group-map validation fails, configured group IDs are unknown, or structured width search space validation finds no enabled target/layer/group choices.

`optuna_search` or `deterministic_search` concludes successfully when the configured trial count is reached or search space exhaustion is detected. Each successful trial samples params, records recipe uniqueness, passes the quality gate, logs MLflow metrics, and appends a `COMPLETE` trial result. A trial can fail without stopping the stage when its failure is captured in `failure_modes` and appended as a `FAIL` result; uncaught sampler, Optuna, process, or pod failures stop the job.

Failed trial classifications distinguish expected search rejection, model-optimization runtime failures, and broken pruning structures. `quality_gate_rejection` means the masked candidate evaluated successfully but exceeded the configured loss/perplexity regression threshold, so the optimizer rejected it as a low-quality candidate. `model_optimization_runtime_failure` means the optimizer runtime failed before a valid candidate-quality decision, for example from CUDA out-of-memory, model load, cache, I/O, or transient evaluator failures. `pruning_runtime_exception` means the masked/pruned structure failed during model optimization with an explicit structural marker, for example tensor shape, dimension, index, mask, width-group, or tensor-surgery errors caused by an invalid pruning recipe. These are operationally different: quality-gate rejections are normal search outcomes, model-optimization runtime failures point at runtime infrastructure or evaluator health, and pruning runtime exceptions indicate pruning guardrails or search-space constraints need attention. The optimizer preserves the original message and traceback in each trial's `failure_details` payload, logs structured `qwen_trial_failure` events for all failed trials, and logs an additional `qwen_pruning_runtime_exception` event only for pruning runtime failures with run ID, trial number, candidate ID, recipe ID, target family, layer, group count, group IDs, and normalized category.

`checkpoint_materialization` is skipped successfully unless checkpoint materialization is enabled, policy is `lean`, `checkpoint_top_k` is positive, at least one trial result exists, and a trial-number or seconds interval has elapsed. In `best_so_far` mode, checkpoints conclude successfully after ranking current completed trials and materializing the selected top candidates or recording their failures. In `interval_aligned` mode, trial-number checkpoints conclude successfully after materializing the exact interval-aligned trial or recording why that trial was skipped; wall-clock checkpoints still use ranked best-so-far selection. Both paths write `qwen-checkpoint-materialization-report.json`, prune old checkpoint generations according to retention, and emit `checkpoint_materialization complete`.

Ranking and finalist selection conclude successfully when the Pareto front is computed, finalist trial numbers are selected, and ranked trial results are produced. Unexpected ranking/frontier exceptions stop the run.

`finalist_materialization` runs only in lean mode and concludes successfully when selected finalists are materialized, finalist KD has completed or been skipped according to `SLM_QWEN_KD_MODE`, KD-complete candidates have been handed to the benchmark-ready queue, tinyBenchmarks and deployment latency benchmarking are attempted by benchmark workers or the serial fallback, retained finalist artifacts are preserved, non-finalist calibration materializations are cleaned up, failures are attached to affected trial results, and `finalist_materialization complete` is emitted. In per-trial mode this stage is skipped because candidates were already materialized during trial execution.

Per-trial mode defaults to materialization plus deployment latency benchmarking only for candidates that pass the effective quality-gate stage. `SLM_QWEN_PER_TRIAL_QUALITY_GATE_STAGE` controls that stage with values `masked_proxy`, `post_materialization`, `post_kd_materialized`, or `disabled`. Leave it unset for the policy-aware default: `lean` uses the historical masked-proxy gate, while `per-trial` uses `post_kd_materialized` so structurally materialized candidates are not rejected only by pre-materialization masking behavior.

The masked proxy is still always logged for per-trial candidates. Use `quality.proxy.accepted`, `quality.proxy.loss_regression`, `per_trial.quality_gate.masked_proxy_rejection_deferred`, `quality.materialized.gate_applied`, and `quality.materialized.accepted` to distinguish proxy diagnostics from the final materialized quality decision. `SLM_QWEN_PER_TRIAL_KD_ENABLED=0` and `SLM_QWEN_PER_TRIAL_TINYBENCHMARKS_ENABLED=0` skip per-trial KD and tinyBenchmarks by default. Set either variable to `1`, or pass `--per-trial-kd-enabled` / `--per-trial-tinybenchmarks-enabled`, only when a per-trial run needs those stages. When per-trial tinyBenchmarks are skipped and materialized heldout quality is available, `objective.benchmark_score` uses the materialized heldout score; otherwise it falls back to the search quality proxy. `objective.latency_p95_seconds` still comes from the configured per-trial deployment benchmark mode.

For deferred deployment benchmarking, set `SLM_QWEN_PER_TRIAL_OPTIMIZER_LATENCY_SOURCE=materialized_probe` when Optuna should receive latency feedback from the actual materialized/KD candidate before the full deferred benchmark batch runs. The materialized probe is intentionally lightweight and inherits `SLM_QWEN_SEARCH_BENCHMARK_ITERATIONS`, `SLM_QWEN_SEARCH_BENCHMARK_WARMUP_ITERATIONS`, and `SLM_QWEN_SEARCH_BENCHMARK_MAX_NEW_TOKENS` unless overridden with `SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_ITERATIONS`, `SLM_QWEN_MATERIALIZED_PROBE_BENCHMARK_WARMUP_ITERATIONS`, and `SLM_QWEN_MATERIALIZED_PROBE_MAX_NEW_TOKENS`. Use `SLM_QWEN_PER_TRIAL_DEPLOYMENT_BENCHMARK_MODE=inline` only when the full deployment benchmark must be part of the trial itself; otherwise use `deferred` plus `materialized_probe` to keep final deployment benchmarking batchable.

After per-trial ranking, only selected top-k finalists and retained Pareto candidates remain marked with `materialization.retained_artifact=1`. Local materialization directories for completed non-retained per-trial candidates are deleted and counted by `materialization.retention.deleted` and `slm_qwen_optimizer_per_trial_retention_deleted`.

`reporting` concludes successfully when the final report, Pareto/trade-off artifacts, Prometheus metrics, and MLflow summary are written, `reporting complete` is emitted, and the command returns a `QwenMultiObjectiveReport`.

## CLI and Kubernetes Job exit-code contract

The optimizer distinguishes hard run failures from completed runs that discovered failed candidates. A run that reaches a successful stop reason (`trial_count_reached`, `deadline_reached`, `min_duration_satisfied`, `search_space_exhausted`, or `max_deadline_trials_reached`) and has at least one completed candidate exits `0` by default when every failed trial or finalist has a structured failure classification in `failure_details`. The failed candidates still remain visible in `qwen-multi-objective-report.json`, `qwen-finalist-summary.md`, MLflow candidate tags, MLflow summary metrics, and Prometheus metrics.

The optimizer exits non-zero when no candidate completed, when the stop reason is not a successful stop reason, when a failed candidate is unclassified, or when strict mode is enabled. Use `SLM_QWEN_FAIL_HARD_ON_CANDIDATE_FAILURES=1` or `--fail-hard-on-candidate-failures` for CI or strict smoke tests that should fail the Kubernetes Job when any trial or finalist fails.

The selected decision is written to `exit_decision` in `qwen-multi-objective-report.json`, the `Exit Decision` section in `qwen-finalist-summary.md`, summary MLflow params/tags/metrics, and `qwen-optimizer-metrics.prom`. The CLI also prints a `qwen optimizer exit decision` line that includes the exit code, reason, stop reason, completed/failed counts, classified/unclassified failure counts, and fail-hard setting.

If `optuna` or `lm_eval` is missing, install dependencies first:

```bash
python3 -m pip install \
  'optuna>=3.6' \
  'psycopg[binary]>=3.1' \
  'lm_eval[hf]>=0.4.0' \
  'datasets>=2.18' \
  'evaluate>=0.4' \
  'tinyBenchmarks @ git+https://github.com/felipemaiapolo/tinyBenchmarks.git' \
  'boto3>=1.34' \
  'mlflow>=2.17,<3'
```

Alternatively, set `SLM_QWEN_INSTALL_BENCHMARK_DEPS=1` for the toaster script to install them before running.

## Outputs

- `qwen-multi-objective-report.json`
- `qwen-multi-objective-trials.csv`
- `qwen-pareto-front.json`
- `qwen-ranked-tradeoff-table.json`
- `qwen-finalist-summary.md`: Markdown finalist report with baseline metrics, finalist quality/latency/throughput, structural materialization validation, failed finalists, quality assessment, operational settings, exit decision, and stage timing
- `qwen-finalist-failure-details.json`: compact finalist failure artifact with candidate ID, trial number, stage, classification, exception type/message, traceback tail, artifact URI/path, GPU assignment when available, timestamp, and Loki query hints
- `qwen-adaptive-reject-learning-summary.json`: quality-gate reject learning summary with enabled/pruning state, thresholds, highest-risk layer/width regions, and the practical interpretation of whether search is observing, biasing, or pruning
- `qwen-adaptive-reject-distribution.csv`: per-region reject distribution rows for depth layer, depth bucket, removed layer count, width target family, width keep ratio, width group layer, width group ID, and width group slot selections
- `qwen-adaptive-search-weights-summary.json`: model-local adaptive search weighting summary with runtime defaults, learned depth/width region weights, reward/reject/uncertainty interpretation, and damped/boosted region counts
- `qwen-adaptive-search-weights.csv`: per-region adaptive search weight rows for depth and width dimensions, including attempts, pass/reject rates, best reward, uncertainty, current weight, and action
- `qwen-checkpoint-materialization-report.json`: present only when checkpoint materialization is enabled and at least one checkpoint runs
- `baseline/qwen-baseline-report.json`: original-model quality, tinyBenchmarks, latency, throughput, and memory metrics
- lean mode: per-trial quality reports and recipe/metric records for every trial, plus finalist-only materialization, tinyBenchmarks, and latency benchmark reports under each finalist trial directory
- per-trial mode: per-trial quality, materialization, tinyBenchmarks, and latency benchmark reports
- `benchmark-worker-evidence/*.jsonl`: per-worker start, GPU assignment, candidate completion, and Python exception events for parallel finalist benchmarking
- `benchmark-worker-failures/*.json`: per-candidate structured failure evidence when a parallel benchmark worker fails or exits abruptly
- `qwen-optimizer-metrics.prom`: Prometheus textfile metrics for trials, finalists, materialized candidates, calibrated candidates, failures, exit decision, disk free space, and per-trial latency state

Report-level exit fields include:

- `exit_decision.exit_code`: process exit code selected for the run
- `exit_decision.reason`: normalized reason such as `completed_without_candidate_failures`, `completed_with_classified_candidate_failures`, `no_completed_candidates`, `unclassified_candidate_failures`, `non_success_stop_reason`, or `fail_hard_candidate_failures`
- `exit_decision.classified_failure_count` and `exit_decision.unclassified_failure_count`: failure records considered by the exit decision
- `fail_hard_on_candidate_failures`: true when strict candidate-failure behavior was requested

Each trial record includes:

- `recipe`: structured candidate metadata with base model lineage and pruning parameters
- `finalist_candidate`: true when selected from the Pareto frontier or top-K quality list
- `materialized`: true only when the trial produced a retained model artifact
- `artifact_uri`: empty for recipe-only trials
- `failure_details`: structured failure classification, stage, exception summary, traceback tail, timestamp, Loki hint, and GPU/device assignment when a trial or finalist finalization failure is captured
- `failure_details.classification`: normalized failure classification such as `quality_gate_rejection`, `model_optimization_runtime_failure`, `pruning_runtime_exception`, `materialization_failure`, `tinybenchmarks_failure`, or `benchmark_failure`
- `failure_details.category`: normalized category used for summary and Prometheus metrics, such as `quality_gate`, `model_optimization_runtime`, `pruning_runtime`, `materialization`, `tinybenchmarks`, or `benchmark`

Finalist reports include structural width validation evidence:

- `structural_materialization_validation_summary` in `qwen-multi-objective-report.json`
- `Structural Materialization Validation` in `qwen-finalist-summary.md`
- `width_search_parameters.width_materialization_policy`, `width_materialization_filter_summary`, and per-target group caps in `qwen-multi-objective-report.json`
- `Width Search Materialization Policy` in `qwen-finalist-summary.md`
- `attention_width_mode_outcome_summary` in `qwen-multi-objective-report.json`
- `attention_width_viability_summary` in `qwen-multi-objective-report.json`
- `Attention Width Mode Outcomes` in `qwen-finalist-summary.md`
- `width_materialization`: `structural_tensor_surgery` for deployment-latency-ready width-pruned artifacts, `dense_mask_fallback` for smoke-only dense masked artifacts, or empty when no width materialization mode applies
- `latency_claim_ready`: true only when the artifact represents a deployable structural change that can support deployment latency claims
- `search_latency_p95_seconds`, `deployment_latency_p50_seconds`, `deployment_latency_p95_seconds`, `deployment_tokens_per_second`, `deployment_gpu_memory_peak_mb`, and `deployment_load_time_seconds`
- `latency_calibration_error_seconds` and `latency_calibration_error_percent`, comparing masked search latency to materialized deployment latency

## MLflow metrics

The multi-objective optimizer owns MLflow candidate runs. In optimizer-driven runs, quality search, materialization, tinyBenchmarks, and latency benchmark helpers return structured payloads and do not create their own MLflow runs. Each optimizer trial creates exactly one run tagged with `slm.run_type=candidate` and `slm.candidate_id=<candidate_id>`. Finalist materialization and calibration update that same run ID with artifact URI, tinyBenchmarks, deployment latency, throughput, and failure metadata.

Helper CLIs still support standalone MLflow logging when invoked directly. The optimizer passes caller-owned MLflow mode to helpers to prevent duplicate candidate-like runs.

Candidate MLflow runs include filterable trial outcome tags:

- `slm.trial.state`: `COMPLETE` or `FAIL`
- `slm.trial.failed`: `true` or `false`
- `slm.failure.classification`: normalized failed-trial classification, present for failed trials
- `slm.failure.category`: broader failed-trial category, present for failed trials

Useful MLflow UI filters:

```sql
tags.`slm.trial.state` = 'FAIL'
```

```sql
tags.`slm.trial.failed` = 'true' AND tags.`slm.failure.category` = 'quality_gate'
```

```sql
tags.`slm.trial.state` = 'FAIL' AND tags.`slm.failure.classification` = 'quality_gate_rejection'
```

Summary MLflow runs include `slm.run_status`, `slm.failed_count`, `slm.completed_count`, `slm.exit.code`, and `slm.exit.reason` tags. `slm.run_status=completed_with_failures` means the optimizer finished reporting but at least one trial failed and was captured as data; use `slm.exit.code` to distinguish completed-with-classified-failures runs from strict or hard failures.

- `materialization.policy.lean`
- `materialization.policy.per_trial`
- `materialization.skipped_per_trial`
- `materialization.finalist_retained`
- `materialization.retained_artifact`
- `materialization.retention.deleted`
- `per_trial.quality_gate.masked_proxy_rejection_deferred`
- `quality.proxy.accepted`
- `quality.materialized.accepted`
- `quality.materialized.gate_applied`
- `materialization.width_structural_tensor_surgery`
- `materialization.width_dense_fallback`
- `materialization.width_surgery_group_count`
- `materialization.latency_claim_ready`
- `search.latency_p95_seconds`
- `search.wall_clock_seconds`
- `baseline.latency_p95_seconds`
- `baseline.tinybenchmarks.composite_score`
- `baseline.heldout_loss`
- `deployment.latency_p50_seconds`
- `deployment.latency_p95_seconds`
- `deployment.tokens_per_second`
- `deployment.gpu_memory_peak_mb`
- `deployment.load_time_seconds`
- `deployment.latency_p95_delta_seconds`
- `deployment.latency_p95_delta_percent`
- `objective.latency_source.search_masked`
- `objective.latency_source.deployment`
- `objective.quality_source.search_proxy`
- `objective.quality_source.tinybenchmarks`
- `per_trial.kd.enabled`
- `per_trial.kd.ran`
- `per_trial.kd.skipped`
- `per_trial.tinybenchmarks.enabled`
- `per_trial.tinybenchmarks.ran`
- `per_trial.tinybenchmarks.skipped`
- `latency.calibration.search_to_deployment_error_seconds`
- `latency.calibration.search_to_deployment_error_percent`
- `latency.calibration.search_to_deployment_rank_correlation`
- `checkpoint.materialized`
- `checkpoint.rank`
- `checkpoint.completed_trial_count`
- `checkpoint.retained`
- `quality.proxy_score`
- `objective.benchmark_score`
- `objective.latency_p95_seconds`
- `tinybenchmarks.composite_score`
- `tinybenchmarks.composite_score_delta`
- `tinybenchmarks.<task>.score`
- `benchmark.latency_p95_seconds`
- `benchmark.tokens_per_second`
- `quality.loss_regression`
- `quality.heldout_loss_delta_percent`
- `failure.count`
- `failure.quality_gate_rejection`
- `failure.pruning_runtime_exception`
- `failure.category.<category>`
- `failure.classification.<classification>`
- `adaptive.reject_learning.enabled`
- `adaptive.reject_learning.pruning_enabled`
- `adaptive.reject_learning.total_quality_gate_rejections`
- `adaptive.reject_learning.biased_region_count`
- `adaptive.reject_learning.pruned_region_count`
- `adaptive.reject_learning.highest_risk_reject_rate`

Heldout loss/perplexity is diagnostic telemetry only and is not the task-quality objective. During search, heldout loss is evaluated before generation latency. Candidates that fail the quality gate skip search generation latency benchmarking by default and record `search.latency_skipped=1`, `search.latency_skip_reason.quality_gate_rejected=1`, and a `quality_gate_rejection` failure classification instead of emitting fake search latency measurements. Accepted candidates continue to record `search.latency_p50_seconds`, `search.latency_p95_seconds`, generated tokens, throughput, and use the masked search p95 latency as the lean-mode latency objective until finalist deployment benchmarking replaces it.

## Observability interpretation

The aggregate MLflow summary run is named `<run_id>-lean-summary` and is tagged with `slm.run_type=summary`. It records materialization policy, calibration settings, per-trial finalist/materialized/recipe-only state, artifact URIs when present, aggregate counts, and disk free-space metrics. Summary runs do not use `slm.candidate_id`.

The `qwen-optimizer-metrics.prom` artifact can be copied or mounted into a Prometheus textfile collector path, or used as validation evidence for Grafana panels. Useful gauges include:

- `slm_qwen_optimizer_trials`
- `slm_qwen_optimizer_finalists`
- `slm_qwen_optimizer_materialized`
- `slm_qwen_optimizer_calibrated`
- `slm_qwen_optimizer_failed`
- `slm_qwen_optimizer_benchmark_worker_failed`
- `slm_qwen_optimizer_quality_gate_rejections`
- `slm_qwen_optimizer_search_trial_throughput_per_minute`
- `slm_qwen_optimizer_search_completed_trial_throughput_per_minute`
- `slm_qwen_optimizer_search_worker_wall_clock_seconds`
- `slm_qwen_optimizer_search_worker_utilization_ratio`
- `slm_qwen_optimizer_search_latency_skipped_total`
- `slm_qwen_optimizer_search_active_workers`
- `slm_qwen_optimizer_search_active_gpus`
- `slm_qwen_optimizer_search_gpu_worker_density{gpu_device="<gpu>"}`
- `slm_qwen_optimizer_search_gpu_trials{gpu_device="<gpu>"}`
- `slm_qwen_optimizer_search_worker_trials{worker_index="<worker>",gpu_device="<gpu>"}`
- `slm_qwen_optimizer_search_worker_throughput_per_minute{worker_index="<worker>",gpu_device="<gpu>"}`
- `slm_qwen_optimizer_adaptive_reject_learning_enabled`
- `slm_qwen_optimizer_adaptive_reject_pruning_enabled`
- `slm_qwen_optimizer_adaptive_reject_quality_gate_rejections`
- `slm_qwen_optimizer_adaptive_reject_biased_regions`
- `slm_qwen_optimizer_adaptive_reject_pruned_regions`
- `slm_qwen_optimizer_adaptive_reject_region_samples{dimension="<dimension>",region="<region>"}`
- `slm_qwen_optimizer_adaptive_reject_region_rejects{dimension="<dimension>",region="<region>"}`
- `slm_qwen_optimizer_adaptive_reject_region_reject_rate{dimension="<dimension>",region="<region>"}`
- `slm_qwen_optimizer_adaptive_search_weights_enabled`
- `slm_qwen_optimizer_adaptive_search_weight_regions`
- `slm_qwen_optimizer_adaptive_search_weight_damped_regions`
- `slm_qwen_optimizer_adaptive_search_weight_boosted_regions`
- `slm_qwen_optimizer_adaptive_search_region_current_weight{dimension="<dimension>",region="<region>"}`
- `slm_qwen_optimizer_adaptive_search_region_reject_rate{dimension="<dimension>",region="<region>"}`
- `slm_qwen_optimizer_adaptive_search_region_pass_rate{dimension="<dimension>",region="<region>"}`
- `slm_qwen_optimizer_adaptive_search_region_best_reward{dimension="<dimension>",region="<region>"}`
- `slm_qwen_optimizer_generation_latency_seconds{latency_source="<source>",quantile="<quantile>",max_tokens="<tokens>",benchmark_iterations="<count>",benchmark_warmup_iterations="<count>"}`
- `slm_qwen_optimizer_generation_throughput_tokens_per_second{latency_source="<source>",quantile="<quantile>",max_tokens="<tokens>",benchmark_iterations="<count>",benchmark_warmup_iterations="<count>"}`
- `slm_qwen_optimizer_generation_latency_context{latency_source="<source>",quantile="<quantile>",max_tokens="<tokens>",benchmark_iterations="<count>",benchmark_warmup_iterations="<count>"}`
- `slm_qwen_optimizer_generation_gpu_memory_megabytes{latency_source="<source>",memory_scope="<scope>",max_tokens="<tokens>",benchmark_iterations="<count>",benchmark_warmup_iterations="<count>"}`
- `slm_qwen_optimizer_pruning_runtime_exceptions`
- `slm_qwen_optimizer_trial_failure_classifications{classification="<classification>",category="<category>"}`
- `slm_qwen_optimizer_disk_free_gb`
