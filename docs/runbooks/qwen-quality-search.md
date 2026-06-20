# Qwen quality search

Issue #136 introduces the Epic 8 two-phase quality-search path for `Qwen/Qwen2-1.5B`.

The implementation loads the base model once from the local Hugging Face cache, keeps it resident on the selected device, applies temporary pruning masks through removable PyTorch hooks, evaluates heldout next-token loss/perplexity, restores the masks, and logs one MLflow run per accepted candidate.

Quality search is quality-first. Each candidate computes heldout loss before search generation latency. Candidates that exceed `max_loss_regression` are rejected without running generation latency benchmarking by default, and their quality report records `search_latency_skipped=true`, `search_latency_skip_reason=quality_gate_rejected`, zero measured benchmark iterations, and zero generated tokens. Set `--reject-latency-sample-rate` above `0.0` only when diagnostic reject-latency samples are needed; `1.0` benchmarks every rejected candidate.

## Prompt microbatching

Quality-proxy heldout loss uses `--quality-proxy-batch-size`, default `8`. The evaluator computes a token-weighted aggregate across microbatches:

```text
sum(batch_loss * valid_label_tokens) / sum(valid_label_tokens)
```

This preserves the same score definition as one full heldout batch while avoiding a single all-prompts GPU tensor. The quality report `prompt_cache` records heldout prompt count, batch size, batch count, max prompt tokens, and reuse status.

Search generation latency uses `--benchmark-prompt-batch-size`, default `1`, so search proxy latency remains request-like unless explicitly configured otherwise. Increasing it can improve throughput-oriented smoke runs, but latency p50/p95 then represent microbatch completion rather than a single prompt request.

## Local CUDA Smoke

Run on toaster with the local Hugging Face cache:

```bash
PYTHONPATH=src python3 -m slm_optimizer.optimization.qwen_quality_search \
  --run-id issue-136-live-smoke-defaults \
  --output-dir /tmp/slm-optimizer-issue-136-live-smoke-defaults \
  --device cuda \
  --quality-proxy-batch-size 8 \
  --benchmark-prompt-batch-size 1
```

Observed issue #136 smoke:

- Model loaded: `Qwen/Qwen2-1.5B`
- `local_files_only=true`
- Device: `cuda`
- Base heldout loss: `5.277078`
- Base perplexity: `195.79695`
- Candidate `depth0-width995`: accepted, heldout loss `5.25057`, loss regression `-0.005023`, masks applied `196`, masks restored `true`
- Candidate `depth0-width99`: accepted, heldout loss `5.280432`, loss regression `0.000636`, masks applied `196`, masks restored `true`
- Accepted candidates: `2`
- Failure modes: none

## MLflow Smoke

Run with toaster MLflow port-forwarding:

```bash
SLM_QWEN_SEARCH_RUN_ID=issue-136-mlflow-smoke \
SLM_QWEN_SEARCH_OUTPUT_DIR=/tmp/slm-optimizer-issue-136-mlflow-smoke \
SLM_QWEN_SEARCH_EXPERIMENT=issue-136-qwen-quality-search \
scripts/k3s/run-qwen-quality-search-toaster.sh
```

Observed MLflow evidence:

- Experiment: `issue-136-qwen-quality-search`
- Candidate `depth0-width995` MLflow run: `87c5e24921b044ad9b563ed7dfe66c36`
- Candidate `depth0-width99` MLflow run: `dd83f020018b44bb9f1ea4f05f4fa19b`
- Each accepted candidate logged params, quality metrics, pruning mask count, lineage tags, and candidate artifact URI.

## k3s Job Path

The cluster Job manifest is:

```bash
kubectl apply -f infra/k3s/orchestrator/qwen-quality-search-job.yaml
```

The manifest uses:

- namespace `slm-training`
- label `kueue.x-k8s.io/queue-name=kfp-training`
- `runtimeClassName: nvidia`
- `nodeSelector: nvidia.com/gpu.present=true`
- resource limit `nvidia.com/gpu: 1`
- in-cluster MLflow service URL `http://mlflow.mlflow.svc.cluster.local:5000`

The static manifest expects an image that contains this repository plus the needed optional dependencies. The runtime image helper appends `-<short-sha>-<UTC timestamp>` to the image prefix, so capture the generated reference and update the manifest before applying it:

```bash
IMAGE="$(scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh --image slm-optimizer:local --print-image)"
scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh --image "$IMAGE"
```

The image recipe lives at `infra/images/slm-optimizer-qwen-runtime.Containerfile` and defaults to the vLLM runtime base plus `.[nas,tracking,benchmarks]`. The multi-objective launcher supports immutable image tags through `K3S_QWEN_MULTI_OBJECTIVE_IMAGE`, but this static quality-search manifest does not consume the runtime helper's default immutable tag automatically. Use `--base-image`, `--install-extras`, `--containerd-address`, or `--containerd-namespace` only when intentionally validating a different runtime contract. Use the older Docker build helper only as an explicit fallback when containerd-native tooling is unavailable, and opt in with `SLM_QWEN_ALLOW_DEPRECATED_DOCKER_IMAGE_BUILD=1` or `--allow-deprecated-docker-build`.
