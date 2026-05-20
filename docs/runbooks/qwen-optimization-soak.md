# Qwen Optimization Soak

Issue #141 runs the real Qwen/Qwen2-1.5B optimization flow on toaster from low-count smoke to long soak.

## Modes

The soak driver supports three modes:

- `smoke1`: one depth-pruned candidate
- `smoke3`: three depth-pruned candidates
- `soak`: configurable multi-candidate long run

Depth-pruned candidates are used so passing candidates can be materialized into deployable Hugging Face artifacts with skipped layers, not only dense masked reports. The default candidate order targets late Qwen layers that passed an initial heldout quality probe under the 5% loss-regression gate: 22, 20, 24, 21, 23, 25, and 26.

## 1-Candidate Smoke

```bash
SLM_QWEN_SOAK_MODE=smoke1 \
SLM_QWEN_SOAK_ROOT=/tmp/slm-optimizer-issue-141-smoke1 \
  scripts/k3s/run-qwen-optimization-soak-toaster.sh
```

## 3-Candidate Smoke

```bash
SLM_QWEN_SOAK_MODE=smoke3 \
SLM_QWEN_SOAK_ROOT=/tmp/slm-optimizer-issue-141-smoke3 \
  scripts/k3s/run-qwen-optimization-soak-toaster.sh
```

## Multi-Hour Soak

Run the long soak after the 1-candidate and 3-candidate smokes are stable.

```bash
SLM_QWEN_SOAK_MODE=soak \
SLM_QWEN_SOAK_CANDIDATE_COUNT=6 \
SLM_QWEN_SOAK_ROOT=/tmp/slm-optimizer-issue-141-long-soak \
  scripts/k3s/run-qwen-optimization-soak-toaster.sh
```

Use a shell supervisor such as `timeout`, `systemd-run`, or `tmux` to control multi-hour duration outside the repository. Keep evidence under `/tmp`.

## Outputs

The driver writes:

- `quality/qwen-quality-search-report.json`
- `materialization/qwen-candidate-materialization-report.json`
- `benchmark/qwen-candidate-benchmark-report.json`
- `benchmark/qwen-candidate-tradeoff-table.csv`
- `tracking/qwen-soak-tracking-payload.json`
- `tracking/aggregate/*`
- `dashboard-evidence/*`
- `qwen-soak-final-report.json`

The final report lists deployable candidates ranked by quality, latency, throughput, and memory.

## MLflow And Grafana

The script port-forwards MLflow and uses one experiment for the full soak. Each accepted candidate receives one MLflow run, with quality, materialization, benchmark, and soak aggregate artifacts attached.

The script also port-forwards MinIO and reads `minio-access-key-id` and `minio-secret-access-key` from `Secret/mlflow-stack-secrets` in the MLflow namespace. The decoded credentials are exported only to child Python processes and are not printed or written to the repository.

The script also runs the Qwen optimization dashboard validation, which confirms Grafana loads the dashboard and that Prometheus/Loki/DCGM queries are available during the run.

## Validation Evidence

For the #141 implementation branch:

- `bash -n scripts/k3s/run-qwen-optimization-soak-toaster.sh` passed.
- The script composes the #136-#140 flow: quality search, deployable candidate materialization, benchmark ranking, MLflow soak tracking, and Grafana dashboard validation.
- Final report generation includes accepted/materialized/benchmarked counts, MLflow candidate run IDs, artifact URIs, heldout loss, loss regression, latency p95, throughput, GPU memory, pass/fail status, and failure modes.
- Initial live `smoke1` reached CUDA Qwen quality search and created MLflow experiment `issue-141-qwen-soak`, then exposed a MinIO artifact upload `AccessDenied` because the first soak script version did not export MinIO credentials. The script now port-forwards MinIO and reads the runtime credentials from `Secret/mlflow-stack-secrets`.
- A live depth-layer probe with runtime masks fixed confirmed candidate layers 20, 21, 22, 23, 24, 25, and 26 pass the default 5% loss-regression quality gate; layer 27 failed. The soak driver now selects from the passing late-layer set.
- Live `smoke1` completed end-to-end at `/tmp/slm-optimizer-issue-141-smoke1-final`:
  - candidate: `depth22`
  - MLflow candidate run: `fae5bd144b99417796b4b4a3b4cfc502`
  - heldout loss: `5.246243`
  - loss regression: `-0.005843`
  - latency p95: `0.099777`
  - throughput: `80.178468` tokens/sec
  - GPU peak memory: `5726.353027` MB
  - final report: `/tmp/slm-optimizer-issue-141-smoke1-final/qwen-soak-final-report.json`
- Live `smoke3` completed end-to-end at `/tmp/slm-optimizer-issue-141-smoke3-final`:
  - accepted/materialized/benchmarked candidates: `3`
  - candidate runs: `f8b4103605d44c598f99724d5bbe9ac8` (`depth22`), `59a47cc65ed54e45a9ea97b995b1a9de` (`depth24`), `d1b3cd689bbb47f297b62a8ea6e363ee` (`depth20`)
  - final ranking: `depth22`, `depth24`, `depth20`
  - top candidate `depth22`: heldout loss `5.246243`, loss regression `-0.005843`, latency p95 `0.107596`, throughput `74.351885` tokens/sec, GPU peak memory `5726.353027` MB
  - final report: `/tmp/slm-optimizer-issue-141-smoke3-final/qwen-soak-final-report.json`
- Multi-hour soak mode is implemented but was not run during this branch validation window. Use `SLM_QWEN_SOAK_MODE=soak` after the smoke evidence is reviewed to execute the longer unattended run.
