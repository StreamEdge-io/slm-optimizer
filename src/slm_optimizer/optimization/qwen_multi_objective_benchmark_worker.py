"""Subprocess entrypoint for isolated Qwen finalist benchmark workers."""

from __future__ import annotations

import argparse
from pathlib import Path

from .qwen_multi_objective import (
    _run_baseline_worker_request,
    _run_benchmark_worker_request,
    _run_benchmark_shard_worker_request,
    _run_materialization_worker_request,
    _run_per_trial_benchmark_worker_request,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one isolated Qwen finalist benchmark worker request")
    parser.add_argument("--request-path", type=Path)
    parser.add_argument("--baseline-request-path", type=Path)
    parser.add_argument("--materialization-request-path", type=Path)
    parser.add_argument("--per-trial-benchmark-request-path", type=Path)
    parser.add_argument("--benchmark-shard-request-path", type=Path)
    parser.add_argument("--result-path", type=Path, required=True)
    args = parser.parse_args(argv)
    request_count = sum(
        request_path is not None
        for request_path in (
            args.request_path,
            args.baseline_request_path,
            args.materialization_request_path,
            args.per_trial_benchmark_request_path,
            args.benchmark_shard_request_path,
        )
    )
    if request_count != 1:
        parser.error("exactly one request path option is required")
    if args.baseline_request_path is not None:
        _run_baseline_worker_request(args.baseline_request_path, args.result_path)
    elif args.materialization_request_path is not None:
        _run_materialization_worker_request(args.materialization_request_path, args.result_path)
    elif args.per_trial_benchmark_request_path is not None:
        _run_per_trial_benchmark_worker_request(args.per_trial_benchmark_request_path, args.result_path)
    elif args.benchmark_shard_request_path is not None:
        _run_benchmark_shard_worker_request(args.benchmark_shard_request_path, args.result_path)
    else:
        _run_benchmark_worker_request(args.request_path, args.result_path)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through subprocess launch.
    raise SystemExit(main())
