"""Subprocess entrypoint for isolated Qwen finalist benchmark workers."""

from __future__ import annotations

import argparse
from pathlib import Path

from .qwen_multi_objective import _run_baseline_worker_request, _run_benchmark_worker_request


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one isolated Qwen finalist benchmark worker request")
    parser.add_argument("--request-path", type=Path)
    parser.add_argument("--baseline-request-path", type=Path)
    parser.add_argument("--result-path", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.baseline_request_path is not None:
        _run_baseline_worker_request(args.baseline_request_path, args.result_path)
    else:
        if args.request_path is None:
            parser.error("--request-path is required unless --baseline-request-path is set")
        _run_benchmark_worker_request(args.request_path, args.result_path)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through subprocess launch.
    raise SystemExit(main())
