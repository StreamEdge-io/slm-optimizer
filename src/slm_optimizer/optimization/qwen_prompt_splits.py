"""Prompt source and split resolution for Qwen optimization jobs."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .qwen_quality_search import (
    _heldout_prompt_hash,
    _normalize_heldout_prompts,
    load_qwen_heldout_prompts,
)


PROMPT_SOURCE_PROMPT_FILE = "prompt_file"
PROMPT_SOURCE_TINYBENCHMARKS = "tinybenchmarks"
PROMPT_SOURCES = (PROMPT_SOURCE_PROMPT_FILE, PROMPT_SOURCE_TINYBENCHMARKS)
PROMPT_SPLITS = ("quality_proxy", "kd", "benchmark")
DEFAULT_TINYBENCHMARK_SPLIT_RATIOS = {
    "quality_proxy": 0.2,
    "kd": 0.3,
    "benchmark": 0.5,
}
DEFAULT_TINYBENCHMARK_SPLIT_SEED = 1729
DEFAULT_TINYBENCHMARK_SPLIT_VERSION = "v1"


@dataclass(frozen=True)
class QwenPromptSplitConfig:
    prompt_source: str = ""
    heldout_prompt_file: Path | None = None
    kd_prompt_file: Path | None = None
    benchmark_prompt_file: Path | None = None
    tinybenchmarks_split_datasets: tuple[str, ...] = ()
    tinybenchmarks_split_dataset_weights: Mapping[str, float] | None = None
    tinybenchmarks_split_ratios: Mapping[str, float] | None = None
    tinybenchmarks_split_seed: int = DEFAULT_TINYBENCHMARK_SPLIT_SEED
    tinybenchmarks_split_version: str = DEFAULT_TINYBENCHMARK_SPLIT_VERSION
    tinybenchmarks_split_source_file: Path | None = None


@dataclass(frozen=True)
class QwenPromptSplitResolution:
    quality_proxy_prompts: tuple[str, ...]
    kd_prompts: tuple[str, ...]
    benchmark_prompts: tuple[str, ...]
    metadata: Mapping[str, object]


def resolve_qwen_prompt_splits(
    config: QwenPromptSplitConfig,
    *,
    tinybenchmarks_loader: Callable[[Sequence[str], Path | None], Sequence[Mapping[str, object]]] | None = None,
) -> QwenPromptSplitResolution:
    """Resolve prompt splits from an explicit file source or tinyBenchmarks rows."""

    source = config.prompt_source.strip()
    if source not in PROMPT_SOURCES:
        raise ValueError("prompt_source must be one of prompt_file, tinybenchmarks")
    if source == PROMPT_SOURCE_PROMPT_FILE:
        return _resolve_prompt_file_splits(config)
    return _resolve_tinybenchmarks_splits(
        config,
        tinybenchmarks_loader=tinybenchmarks_loader or load_tinybenchmark_prompt_instances,
    )


def _resolve_prompt_file_splits(config: QwenPromptSplitConfig) -> QwenPromptSplitResolution:
    if config.heldout_prompt_file is None:
        raise ValueError("heldout_prompt_file is required when prompt_source=prompt_file")
    quality_prompts, quality_metadata = load_qwen_heldout_prompts(config.heldout_prompt_file)
    kd_path = config.kd_prompt_file or config.heldout_prompt_file
    benchmark_path = config.benchmark_prompt_file or config.heldout_prompt_file
    kd_prompts, kd_metadata = load_qwen_heldout_prompts(kd_path)
    benchmark_prompts, benchmark_metadata = load_qwen_heldout_prompts(benchmark_path)
    metadata = {
        "prompt_source": PROMPT_SOURCE_PROMPT_FILE,
        "heldout_prompt_source": PROMPT_SOURCE_PROMPT_FILE,
        "heldout_prompt_file": str(config.heldout_prompt_file),
        "kd_prompt_file": str(kd_path),
        "benchmark_prompt_file": str(benchmark_path),
        "heldout_prompt_count": len(quality_prompts),
        "heldout_prompt_hash": _heldout_prompt_hash(quality_prompts),
        "kd_prompt_count": len(kd_prompts),
        "kd_prompt_hash": _heldout_prompt_hash(kd_prompts),
        "benchmark_prompt_count": len(benchmark_prompts),
        "benchmark_prompt_hash": _heldout_prompt_hash(benchmark_prompts),
        "quality_proxy": dict(quality_metadata),
        "kd": dict(kd_metadata),
        "benchmark": dict(benchmark_metadata),
        "split_counts": {
            "quality_proxy": len(quality_prompts),
            "kd": len(kd_prompts),
            "benchmark": len(benchmark_prompts),
        },
    }
    return QwenPromptSplitResolution(quality_prompts, kd_prompts, benchmark_prompts, metadata)


def _resolve_tinybenchmarks_splits(
    config: QwenPromptSplitConfig,
    *,
    tinybenchmarks_loader: Callable[[Sequence[str], Path | None], Sequence[Mapping[str, object]]],
) -> QwenPromptSplitResolution:
    datasets = tuple(dataset.strip() for dataset in config.tinybenchmarks_split_datasets if dataset.strip())
    if not datasets:
        raise ValueError("tinybenchmarks_split_datasets is required when prompt_source=tinybenchmarks")
    weights = normalize_tinybenchmark_dataset_weights(datasets, config.tinybenchmarks_split_dataset_weights)
    ratios = normalize_tinybenchmark_split_ratios(config.tinybenchmarks_split_ratios)
    rows = tinybenchmarks_loader(datasets, config.tinybenchmarks_split_source_file)
    instances = _normalized_tinybenchmark_prompt_instances(rows, selected_datasets=datasets)
    if not instances:
        raise ValueError("tinyBenchmarks prompt source did not contain any eligible prompt instances")

    by_dataset: dict[str, list[dict[str, object]]] = {dataset: [] for dataset in datasets}
    for instance in instances:
        by_dataset[str(instance["dataset"])].append(instance)
    split_rows: dict[str, list[dict[str, object]]] = {split: [] for split in PROMPT_SPLITS}
    counts_by_dataset: dict[str, dict[str, int]] = {}
    for dataset in datasets:
        dataset_rows = _weighted_dataset_rows(
            dataset,
            by_dataset=by_dataset,
            datasets=datasets,
            weights=weights,
            seed=config.tinybenchmarks_split_seed,
            version=config.tinybenchmarks_split_version,
        )
        if not dataset_rows:
            raise ValueError(f"tinyBenchmarks prompt source has no eligible rows for dataset: {dataset}")
        counts_by_dataset[dataset] = {}
        start = 0
        for index, split in enumerate(PROMPT_SPLITS):
            if index == len(PROMPT_SPLITS) - 1:
                end = len(dataset_rows)
            else:
                end = start + int(round(len(dataset_rows) * ratios[split]))
                end = max(start, min(end, len(dataset_rows)))
            selected = dataset_rows[start:end]
            split_rows[split].extend(selected)
            counts_by_dataset[dataset][split] = len(selected)
            start = end

    _validate_split_overlap(split_rows)
    quality_prompts, quality_metadata = _normalize_heldout_prompts(
        [str(row["prompt"]) for row in split_rows["quality_proxy"]],
        source=PROMPT_SOURCE_TINYBENCHMARKS,
        source_path="" if config.tinybenchmarks_split_source_file is None else str(config.tinybenchmarks_split_source_file),
        source_format="tinybenchmarks",
    )
    kd_prompts, kd_metadata = _normalize_heldout_prompts(
        [str(row["prompt"]) for row in split_rows["kd"]],
        source=PROMPT_SOURCE_TINYBENCHMARKS,
        source_path="" if config.tinybenchmarks_split_source_file is None else str(config.tinybenchmarks_split_source_file),
        source_format="tinybenchmarks",
    )
    benchmark_prompts, benchmark_metadata = _normalize_heldout_prompts(
        [str(row["prompt"]) for row in split_rows["benchmark"]],
        source=PROMPT_SOURCE_TINYBENCHMARKS,
        source_path="" if config.tinybenchmarks_split_source_file is None else str(config.tinybenchmarks_split_source_file),
        source_format="tinybenchmarks",
    )
    metadata = {
        "prompt_source": PROMPT_SOURCE_TINYBENCHMARKS,
        "heldout_prompt_source": PROMPT_SOURCE_TINYBENCHMARKS,
        "heldout_prompt_file": "",
        "tinybenchmarks_split_datasets": list(datasets),
        "tinybenchmarks_split_dataset_weights": dict(weights),
        "tinybenchmarks_split_ratios": dict(ratios),
        "tinybenchmarks_split_seed": config.tinybenchmarks_split_seed,
        "tinybenchmarks_split_version": config.tinybenchmarks_split_version,
        "tinybenchmarks_split_source_file": ""
        if config.tinybenchmarks_split_source_file is None
        else str(config.tinybenchmarks_split_source_file),
        "eligible_counts_by_dataset": {dataset: len(by_dataset.get(dataset, ())) for dataset in datasets},
        "selected_counts_by_dataset": {dataset: sum(counts.values()) for dataset, counts in counts_by_dataset.items()},
        "split_counts_by_dataset": counts_by_dataset,
        "split_counts": {split: len(rows) for split, rows in split_rows.items()},
        "heldout_prompt_count": len(quality_prompts),
        "heldout_prompt_hash": _heldout_prompt_hash(quality_prompts),
        "kd_prompt_count": len(kd_prompts),
        "kd_prompt_hash": _heldout_prompt_hash(kd_prompts),
        "benchmark_prompt_count": len(benchmark_prompts),
        "benchmark_prompt_hash": _heldout_prompt_hash(benchmark_prompts),
        "quality_proxy": dict(quality_metadata),
        "kd": dict(kd_metadata),
        "benchmark": dict(benchmark_metadata),
    }
    return QwenPromptSplitResolution(quality_prompts, kd_prompts, benchmark_prompts, metadata)


def _weighted_dataset_rows(
    dataset: str,
    *,
    by_dataset: Mapping[str, Sequence[dict[str, object]]],
    datasets: Sequence[str],
    weights: Mapping[str, float],
    seed: int,
    version: str,
) -> tuple[dict[str, object], ...]:
    ordered = tuple(
        sorted(
            by_dataset.get(dataset, ()),
            key=lambda row: _stable_prompt_sort_key(row, seed, version),
        )
    )
    if not ordered:
        return ()
    total = _weighted_selection_total(by_dataset, datasets, weights)
    target = min(len(ordered), max(1, int(round(total * float(weights[dataset])))))
    return ordered[:target]


def _weighted_selection_total(
    by_dataset: Mapping[str, Sequence[dict[str, object]]],
    datasets: Sequence[str],
    weights: Mapping[str, float],
) -> int:
    capacities = []
    for dataset in datasets:
        weight = float(weights[dataset])
        if weight <= 0.0:
            continue
        capacities.append(int(len(by_dataset.get(dataset, ())) / weight))
    if not capacities:
        return 0
    return max(1, min(capacities))


def normalize_tinybenchmark_dataset_weights(
    datasets: Sequence[str],
    weights: Mapping[str, float] | None,
) -> dict[str, float]:
    if not datasets:
        raise ValueError("datasets cannot be empty")
    if not weights:
        equal = 1.0 / len(datasets)
        return {dataset: equal for dataset in datasets}
    missing = [dataset for dataset in datasets if dataset not in weights]
    if missing:
        raise ValueError(f"tinyBenchmarks split weights missing datasets: {', '.join(missing)}")
    normalized = {dataset: float(weights[dataset]) for dataset in datasets}
    if any(value <= 0.0 for value in normalized.values()):
        raise ValueError("tinyBenchmarks split dataset weights must be positive")
    total = sum(normalized.values())
    return {dataset: value / total for dataset, value in normalized.items()}


def normalize_tinybenchmark_split_ratios(ratios: Mapping[str, float] | None) -> dict[str, float]:
    raw = dict(DEFAULT_TINYBENCHMARK_SPLIT_RATIOS if not ratios else ratios)
    missing = [split for split in PROMPT_SPLITS if split not in raw]
    if missing:
        raise ValueError(f"tinyBenchmarks split ratios missing splits: {', '.join(missing)}")
    normalized = {split: float(raw[split]) for split in PROMPT_SPLITS}
    if any(value < 0.0 for value in normalized.values()):
        raise ValueError("tinyBenchmarks split ratios cannot be negative")
    total = sum(normalized.values())
    if total <= 0.0:
        raise ValueError("tinyBenchmarks split ratios must have a positive sum")
    return {split: value / total for split, value in normalized.items()}


def load_tinybenchmark_prompt_instances(
    datasets: Sequence[str],
    source_file: Path | None = None,
) -> tuple[Mapping[str, object], ...]:
    """Load candidate prompts from a local manifest or Hugging Face datasets."""

    if source_file is not None:
        return tuple(_load_prompt_rows_from_file(source_file))
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - optional runtime dependency
        raise RuntimeError("install datasets or set tinybenchmarks_split_source_file") from exc

    rows: list[Mapping[str, object]] = []
    for dataset in datasets:
        loaded = load_dataset(dataset, split="train")
        for row in loaded:
            if isinstance(row, Mapping):
                rows.append({"dataset": dataset, **dict(row)})
    return tuple(rows)


def _load_prompt_rows_from_file(path: Path) -> tuple[Mapping[str, object], ...]:
    if not path.exists():
        raise ValueError(f"tinyBenchmarks split source file does not exist: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        rows = payload.get("instances", payload) if isinstance(payload, Mapping) else payload
    if not isinstance(rows, list):
        raise ValueError("tinyBenchmarks split source file must contain a list or instances list")
    return tuple(row for row in rows if isinstance(row, Mapping))


def _normalized_tinybenchmark_prompt_instances(
    rows: Sequence[Mapping[str, object]],
    *,
    selected_datasets: Sequence[str],
) -> tuple[dict[str, object], ...]:
    selected = set(selected_datasets)
    instances: list[dict[str, object]] = []
    seen_hashes: set[str] = set()
    for index, row in enumerate(rows):
        dataset = str(row.get("dataset") or row.get("task") or "").strip()
        if dataset not in selected:
            continue
        prompt = _prompt_text_from_row(row)
        if not prompt:
            continue
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if prompt_hash in seen_hashes:
            continue
        seen_hashes.add(prompt_hash)
        instances.append(
            {
                "dataset": dataset,
                "instance_index": row.get("instance_index", index),
                "prompt": prompt,
                "prompt_hash": prompt_hash,
            }
        )
    return tuple(instances)


def _prompt_text_from_row(row: Mapping[str, object]) -> str:
    for key in ("prompt", "question", "query", "text", "input"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _stable_prompt_sort_key(row: Mapping[str, object], seed: int, version: str) -> float:
    key = f"{version}:{seed}:{row['dataset']}:{row['prompt_hash']}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16)).random()


def _validate_split_overlap(split_rows: Mapping[str, Sequence[Mapping[str, object]]]) -> None:
    seen: dict[str, str] = {}
    for split, rows in split_rows.items():
        for row in rows:
            prompt_hash = str(row["prompt_hash"])
            if prompt_hash in seen:
                raise ValueError(f"tinyBenchmarks prompt split overlap: {prompt_hash} in {seen[prompt_hash]} and {split}")
            seen[prompt_hash] = split
