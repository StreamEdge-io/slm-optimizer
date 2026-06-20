"""GPU-resident Qwen quality search primitives for Epic 8."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from .qwen_candidate_benchmark import (
    DEFAULT_BENCHMARK_PROMPTS,
    QwenGenerationBatchStats,
    _chunk_prompts,
    _input_token_length,
    _percentile,
    _run_generate_benchmark,
)
from .qwen_width_pruning import (
    DISCOVERY_CACHE_DEFAULT_ORDER,
    DISCOVERY_CACHE_MODES,
    DISCOVERY_SOURCES,
    QwenWidthPruningGroupMap,
    discover_qwen_width_pruning_groups_with_cache,
    load_qwen_width_group_map,
    qwen_width_group_map_to_json,
)


DEFAULT_QWEN_MODEL_ID = "Qwen/Qwen2-1.5B"
MLFLOW_LOGGING_STANDALONE = "standalone"
MLFLOW_LOGGING_CALLER_OWNED = "caller-owned"
MLFLOW_LOGGING_MODES = (MLFLOW_LOGGING_STANDALONE, MLFLOW_LOGGING_CALLER_OWNED)
WIDTH_MASK_METADATA_ARTIFACT = "width-mask-metadata.json"
HELDOUT_PROMPT_HASH_ALGORITHM = "sha256"
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class QwenPruningMaskSpec:
    """One fast-search pruning candidate represented by runtime masks."""

    candidate_id: str
    depth_layers: tuple[int, ...] = ()
    width_keep_ratio: float = 1.0
    width_targets: tuple[str, ...] = ("self_attn", "mlp")
    width_group_ids: tuple[str, ...] = ()
    width_mask_seed: int | None = None
    width_selection_strategy: str = "seeded_random"
    attention_head_dim: int | None = None

    def validate(self) -> None:
        if not self.candidate_id.strip():
            raise ValueError("candidate_id cannot be empty")
        if not 0.0 < self.width_keep_ratio <= 1.0:
            raise ValueError("width_keep_ratio must be in (0.0, 1.0]")
        if any(index < 0 for index in self.depth_layers):
            raise ValueError("depth_layers must be non-negative")
        if not self.width_targets:
            raise ValueError("width_targets cannot be empty")
        if self.width_selection_strategy != "seeded_random":
            raise ValueError("width_selection_strategy must be seeded_random")
        if self.attention_head_dim is not None and self.attention_head_dim <= 0:
            raise ValueError("attention_head_dim must be positive")


@dataclass(frozen=True)
class QwenQualitySearchConfig:
    """Configuration for the GPU-resident two-phase quality search."""

    run_id: str = "qwen-quality-search"
    output_dir: Path = Path("/tmp/slm-optimizer-qwen-quality-search")
    model_id: str = DEFAULT_QWEN_MODEL_ID
    local_files_only: bool = True
    device: str = "cuda"
    max_loss_regression: float = 0.05
    heldout_prompts: tuple[str, ...] = ()
    heldout_prompt_file: Path | None = field(
        default_factory=lambda: Path(os.environ["SLM_QWEN_HELDOUT_PROMPT_FILE"])
        if os.environ.get("SLM_QWEN_HELDOUT_PROMPT_FILE")
        else None
    )
    heldout_prompt_metadata: Mapping[str, object] = field(default_factory=dict)
    benchmark_prompts: tuple[str, ...] = DEFAULT_BENCHMARK_PROMPTS
    quality_proxy_batch_size: int = field(
        default_factory=lambda: int(os.environ.get("SLM_QWEN_QUALITY_PROXY_BATCH_SIZE", "8"))
    )
    benchmark_prompt_batch_size: int = field(
        default_factory=lambda: int(os.environ.get("SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE", "1"))
    )
    benchmark_warmup_iterations: int = 1
    benchmark_iterations: int = 3
    benchmark_max_new_tokens: int = 16
    reject_latency_sample_rate: float = 0.0
    width_group_discovery_enabled: bool = True
    width_group_discovery_max_workers: int | None = None
    width_group_include_weight_magnitude: bool = False
    width_group_discovery_cache_mode: str = "auto"
    width_group_discovery_order: tuple[str, ...] = DISCOVERY_CACHE_DEFAULT_ORDER
    width_group_discovery_cache_dir: str | None = None
    width_pruning_group_map_path: str | None = None
    candidates: tuple[QwenPruningMaskSpec, ...] = (
        QwenPruningMaskSpec(candidate_id="depth0-width995", depth_layers=(), width_keep_ratio=0.995),
        QwenPruningMaskSpec(candidate_id="depth0-width99", depth_layers=(), width_keep_ratio=0.99),
    )
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "qwen-quality-search"
    mlflow_logging_mode: str = MLFLOW_LOGGING_STANDALONE
    artifact_root: str = "s3://mlflow/artifacts/slm-optimizer"

    @property
    def max_candidate_loss(self) -> float:
        return 1.0 + self.max_loss_regression


@dataclass(frozen=True)
class QwenCandidateQualityResult:
    candidate_id: str
    accepted: bool
    heldout_loss: float
    perplexity: float
    loss_regression: float
    depth_layers: tuple[int, ...]
    width_keep_ratio: float
    width_targets: tuple[str, ...]
    masks_applied: int
    masks_restored: bool
    quality_proxy_microbatch_count: int
    quality_proxy_skipped_zero_token_microbatch_count: int
    search_latency_p50_seconds: float
    search_latency_p95_seconds: float
    search_tokens_per_second: float
    search_benchmark_iterations: int
    search_benchmark_warmup_iterations: int
    search_generated_tokens: int = 0
    search_latency_semantics: str = ""
    search_prompt_batch_size: int = 0
    search_prompt_batch_count: int = 0
    search_max_prompt_tokens: int = 0
    search_latency_skipped: bool = False
    search_latency_skip_reason: str = ""
    width_group_ids: tuple[str, ...] = ()
    width_mask_metadata: Mapping[str, object] = field(default_factory=dict)
    mlflow: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "accepted": self.accepted,
            "heldout_loss": self.heldout_loss,
            "perplexity": self.perplexity,
            "loss_regression": self.loss_regression,
            "depth_layers": list(self.depth_layers),
            "width_keep_ratio": self.width_keep_ratio,
            "width_targets": list(self.width_targets),
            "width_group_ids": list(self.width_group_ids),
            "masks_applied": self.masks_applied,
            "masks_restored": self.masks_restored,
            "quality_proxy_microbatch_count": self.quality_proxy_microbatch_count,
            "quality_proxy_skipped_zero_token_microbatch_count": self.quality_proxy_skipped_zero_token_microbatch_count,
            "search_latency_p50_seconds": self.search_latency_p50_seconds,
            "search_latency_p95_seconds": self.search_latency_p95_seconds,
            "search_tokens_per_second": self.search_tokens_per_second,
            "search_benchmark_iterations": self.search_benchmark_iterations,
            "search_benchmark_warmup_iterations": self.search_benchmark_warmup_iterations,
            "search_generated_tokens": self.search_generated_tokens,
            "search_latency_semantics": self.search_latency_semantics,
            "search_prompt_batch_size": self.search_prompt_batch_size,
            "search_prompt_batch_count": self.search_prompt_batch_count,
            "search_max_prompt_tokens": self.search_max_prompt_tokens,
            "search_latency_skipped": self.search_latency_skipped,
            "search_latency_skip_reason": self.search_latency_skip_reason,
            "width_mask_metadata": dict(self.width_mask_metadata),
            "mlflow": dict(self.mlflow),
        }


@dataclass(frozen=True)
class QwenQualitySearchReport:
    run_id: str
    model_id: str
    device: str
    local_files_only: bool
    base_heldout_loss: float
    base_perplexity: float
    max_loss_regression: float
    accepted_count: int
    rejected_count: int
    wall_clock_seconds: float
    candidates: tuple[QwenCandidateQualityResult, ...]
    width_pruning_group_map: Mapping[str, object] | None = None
    prompt_cache: Mapping[str, object] = field(default_factory=dict)
    heldout_prompt_count: int = 0
    heldout_prompt_hash: str = ""
    heldout_prompt_source: str = ""
    heldout_prompt_file: str = ""
    failure_modes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "device": self.device,
            "local_files_only": self.local_files_only,
            "base_heldout_loss": self.base_heldout_loss,
            "base_perplexity": self.base_perplexity,
            "max_loss_regression": self.max_loss_regression,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "wall_clock_seconds": self.wall_clock_seconds,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "width_pruning_group_map": dict(self.width_pruning_group_map) if self.width_pruning_group_map else None,
            "prompt_cache": dict(self.prompt_cache),
            "heldout_prompt_count": self.heldout_prompt_count,
            "heldout_prompt_hash": self.heldout_prompt_hash,
            "heldout_prompt_source": self.heldout_prompt_source,
            "heldout_prompt_file": self.heldout_prompt_file,
            "failure_modes": list(self.failure_modes),
        }


class AppliedQwenMasks:
    """Removable runtime mask handles for one Qwen candidate."""

    def __init__(self, handles: Sequence[Any], *, width_mask_metadata: Mapping[str, object] | None = None):
        self._handles = tuple(handles)
        self.width_mask_metadata = dict(width_mask_metadata or {})
        self.restored = False

    @property
    def count(self) -> int:
        return len(self._handles)

    def restore(self) -> None:
        for handle in self._handles:
            handle.remove()
        self.restored = True

    def __enter__(self) -> "AppliedQwenMasks":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.restore()


@dataclass
class _ResidentPromptBatch:
    prompts: tuple[str, ...]
    padding_side: str | None
    batches: tuple[Mapping[str, Any], ...]
    labels: tuple[Any, ...] = ()
    prompt_batch_size: int = 1
    max_prompt_tokens: int = 0

    @property
    def batch_count(self) -> int:
        return len(self.batches)


@dataclass
class QwenResidentQualityEvaluator:
    """Long-lived Qwen runtime for lean search across many masked candidates."""

    config: QwenQualitySearchConfig
    torch: Any
    tokenizer: Any
    model: Any
    device: str
    base_loss: float
    base_perplexity: float
    heldout_batch: _ResidentPromptBatch
    benchmark_batch: _ResidentPromptBatch
    width_group_map: QwenWidthPruningGroupMap | None = None

    @classmethod
    def from_config(cls, config: QwenQualitySearchConfig) -> "QwenResidentQualityEvaluator":
        config = _resolve_quality_prompt_config(config)
        _validate_quality_config(config)
        torch, tokenizer_cls, model_cls = _require_hf_runtime()
        device = _resolve_device(torch, config.device)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")

        tokenizer = tokenizer_cls.from_pretrained(
            config.model_id,
            local_files_only=config.local_files_only,
            trust_remote_code=True,
        )
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = model_cls.from_pretrained(
            config.model_id,
            local_files_only=config.local_files_only,
            trust_remote_code=True,
            dtype=dtype,
        )
        model.to(device)
        model.eval()
        width_group_map = _discover_width_group_map(config, model)
        heldout_batch = _prepare_prompt_batch(
            torch,
            tokenizer,
            config.heldout_prompts,
            device,
            batch_size=config.quality_proxy_batch_size,
            include_labels=True,
        )
        benchmark_batch = _prepare_prompt_batch(
            torch,
            tokenizer,
            config.benchmark_prompts,
            device,
            batch_size=config.benchmark_prompt_batch_size,
            padding_side="left",
            include_labels=False,
        )
        base_loss = _heldout_next_token_loss(
            torch,
            model,
            tokenizer,
            config.heldout_prompts,
            device,
            prompt_batch=heldout_batch,
        )
        return cls(
            config=config,
            torch=torch,
            tokenizer=tokenizer,
            model=model,
            device=device,
            base_loss=base_loss,
            base_perplexity=_perplexity(base_loss),
            heldout_batch=heldout_batch,
            benchmark_batch=benchmark_batch,
            width_group_map=width_group_map,
        )

    def evaluate(self, config: QwenQualitySearchConfig) -> QwenQualitySearchReport:
        config = _resolve_quality_prompt_config(config)
        _validate_quality_config(config)
        start = time.monotonic()
        config.output_dir.mkdir(parents=True, exist_ok=True)
        for candidate in config.candidates:
            candidate.validate()

        heldout_batch = self._heldout_batch_for(config)
        base_loss = self.base_loss
        base_perplexity = self.base_perplexity
        if heldout_batch is not self.heldout_batch:
            base_loss = _heldout_next_token_loss(
                self.torch,
                self.model,
                self.tokenizer,
                config.heldout_prompts,
                self.device,
                prompt_batch=heldout_batch,
            )
            base_perplexity = _perplexity(base_loss)
        max_loss = base_loss * config.max_candidate_loss
        benchmark_batch = self._benchmark_batch_for(config)
        quality_proxy_microbatch_count = int(heldout_batch.batch_count)
        quality_proxy_skipped_zero_token_microbatch_count = _zero_valid_label_microbatch_count(heldout_batch)
        results: list[QwenCandidateQualityResult] = []
        for candidate in config.candidates:
            with apply_qwen_pruning_masks(
                self.torch,
                self.model,
                candidate,
                device=self.device,
                width_group_map=self.width_group_map,
            ) as masks:
                candidate_loss = _heldout_next_token_loss(
                    self.torch,
                    self.model,
                    self.tokenizer,
                    config.heldout_prompts,
                    self.device,
                    prompt_batch=heldout_batch,
                )
                candidate_perplexity = _perplexity(candidate_loss)
                loss_regression = (candidate_loss - base_loss) / base_loss if base_loss else math.inf
                accepted = candidate_loss <= max_loss
                search_latency_skipped = False
                search_latency_skip_reason = ""
                if accepted or _should_benchmark_rejected_candidate(config, candidate):
                    search_latencies, search_generated_tokens, search_batch_stats = _masked_generation_latency(
                        self.torch,
                        self.model,
                        self.tokenizer,
                        config,
                        self.device,
                        prompt_batch=benchmark_batch,
                    )
                    search_benchmark_iterations = config.benchmark_iterations
                    search_benchmark_warmup_iterations = config.benchmark_warmup_iterations
                    search_latency_semantics = _generation_latency_semantics(search_batch_stats.prompt_batch_size)
                    search_prompt_batch_size = int(search_batch_stats.prompt_batch_size)
                    search_prompt_batch_count = int(search_batch_stats.prompt_batch_count)
                    search_max_prompt_tokens = int(search_batch_stats.max_prompt_tokens)
                else:
                    search_latencies = []
                    search_generated_tokens = 0
                    search_latency_semantics = ""
                    search_prompt_batch_size = 0
                    search_prompt_batch_count = 0
                    search_max_prompt_tokens = 0
                    search_benchmark_iterations = 0
                    search_benchmark_warmup_iterations = 0
                    search_latency_skipped = True
                    search_latency_skip_reason = "quality_gate_rejected"
                mlflow_payload: Mapping[str, object] = {}
                if accepted:
                    mlflow_payload = _log_candidate_to_mlflow(
                        config,
                        candidate,
                        base_loss=base_loss,
                        candidate_loss=candidate_loss,
                        candidate_perplexity=candidate_perplexity,
                        loss_regression=loss_regression,
                        masks_applied=masks.count,
                        width_mask_metadata=masks.width_mask_metadata,
                        search_latency_p95_seconds=_percentile(search_latencies, 95),
                        search_tokens_per_second=_tokens_per_second(search_generated_tokens, search_latencies),
                    )
            results.append(
                QwenCandidateQualityResult(
                    candidate_id=candidate.candidate_id,
                    accepted=accepted,
                    heldout_loss=round(candidate_loss, 6),
                    perplexity=round(candidate_perplexity, 6),
                    loss_regression=round(loss_regression, 6),
                    depth_layers=candidate.depth_layers,
                    width_keep_ratio=candidate.width_keep_ratio,
                    width_targets=candidate.width_targets,
                    width_group_ids=candidate.width_group_ids,
                    masks_applied=masks.count,
                    masks_restored=masks.restored,
                    quality_proxy_microbatch_count=quality_proxy_microbatch_count,
                    quality_proxy_skipped_zero_token_microbatch_count=quality_proxy_skipped_zero_token_microbatch_count,
                    search_latency_p50_seconds=round(_percentile(search_latencies, 50), 6),
                    search_latency_p95_seconds=round(_percentile(search_latencies, 95), 6),
                    search_tokens_per_second=round(_tokens_per_second(search_generated_tokens, search_latencies), 6),
                    search_benchmark_iterations=search_benchmark_iterations,
                    search_benchmark_warmup_iterations=search_benchmark_warmup_iterations,
                    search_generated_tokens=int(search_generated_tokens),
                    search_latency_semantics=search_latency_semantics,
                    search_prompt_batch_size=search_prompt_batch_size,
                    search_prompt_batch_count=search_prompt_batch_count,
                    search_max_prompt_tokens=search_max_prompt_tokens,
                    search_latency_skipped=search_latency_skipped,
                    search_latency_skip_reason=search_latency_skip_reason,
                    width_mask_metadata=masks.width_mask_metadata,
                    mlflow=mlflow_payload,
                )
            )

        report = QwenQualitySearchReport(
            run_id=config.run_id,
            model_id=config.model_id,
            device=self.device,
            local_files_only=config.local_files_only,
            base_heldout_loss=round(base_loss, 6),
            base_perplexity=round(base_perplexity, 6),
            max_loss_regression=config.max_loss_regression,
            accepted_count=sum(1 for result in results if result.accepted),
            rejected_count=sum(1 for result in results if not result.accepted),
            wall_clock_seconds=round(time.monotonic() - start, 6),
            candidates=tuple(results),
            width_pruning_group_map=_group_map_report_payload(self.width_group_map),
            prompt_cache={
                "heldout_prompts_reused": heldout_batch is self.heldout_batch,
                "benchmark_prompts_reused": benchmark_batch is self.benchmark_batch,
                "heldout_prompt_count": len(config.heldout_prompts),
                "heldout_prompt_hash": _heldout_prompt_hash(config.heldout_prompts),
                "heldout_prompt_batch_size": heldout_batch.prompt_batch_size,
                "heldout_prompt_batch_count": heldout_batch.batch_count,
                "heldout_skipped_zero_token_microbatch_count": quality_proxy_skipped_zero_token_microbatch_count,
                "heldout_max_prompt_tokens": heldout_batch.max_prompt_tokens,
                "benchmark_prompt_count": len(config.benchmark_prompts),
                "benchmark_prompt_batch_size": benchmark_batch.prompt_batch_size,
                "benchmark_prompt_batch_count": benchmark_batch.batch_count,
                "benchmark_max_prompt_tokens": benchmark_batch.max_prompt_tokens,
                **_heldout_prompt_report_metadata(config),
            },
            **_heldout_prompt_report_fields(config),
        )
        _write_report(config.output_dir, report)
        return report

    def _heldout_batch_for(self, config: QwenQualitySearchConfig) -> _ResidentPromptBatch:
        if (
            tuple(config.heldout_prompts) == self.heldout_batch.prompts
            and int(config.quality_proxy_batch_size) == self.heldout_batch.prompt_batch_size
        ):
            return self.heldout_batch
        return _prepare_prompt_batch(
            self.torch,
            self.tokenizer,
            config.heldout_prompts,
            self.device,
            batch_size=config.quality_proxy_batch_size,
            include_labels=True,
        )

    def _benchmark_batch_for(self, config: QwenQualitySearchConfig) -> _ResidentPromptBatch:
        if (
            tuple(config.benchmark_prompts) == self.benchmark_batch.prompts
            and int(config.benchmark_prompt_batch_size) == self.benchmark_batch.prompt_batch_size
        ):
            return self.benchmark_batch
        return _prepare_prompt_batch(
            self.torch,
            self.tokenizer,
            config.benchmark_prompts,
            self.device,
            batch_size=config.benchmark_prompt_batch_size,
            padding_side="left",
            include_labels=False,
        )


def run_qwen_quality_search(config: QwenQualitySearchConfig | None = None) -> QwenQualitySearchReport:
    """Load Qwen once, run masked candidates, and log accepted candidates."""

    search_config = _resolve_quality_prompt_config(config or QwenQualitySearchConfig())
    start = time.monotonic()
    search_config.output_dir.mkdir(parents=True, exist_ok=True)
    _validate_quality_config(search_config)
    try:
        evaluator = QwenResidentQualityEvaluator.from_config(search_config)
    except Exception as exc:  # pragma: no cover - live dependency/environment surface
        device = search_config.device if search_config.device != "auto" else "unknown"
        failure = "cuda_unavailable" if str(exc) == "cuda_unavailable" else f"qwen_load_failed: {exc}"
        return _failure_report(search_config, start, device, (failure,))
    return evaluator.evaluate(search_config)


def apply_qwen_pruning_masks(
    torch: Any,
    model: Any,
    spec: QwenPruningMaskSpec,
    *,
    device: str,
    width_group_map: QwenWidthPruningGroupMap | None = None,
) -> AppliedQwenMasks:
    """Apply temporary depth and width masks without reloading the model."""

    spec.validate()
    handles: list[Any] = []
    layer_pattern = re.compile(r"(?:^|\.)layers\.(\d+)$")
    depth_layers = set(spec.depth_layers)
    width_modules: list[tuple[str, Any, int, int | None, str]] = []

    selected_groups = {}
    if spec.width_group_ids:
        if width_group_map is None:
            raise ValueError("width_group_ids require a width_pruning_group_map")
        selected_groups = {group.group_id: group for group in width_group_map.groups if group.group_id in spec.width_group_ids}
        missing_group_ids = set(spec.width_group_ids) - set(selected_groups)
        if missing_group_ids:
            raise ValueError(f"unknown width_pruning_group_ids: {','.join(sorted(missing_group_ids))}")

    structured_module_mask_count = 0
    for name, module in model.named_modules():
        layer_match = layer_pattern.search(name)
        if layer_match and int(layer_match.group(1)) in depth_layers:
            handles.append(module.register_forward_hook(_skip_layer_hook))
            continue

        for group in selected_groups.values():
            if name in group.module_names:
                out_features = int(getattr(module, "out_features", 0) or 0)
                if out_features > 0:
                    channel_indices = group.module_channel_indices.get(name, group.channel_indices)
                    mask = _channel_mask_from_indices(torch, out_features, channel_indices, device)
                    handles.append(module.register_forward_hook(_width_mask_hook(mask)))
                    structured_module_mask_count += 1

        target = _width_target_for_module(name, spec.width_targets)
        if not spec.width_group_ids and spec.width_keep_ratio < 1.0 and target is not None:
            out_features = int(getattr(module, "out_features", 0) or 0)
            if out_features > 0:
                width_modules.append((name, module, out_features, _layer_index(name), target))

    width_metadata = _build_width_mask_metadata(
        model,
        spec,
        width_modules,
        selected_groups=selected_groups,
        structured_module_mask_count=structured_module_mask_count,
    )
    for group in width_metadata["groups"]:
        mask = _channel_mask(torch, int(group["out_features"]), tuple(int(index) for index in group["selected_indices"]), device)
        for module_name in group["module_names"]:
            module = next(module for name, module, *_ in width_modules if name == module_name)
            handles.append(module.register_forward_hook(_width_mask_hook(mask)))

    return AppliedQwenMasks(handles, width_mask_metadata=width_metadata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run GPU-resident Qwen quality search")
    parser.add_argument("--run-id", default="qwen-quality-search")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/slm-optimizer-qwen-quality-search"))
    parser.add_argument("--model-id", default=DEFAULT_QWEN_MODEL_ID)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--allow-downloads", action="store_true")
    parser.add_argument("--max-loss-regression", type=float, default=0.05)
    parser.add_argument(
        "--heldout-prompt-file",
        type=Path,
        default=Path(os.environ["SLM_QWEN_HELDOUT_PROMPT_FILE"])
        if os.environ.get("SLM_QWEN_HELDOUT_PROMPT_FILE")
        else None,
        help="Optional .txt or .json held-out prompt file. Defaults to built-in prompts when unset.",
    )
    parser.add_argument("--benchmark-iterations", type=int, default=3)
    parser.add_argument("--benchmark-max-new-tokens", type=int, default=16)
    parser.add_argument(
        "--quality-proxy-batch-size",
        type=int,
        default=int(os.environ.get("SLM_QWEN_QUALITY_PROXY_BATCH_SIZE", "8")),
    )
    parser.add_argument(
        "--benchmark-prompt-batch-size",
        type=int,
        default=int(os.environ.get("SLM_QWEN_BENCHMARK_PROMPT_BATCH_SIZE", "1")),
    )
    parser.add_argument("--reject-latency-sample-rate", type=float, default=0.0)
    parser.add_argument("--mlflow-tracking-uri")
    parser.add_argument("--mlflow-experiment-name", default="qwen-quality-search")
    args = parser.parse_args(argv)
    report = run_qwen_quality_search(
        QwenQualitySearchConfig(
            run_id=args.run_id,
            output_dir=args.output_dir,
            model_id=args.model_id,
            device=args.device,
            local_files_only=not args.allow_downloads,
            max_loss_regression=args.max_loss_regression,
            heldout_prompt_file=args.heldout_prompt_file,
            benchmark_iterations=args.benchmark_iterations,
            benchmark_max_new_tokens=args.benchmark_max_new_tokens,
            quality_proxy_batch_size=args.quality_proxy_batch_size,
            benchmark_prompt_batch_size=args.benchmark_prompt_batch_size,
            reject_latency_sample_rate=args.reject_latency_sample_rate,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
            mlflow_experiment_name=args.mlflow_experiment_name,
        )
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if not report.failure_modes else 1


def _prepare_prompt_batch(
    torch: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    device: str,
    *,
    batch_size: int = 1,
    padding_side: str | None = None,
    include_labels: bool = False,
) -> _ResidentPromptBatch:
    has_padding_side = hasattr(tokenizer, "padding_side")
    original_padding_side = getattr(tokenizer, "padding_side", None)
    if padding_side is not None and has_padding_side:
        tokenizer.padding_side = padding_side
    batches: list[Mapping[str, Any]] = []
    labels: list[Any] = []
    max_prompt_tokens = 0
    try:
        for chunk in _chunk_prompts(tuple(prompts), int(batch_size)):
            batch = tokenizer(tuple(chunk), return_tensors="pt", padding=True)
            batch = {key: value.to(device) for key, value in batch.items()}
            max_prompt_tokens = max(max_prompt_tokens, _input_token_length(batch.get("input_ids")))
            if include_labels:
                batch_labels = batch["input_ids"].clone()
                pad_token_id = getattr(tokenizer, "pad_token_id", None)
                if pad_token_id is not None:
                    batch_labels[batch_labels == pad_token_id] = -100
                labels.append(batch_labels)
            batches.append(batch)
    finally:
        if padding_side is not None and has_padding_side:
            tokenizer.padding_side = original_padding_side
    return _ResidentPromptBatch(
        prompts=tuple(prompts),
        padding_side=padding_side,
        batches=tuple(batches),
        labels=tuple(labels),
        prompt_batch_size=int(batch_size),
        max_prompt_tokens=max_prompt_tokens,
    )


def _heldout_next_token_loss(
    torch: Any,
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    device: str,
    *,
    prompt_batch: _ResidentPromptBatch | None = None,
) -> float:
    if prompt_batch is None:
        prompt_batch = _prepare_prompt_batch(
            torch,
            tokenizer,
            prompts,
            device,
            batch_size=8,
            include_labels=True,
        )
    total_nll = 0.0
    total_valid_tokens = 0
    for index, batch in enumerate(prompt_batch.batches):
        labels = (
            prompt_batch.labels[index].clone()
            if index < len(prompt_batch.labels)
            else batch["input_ids"].clone()
        )
        valid_tokens = _valid_label_token_count(labels)
        if valid_tokens <= 0:
            LOGGER.warning(
                "Skipping quality proxy microbatch %s with zero valid shifted label tokens",
                index,
            )
            continue
        with torch.no_grad():
            outputs = model(**dict(batch), labels=labels)
        batch_loss = float(outputs.loss.detach().cpu().item())
        total_nll += batch_loss * valid_tokens
        total_valid_tokens += valid_tokens
    if total_valid_tokens <= 0:
        raise RuntimeError("quality_proxy_batch_has_no_valid_label_tokens")
    return total_nll / total_valid_tokens


def _valid_label_token_count(labels: Any) -> int:
    shifted_labels = labels[..., 1:] if getattr(labels, "ndim", 0) >= 2 else labels[1:]
    mask = shifted_labels != -100
    count = mask.sum()
    item = getattr(count, "item", None)
    return int(item() if callable(item) else count)


def _zero_valid_label_microbatch_count(prompt_batch: _ResidentPromptBatch) -> int:
    count = 0
    for index, batch in enumerate(prompt_batch.batches):
        labels = prompt_batch.labels[index] if index < len(prompt_batch.labels) else batch["input_ids"]
        if _valid_label_token_count(labels) <= 0:
            count += 1
    return count


def _masked_generation_latency(
    torch: Any,
    model: Any,
    tokenizer: Any,
    config: QwenQualitySearchConfig,
    device: str,
    *,
    prompt_batch: _ResidentPromptBatch | None = None,
) -> tuple[list[float], int, QwenGenerationBatchStats]:
    benchmark_config = _SearchLatencyBenchmarkConfig(
        prompts=config.benchmark_prompts,
        max_new_tokens=config.benchmark_max_new_tokens,
        warmup_iterations=config.benchmark_warmup_iterations,
        benchmark_iterations=config.benchmark_iterations,
        prompt_batch_size=config.benchmark_prompt_batch_size,
    )
    original_padding_side = getattr(tokenizer, "padding_side", None)
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
    try:
        latencies, generated_tokens, _generation_start_allocated, batch_stats = _run_generate_benchmark(
            torch,
            model,
            tokenizer,
            benchmark_config,
            device,
            prepared_batches=None if prompt_batch is None else prompt_batch.batches,
        )
        return latencies, generated_tokens, batch_stats
    finally:
        if original_padding_side is not None:
            tokenizer.padding_side = original_padding_side


def _generation_latency_semantics(prompt_batch_size: int) -> str:
    return "per_prompt_generation_complete" if int(prompt_batch_size) <= 1 else "per_microbatch_generation_complete"


class _SearchLatencyBenchmarkConfig:
    def __init__(
        self,
        *,
        prompts: tuple[str, ...],
        max_new_tokens: int,
        warmup_iterations: int,
        benchmark_iterations: int,
        prompt_batch_size: int,
    ) -> None:
        self.prompts = prompts
        self.max_new_tokens = max_new_tokens
        self.warmup_iterations = warmup_iterations
        self.benchmark_iterations = benchmark_iterations
        self.prompt_batch_size = prompt_batch_size


def _tokens_per_second(generated_tokens: int, latencies: Sequence[float]) -> float:
    total_latency = sum(latencies)
    return generated_tokens / total_latency if total_latency else 0.0


def _should_benchmark_rejected_candidate(config: QwenQualitySearchConfig, candidate: QwenPruningMaskSpec) -> bool:
    sample_rate = float(config.reject_latency_sample_rate)
    if sample_rate <= 0.0:
        return False
    if sample_rate >= 1.0:
        return True
    digest = hashlib.sha256(f"{config.run_id}:{candidate.candidate_id}".encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / float(0xFFFFFFFF)
    return bucket < sample_rate


def load_qwen_heldout_prompts(path: str | Path) -> tuple[tuple[str, ...], Mapping[str, object]]:
    """Load, normalize, dedupe, and hash user-supplied held-out prompts."""

    prompt_path = Path(path)
    if not prompt_path.exists():
        raise ValueError(f"heldout prompt file does not exist: {prompt_path}")
    if not prompt_path.is_file():
        raise ValueError(f"heldout prompt path is not a file: {prompt_path}")

    suffix = prompt_path.suffix.lower()
    if suffix == ".txt":
        raw_prompts: Sequence[object] = prompt_path.read_text(encoding="utf-8").splitlines()
        prompt_format = "txt"
    elif suffix == ".json":
        try:
            payload = json.loads(prompt_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"heldout prompt JSON is invalid: {prompt_path}: {exc}") from exc
        raw_prompts = _json_prompt_sequence(payload, prompt_path)
        prompt_format = "json"
    else:
        raise ValueError(f"unsupported heldout prompt file extension: {prompt_path.suffix}; expected .txt or .json")

    prompts, metadata = _normalize_heldout_prompts(
        raw_prompts,
        source="file",
        source_path=str(prompt_path),
        source_format=prompt_format,
    )
    return prompts, metadata


def _json_prompt_sequence(payload: object, prompt_path: Path) -> Sequence[object]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for key in ("prompts", "heldout_prompts", "held_out_prompts"):
            value = payload.get(key)
            if value is not None:
                if not isinstance(value, list):
                    raise ValueError(f"heldout prompt JSON field {key!r} must be a list: {prompt_path}")
                return value
    raise ValueError("heldout prompt JSON must be a list of strings or an object with a prompts list")


def _normalize_heldout_prompts(
    prompts: Sequence[object],
    *,
    source: str,
    source_path: str = "",
    source_format: str = "config",
) -> tuple[tuple[str, ...], Mapping[str, object]]:
    normalized: list[str] = []
    seen: set[str] = set()
    duplicate_count = 0
    for index, prompt in enumerate(prompts):
        if not isinstance(prompt, str):
            raise ValueError(f"heldout prompt {index} must be a string")
        normalized_prompt = prompt.strip()
        if not normalized_prompt:
            raise ValueError(f"heldout prompt {index} cannot be empty")
        if normalized_prompt in seen:
            duplicate_count += 1
            continue
        seen.add(normalized_prompt)
        normalized.append(normalized_prompt)
    if not normalized:
        raise ValueError("heldout prompts cannot be empty")
    prompt_tuple = tuple(normalized)
    return prompt_tuple, {
        "heldout_prompt_source": source,
        "heldout_prompt_file": source_path,
        "heldout_prompt_format": source_format,
        "heldout_prompt_count": len(prompt_tuple),
        "heldout_prompt_hash": _heldout_prompt_hash(prompt_tuple),
        "heldout_prompt_hash_algorithm": HELDOUT_PROMPT_HASH_ALGORITHM,
        "heldout_prompt_duplicate_count": duplicate_count,
    }


def _heldout_prompt_hash(prompts: Sequence[str]) -> str:
    payload = json.dumps(tuple(prompts), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolve_quality_prompt_config(
    config: QwenQualitySearchConfig,
    *,
    require_heldout_prompt_file: bool = False,
) -> QwenQualitySearchConfig:
    if config.heldout_prompt_file is not None:
        prompts, metadata = load_qwen_heldout_prompts(config.heldout_prompt_file)
    elif require_heldout_prompt_file:
        raise ValueError("heldout_prompt_file is required when lean quality search is enabled")
    elif not config.heldout_prompts:
        raise ValueError("heldout prompts cannot be empty; configure heldout_prompt_file or prompt splits")
    else:
        prompts, metadata = _normalize_heldout_prompts(
            tuple(config.heldout_prompts),
            source="config",
        )
    return replace(config, heldout_prompts=prompts, heldout_prompt_metadata=metadata)


def _heldout_prompt_report_metadata(config: QwenQualitySearchConfig) -> dict[str, object]:
    metadata = dict(config.heldout_prompt_metadata or {})
    if metadata:
        return metadata
    _, generated = _normalize_heldout_prompts(tuple(config.heldout_prompts), source="config")
    return dict(generated)


def _heldout_prompt_report_fields(config: QwenQualitySearchConfig) -> dict[str, object]:
    metadata = _heldout_prompt_report_metadata(config)
    return {
        "heldout_prompt_count": int(metadata.get("heldout_prompt_count", len(config.heldout_prompts))),
        "heldout_prompt_hash": str(metadata.get("heldout_prompt_hash", _heldout_prompt_hash(config.heldout_prompts))),
        "heldout_prompt_source": str(metadata.get("heldout_prompt_source", "")),
        "heldout_prompt_file": str(metadata.get("heldout_prompt_file", "")),
    }


def _log_candidate_to_mlflow(
    config: QwenQualitySearchConfig,
    candidate: QwenPruningMaskSpec,
    *,
    base_loss: float,
    candidate_loss: float,
    candidate_perplexity: float,
    loss_regression: float,
    masks_applied: int,
    width_mask_metadata: Mapping[str, object],
    search_latency_p95_seconds: float,
    search_tokens_per_second: float,
) -> Mapping[str, object]:
    artifact_uri = (
        f"{config.artifact_root.rstrip('/')}/{config.mlflow_experiment_name}/{config.run_id}/"
        f"quality-search/{candidate.candidate_id}"
    )
    prompt_metadata = _heldout_prompt_report_metadata(config)
    if not config.mlflow_tracking_uri:
        return {
            "tracking_enabled": False,
            "planned_experiment": config.mlflow_experiment_name,
            "artifact_uri": artifact_uri,
            "width_mask_metadata_artifact": WIDTH_MASK_METADATA_ARTIFACT,
            **prompt_metadata,
        }
    if config.mlflow_logging_mode == MLFLOW_LOGGING_CALLER_OWNED:
        return {
            "tracking_enabled": False,
            "caller_owned": True,
            "planned_experiment": config.mlflow_experiment_name,
            "artifact_uri": artifact_uri,
            "width_mask_metadata_artifact": WIDTH_MASK_METADATA_ARTIFACT,
            **prompt_metadata,
        }

    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install the tracking optional dependencies to log Qwen candidates") from exc

    width_mask_summary = _width_mask_mlflow_params(width_mask_metadata)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{config.run_id}-{candidate.candidate_id}") as run:
        mlflow.log_params(
            {
                "schema.version": "qwen-quality-search-v1",
                "candidate_id": candidate.candidate_id,
                "base_model_id": config.model_id,
                "local_files_only": str(config.local_files_only).lower(),
                "depth_layers": ",".join(str(index) for index in candidate.depth_layers),
                "width_keep_ratio": str(candidate.width_keep_ratio),
                "width_targets": ",".join(candidate.width_targets),
                "width_group_ids": ",".join(candidate.width_group_ids),
                "width_mask_metadata_artifact": WIDTH_MASK_METADATA_ARTIFACT,
                "artifact_uri": artifact_uri,
                "heldout_prompt_count": str(prompt_metadata["heldout_prompt_count"]),
                "heldout_prompt_hash": str(prompt_metadata["heldout_prompt_hash"]),
                "heldout_prompt_source": str(prompt_metadata["heldout_prompt_source"]),
                "heldout_prompt_file": str(prompt_metadata["heldout_prompt_file"]),
                "quality_proxy_batch_size": str(config.quality_proxy_batch_size),
                "benchmark_prompt_batch_size": str(config.benchmark_prompt_batch_size),
                **width_mask_summary,
            }
        )
        mlflow.log_dict(dict(width_mask_metadata), WIDTH_MASK_METADATA_ARTIFACT)
        mlflow.log_metrics(
            {
                "quality.base_heldout_loss": float(base_loss),
                "quality.heldout_loss": float(candidate_loss),
                "quality.perplexity": float(candidate_perplexity),
                "quality.loss_regression": float(loss_regression),
                "quality.max_loss_regression": float(config.max_loss_regression),
                "quality.accepted": 1.0,
                "pruning.masks_applied": float(masks_applied),
                "search.latency_p95_seconds": float(search_latency_p95_seconds),
                "search.tokens_per_second": float(search_tokens_per_second),
                "search.benchmark_iterations": float(config.benchmark_iterations),
                "search.benchmark_warmup_iterations": float(config.benchmark_warmup_iterations),
            }
        )
        mlflow.set_tags(
            {
                "slm.schema.version": "qwen-quality-search-v1",
                "slm.base_model": config.model_id,
                "slm.candidate_id": candidate.candidate_id,
                "slm.stage": "quality_search",
                "slm.artifact.candidate": artifact_uri,
            }
        )
        return {
            "tracking_enabled": True,
            "tracking_uri": config.mlflow_tracking_uri,
            "experiment_name": config.mlflow_experiment_name,
            "run_id": run.info.run_id,
            "artifact_uri": artifact_uri,
            "width_mask_metadata_artifact": WIDTH_MASK_METADATA_ARTIFACT,
            **prompt_metadata,
        }


def _width_mask_mlflow_params(width_mask_metadata: Mapping[str, object]) -> dict[str, str]:
    groups = width_mask_metadata.get("groups", ())
    if not isinstance(groups, Sequence) or isinstance(groups, (str, bytes)):
        groups = ()
    selected_channel_count = 0
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        selected_indices = group.get("selected_indices", ())
        if isinstance(selected_indices, Sequence) and not isinstance(selected_indices, (str, bytes)):
            selected_channel_count += len(selected_indices)
    return {
        "width_mask_schema_version": str(width_mask_metadata.get("schema_version", "")),
        "width_selection_strategy": str(width_mask_metadata.get("selection_strategy", "")),
        "width_mask_seed": str(width_mask_metadata.get("seed", "")),
        "width_mask_group_count": str(len(groups)),
        "width_mask_total_selected_channels": str(selected_channel_count),
        "width_mask_broad_ratio_group_count": str(width_mask_metadata.get("broad_ratio_group_count", len(groups))),
        "width_mask_structured_group_count": str(width_mask_metadata.get("structured_group_count", 0)),
        "width_mask_structured_module_mask_count": str(width_mask_metadata.get("structured_module_mask_count", 0)),
        "width_keep_ratio_role": str(width_mask_metadata.get("width_keep_ratio_role", "")),
    }


def _resolve_device(torch: Any, requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _require_hf_runtime() -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(str(exc)) from exc
    return torch, AutoTokenizer, AutoModelForCausalLM


def _is_width_target(module_name: str, targets: Sequence[str]) -> bool:
    return _width_target_for_module(module_name, targets) is not None


def _width_target_for_module(module_name: str, targets: Sequence[str]) -> str | None:
    if "self_attn" in targets and "self_attn" in module_name and any(
        suffix in module_name for suffix in ("q_proj", "k_proj", "v_proj", "o_proj")
    ):
        return "self_attn"
    if "mlp" in targets and "mlp" in module_name and any(
        suffix in module_name for suffix in ("gate_proj", "up_proj", "down_proj")
    ):
        return "mlp"
    return None


def _layer_index(module_name: str) -> int | None:
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", module_name)
    return int(match.group(1)) if match else None


def _skip_layer_hook(module: Any, inputs: tuple[Any, ...], output: Any) -> Any:
    if not inputs:
        return output
    hidden_states = inputs[0]
    if isinstance(output, tuple):
        return (hidden_states, *output[1:])
    return hidden_states


def _width_mask_hook(mask: Any):
    def hook(module: Any, inputs: tuple[Any, ...], output: Any) -> Any:
        return output * mask.to(device=output.device, dtype=output.dtype)

    return hook


def _build_width_mask_metadata(
    model: Any,
    spec: QwenPruningMaskSpec,
    width_modules: Sequence[tuple[str, Any, int, int | None, str]],
    *,
    selected_groups: Mapping[str, Any] | None = None,
    structured_module_mask_count: int = 0,
) -> dict[str, object]:
    selected_groups = dict(selected_groups or {})
    seed = spec.width_mask_seed if spec.width_mask_seed is not None else _stable_width_seed(spec)
    head_dim = spec.attention_head_dim if spec.attention_head_dim is not None else _model_attention_head_dim(model)
    grouped: dict[tuple[int | None, str, int], list[str]] = {}
    for name, _module, out_features, layer_index, target in width_modules:
        grouped.setdefault((layer_index, target, out_features), []).append(name)

    groups: list[dict[str, object]] = []
    for group_index, ((layer_index, target, out_features), module_names) in enumerate(sorted(grouped.items(), key=lambda item: str(item[0]))):
        if target == "self_attn" and head_dim is not None:
            _validate_attention_group(out_features, head_dim, module_names)
            selected_groups, selected_indices = _selected_attention_head_indices(out_features, head_dim, spec.width_keep_ratio, seed, group_index)
        else:
            selected_groups = ()
            keep_count = _width_keep_count(out_features, spec.width_keep_ratio)
            selected_indices = _selected_channel_indices(out_features, keep_count, seed, group_index)
        groups.append(
            {
                "group_id": f"layer{layer_index if layer_index is not None else 'global'}-{target}-out{out_features}",
                "layer_index": layer_index,
                "target": target,
                "out_features": out_features,
                "keep_count": len(selected_indices),
                "module_names": sorted(module_names),
                "selected_groups": list(selected_groups),
                "selected_indices": list(selected_indices),
            }
        )

    return {
        "schema_version": "qwen-width-mask-v1",
        "selection_strategy": spec.width_selection_strategy,
        "seed": seed,
        "width_keep_ratio": spec.width_keep_ratio,
        "width_keep_ratio_role": "structured_budget_metadata" if spec.width_group_ids else "broad_ratio_mask",
        "attention_head_dim": head_dim,
        "structured_group_ids": list(spec.width_group_ids),
        "structured_group_count": len(spec.width_group_ids),
        "structured_module_mask_count": int(structured_module_mask_count),
        "structured_groups": [selected_groups[group_id].to_dict() for group_id in spec.width_group_ids if group_id in selected_groups],
        "broad_ratio_group_count": len(groups),
        "groups": groups,
    }


def _stable_width_seed(spec: QwenPruningMaskSpec) -> int:
    payload = {
        "candidate_id": spec.candidate_id,
        "depth_layers": list(spec.depth_layers),
        "width_keep_ratio": spec.width_keep_ratio,
        "width_targets": list(spec.width_targets),
        "width_group_ids": list(spec.width_group_ids),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _model_attention_head_dim(model: Any) -> int | None:
    config = getattr(model, "config", None)
    hidden_size = getattr(config, "hidden_size", None)
    attention_heads = getattr(config, "num_attention_heads", None)
    if not hidden_size or not attention_heads:
        return None
    if int(hidden_size) % int(attention_heads) != 0:
        return None
    return int(hidden_size) // int(attention_heads)


def _validate_attention_group(out_features: int, head_dim: int, module_names: Sequence[str]) -> None:
    if out_features % head_dim != 0:
        raise ValueError(
            "unsafe width-pruning recipe: attention out_features must be divisible by attention_head_dim "
            f"for {', '.join(module_names)}"
        )


def _width_keep_count(out_features: int, keep_ratio: float) -> int:
    return max(1, min(out_features, int(round(out_features * keep_ratio))))


def _selected_channel_indices(out_features: int, keep_count: int, seed: int, group_index: int) -> tuple[int, ...]:
    rng = random.Random(seed + group_index)
    return tuple(sorted(rng.sample(range(out_features), keep_count)))


def _selected_attention_head_indices(
    out_features: int,
    head_dim: int,
    keep_ratio: float,
    seed: int,
    group_index: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    head_count = out_features // head_dim
    keep_heads = _width_keep_count(head_count, keep_ratio)
    selected_heads = _selected_channel_indices(head_count, keep_heads, seed, group_index)
    selected_indices = tuple(
        channel
        for head_index in selected_heads
        for channel in range(head_index * head_dim, (head_index + 1) * head_dim)
    )
    return selected_heads, selected_indices


def _channel_mask(torch: Any, out_features: int, selected_indices: Sequence[int], device: str) -> Any:
    mask = torch.zeros(out_features, device=device)
    if selected_indices:
        mask[list(selected_indices)] = 1.0
    return mask


def _channel_mask_from_indices(torch: Any, out_features: int, channel_indices: Sequence[int], device: str) -> Any:
    mask = torch.ones(out_features, device=device)
    for index in channel_indices:
        if 0 <= int(index) < out_features:
            mask[int(index)] = 0.0
    return mask


def _discover_width_group_map(config: QwenQualitySearchConfig, model: Any) -> QwenWidthPruningGroupMap | None:
    if config.width_pruning_group_map_path:
        return load_qwen_width_group_map(config.width_pruning_group_map_path)
    if not config.width_group_discovery_enabled:
        return None
    if not any(candidate.width_keep_ratio < 1.0 or candidate.width_group_ids for candidate in config.candidates):
        return None

    width_targets = tuple(sorted({target for candidate in config.candidates for target in candidate.width_targets}))
    discovery = discover_qwen_width_pruning_groups_with_cache(
        model,
        model_id=config.model_id,
        width_targets=width_targets,
        max_workers=config.width_group_discovery_max_workers,
        include_weight_magnitude=config.width_group_include_weight_magnitude,
        cache_mode=config.width_group_discovery_cache_mode,
        discovery_order=config.width_group_discovery_order,
        cache_dir=config.width_group_discovery_cache_dir,
    )
    group_map = discovery.group_map
    path = config.output_dir / "qwen-width-pruning-group-map.json"
    path.write_text(qwen_width_group_map_to_json(group_map), encoding="utf-8")
    return group_map


def _validate_quality_config(config: QwenQualitySearchConfig) -> None:
    if config.quality_proxy_batch_size <= 0:
        raise ValueError("quality_proxy_batch_size must be positive")
    if config.benchmark_prompt_batch_size <= 0:
        raise ValueError("benchmark_prompt_batch_size must be positive")
    if config.benchmark_warmup_iterations < 0:
        raise ValueError("benchmark_warmup_iterations must be non-negative")
    if config.benchmark_iterations <= 0:
        raise ValueError("benchmark_iterations must be positive")
    if config.benchmark_max_new_tokens <= 0:
        raise ValueError("benchmark_max_new_tokens must be positive")
    if not config.benchmark_prompts:
        raise ValueError("benchmark_prompts cannot be empty")
    if not 0.0 <= float(config.reject_latency_sample_rate) <= 1.0:
        raise ValueError("reject_latency_sample_rate must be in [0.0, 1.0]")
    if config.width_group_discovery_cache_mode not in DISCOVERY_CACHE_MODES:
        raise ValueError(f"width_group_discovery_cache_mode must be one of {', '.join(DISCOVERY_CACHE_MODES)}")
    for source in config.width_group_discovery_order:
        normalized = str(source).strip().lower()
        if normalized == "gpu":
            normalized = "cuda"
        if normalized not in DISCOVERY_SOURCES:
            raise ValueError(f"width_group_discovery_order entries must be one of {', '.join(DISCOVERY_SOURCES)}")
    if config.mlflow_logging_mode not in MLFLOW_LOGGING_MODES:
        raise ValueError(f"mlflow_logging_mode must be one of {', '.join(MLFLOW_LOGGING_MODES)}")


def _group_map_report_payload(group_map: QwenWidthPruningGroupMap | None) -> Mapping[str, object] | None:
    if group_map is None:
        return None
    return {
        "schema_version": group_map.discovery_version,
        "artifact_hash": group_map.artifact_hash,
        "group_count": len(group_map.groups),
        "layers": list(group_map.layers),
        "width_targets": list(group_map.width_targets),
        "artifact_path": "qwen-width-pruning-group-map.json",
    }


def _perplexity(loss: float) -> float:
    return math.exp(min(loss, 20.0))


def _failure_report(
    config: QwenQualitySearchConfig,
    start: float,
    device: str,
    failure_modes: tuple[str, ...],
) -> QwenQualitySearchReport:
    report = QwenQualitySearchReport(
        run_id=config.run_id,
        model_id=config.model_id,
        device=device,
        local_files_only=config.local_files_only,
        base_heldout_loss=0.0,
        base_perplexity=0.0,
        max_loss_regression=config.max_loss_regression,
        accepted_count=0,
        rejected_count=0,
        wall_clock_seconds=round(time.monotonic() - start, 6),
        candidates=(),
        prompt_cache=_heldout_prompt_report_metadata(config),
        **_heldout_prompt_report_fields(config),
        failure_modes=failure_modes,
    )
    _write_report(config.output_dir, report)
    return report


def _write_report(output_dir: Path, report: QwenQualitySearchReport) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qwen-quality-search-report.json").write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
