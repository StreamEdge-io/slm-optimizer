"""Width-pruning group discovery for Qwen optimization."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DISCOVERY_VERSION = "qwen-width-pruning-groups-v1"
DISCOVERY_CACHE_SCHEMA_VERSION = "qwen-width-pruning-discovery-cache-v1"
DISCOVERY_CACHE_FORMAT_VERSION = "qwen-width-pruning-discovery-cache-format-v1"
DISCOVERY_CACHE_DEFAULT_ORDER = ("cache", "cuda", "cpu")
DISCOVERY_CACHE_MODES = ("auto", "disabled", "overwrite")
DISCOVERY_SOURCES = ("cache", "cuda", "cpu")


@dataclass(frozen=True)
class QwenWidthPruningGroup:
    """One dependency-compatible group that can be referenced by search trials."""

    group_id: str
    layer_index: int
    target: str
    kind: str
    module_names: tuple[str, ...]
    channel_indices: tuple[int, ...]
    module_channel_indices: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    score: float | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "group_id": self.group_id,
            "layer_index": self.layer_index,
            "target": self.target,
            "kind": self.kind,
            "module_names": sorted(str(name) for name in self.module_names),
            "channel_indices": sorted(int(index) for index in self.channel_indices),
            "module_channel_indices": {
                str(name): sorted(int(index) for index in indices)
                for name, indices in sorted(self.module_channel_indices.items(), key=lambda item: str(item[0]))
            },
        }
        if self.score is not None:
            payload["score"] = self.score
        return payload


@dataclass(frozen=True)
class QwenWidthPruningGroupMap:
    """Immutable width-pruning preflight artifact for one model/config."""

    model_id: str
    discovery_version: str
    width_targets: tuple[str, ...]
    layers: tuple[int, ...]
    groups: tuple[QwenWidthPruningGroup, ...]
    config: Mapping[str, object] = field(default_factory=dict)
    artifact_hash: str = ""

    def __post_init__(self) -> None:
        if not self.artifact_hash:
            object.__setattr__(self, "artifact_hash", _stable_hash(self._payload_without_hash()))

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": self.discovery_version,
            "model_id": self.model_id,
            "width_targets": list(self.width_targets),
            "layers": list(self.layers),
            "group_count": len(self.groups),
            "config": dict(self.config),
            "groups": [group.to_dict() for group in self.groups],
        }
        payload["artifact_hash"] = self.artifact_hash
        return payload

    def _payload_without_hash(self) -> dict[str, object]:
        groups = sorted((group.to_dict() for group in self.groups), key=lambda group: str(group["group_id"]))
        return {
            "schema_version": self.discovery_version,
            "model_id": self.model_id,
            "width_targets": sorted({str(target) for target in self.width_targets}),
            "layers": sorted({int(layer) for layer in self.layers}),
            "group_count": len(self.groups),
            "config": _canonical_json_value(dict(self.config)),
            "groups": [_canonical_json_value(group) for group in groups],
        }


@dataclass(frozen=True)
class QwenWidthPruningDiscoveryResult:
    """Discovery result plus cache/scoring lineage."""

    group_map: QwenWidthPruningGroupMap
    source: str
    cache_status: str
    cache_path: str | None = None
    scoring_device: str | None = None
    duration_seconds: float = 0.0

    def metadata(self) -> dict[str, object]:
        return {
            "source": self.source,
            "cache_status": self.cache_status,
            "cache_path": self.cache_path or "",
            "scoring_device": self.scoring_device or "",
            "duration_seconds": round(float(self.duration_seconds), 6),
        }


def qwen_width_group_map_from_dict(payload: Mapping[str, object]) -> QwenWidthPruningGroupMap:
    groups = tuple(
        QwenWidthPruningGroup(
            group_id=str(group["group_id"]),
            layer_index=int(group["layer_index"]),
            target=str(group["target"]),
            kind=str(group["kind"]),
            module_names=tuple(sorted(str(name) for name in group["module_names"])),
            channel_indices=tuple(sorted(int(index) for index in group["channel_indices"])),
            module_channel_indices={
                str(name): tuple(sorted(int(index) for index in indices))
                for name, indices in sorted(
                    dict(group.get("module_channel_indices", {})).items(), key=lambda item: str(item[0])
                )
            },
            score=float(group["score"]) if "score" in group else None,
        )
        for group in payload.get("groups", ())
    )
    return QwenWidthPruningGroupMap(
        model_id=str(payload["model_id"]),
        discovery_version=str(payload.get("schema_version", DISCOVERY_VERSION)),
        width_targets=tuple(sorted({str(target) for target in payload["width_targets"]})),
        layers=tuple(sorted({int(index) for index in payload["layers"]})),
        groups=groups,
        config=dict(payload.get("config", {})),
        artifact_hash=str(payload.get("artifact_hash", "")),
    )


def load_qwen_width_group_map(path: str) -> QwenWidthPruningGroupMap:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    supplied_hash = str(payload.get("artifact_hash", ""))
    group_map = qwen_width_group_map_from_dict(payload)
    validate_qwen_width_pruning_group_map(group_map)
    expected_hash = _stable_hash(group_map._payload_without_hash())
    if supplied_hash and supplied_hash != expected_hash:
        raise ValueError(
            f"width-pruning group map artifact_hash mismatch: expected {expected_hash}, found {supplied_hash}"
        )
    return group_map


def discover_qwen_width_pruning_groups(
    model: Any,
    *,
    model_id: str,
    width_targets: Sequence[str] = ("self_attn", "mlp"),
    max_workers: int | None = None,
    include_weight_magnitude: bool = False,
    score_device: str = "cpu",
) -> QwenWidthPruningGroupMap:
    """Discover dependency-compatible width-pruning groups from a loaded Qwen-like model."""

    start = time.monotonic()
    targets = tuple(str(target) for target in width_targets)
    if not targets:
        raise ValueError("width_targets cannot be empty")

    modules = dict(model.named_modules())
    layer_modules = _collect_layer_module_names(modules)
    _emit_discovery_log(
        "start",
        model_id=model_id,
        width_targets=targets,
        layer_count=len(layer_modules),
        include_weight_magnitude=include_weight_magnitude,
    )
    model_config = _model_config(model)
    discovery_config: dict[str, object] = {
        "include_weight_magnitude": include_weight_magnitude,
        "num_attention_heads": model_config.get("num_attention_heads"),
        "num_key_value_heads": model_config.get("num_key_value_heads"),
        "hidden_size": model_config.get("hidden_size"),
        "intermediate_size": model_config.get("intermediate_size"),
        "scoring_device": score_device if include_weight_magnitude else "",
    }

    jobs = [
        (layer_index, tuple(module_names), modules, targets, model_config, include_weight_magnitude, score_device)
        for layer_index, module_names in sorted(layer_modules.items())
    ]
    if max_workers == 1 or len(jobs) <= 1:
        groups_by_layer = [_discover_layer_groups(*job) for job in jobs]
    else:
        workers = max_workers or min(8, len(jobs))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            groups_by_layer = list(executor.map(lambda job: _discover_layer_groups(*job), jobs))

    groups = tuple(group for layer_groups in groups_by_layer for group in layer_groups)
    for layer_groups in groups_by_layer:
        if layer_groups:
            _emit_discovery_log(
                "layer_discovered",
                model_id=model_id,
                layer_index=layer_groups[0].layer_index,
                group_count=len(layer_groups),
            )
    group_map = QwenWidthPruningGroupMap(
        model_id=model_id,
        discovery_version=DISCOVERY_VERSION,
        width_targets=targets,
        layers=tuple(sorted(layer_modules)),
        groups=groups,
        config=discovery_config,
    )
    validate_qwen_width_pruning_group_map(group_map)
    _emit_discovery_log(
        "complete",
        model_id=model_id,
        group_count=len(group_map.groups),
        artifact_hash=group_map.artifact_hash,
        duration_seconds=round(time.monotonic() - start, 6),
    )
    return group_map


def validate_qwen_width_pruning_group_map(group_map: QwenWidthPruningGroupMap) -> None:
    """Validate global invariants for a discovered group map."""

    if not group_map.groups:
        return
    seen: set[str] = set()
    for group in group_map.groups:
        if group.group_id in seen:
            raise ValueError(f"duplicate width-pruning group_id: {group.group_id}")
        seen.add(group.group_id)
        if not group.module_names:
            raise ValueError(f"width-pruning group {group.group_id} has no modules")
        if not group.channel_indices:
            raise ValueError(f"width-pruning group {group.group_id} has no channels")
        if group.layer_index not in group_map.layers:
            raise ValueError(f"width-pruning group {group.group_id} references unknown layer {group.layer_index}")
        if group.target not in group_map.width_targets:
            raise ValueError(f"width-pruning group {group.group_id} target is not enabled")


def qwen_width_group_map_to_json(group_map: QwenWidthPruningGroupMap) -> str:
    return json.dumps(group_map.to_dict(), indent=2, sort_keys=True)


def discover_qwen_width_pruning_groups_with_cache(
    model: Any,
    *,
    model_id: str,
    width_targets: Sequence[str] = ("self_attn", "mlp"),
    max_workers: int | None = None,
    include_weight_magnitude: bool = False,
    cache_mode: str = "auto",
    discovery_order: Sequence[str] = DISCOVERY_CACHE_DEFAULT_ORDER,
    cache_dir: str | Path | None = None,
) -> QwenWidthPruningDiscoveryResult:
    """Discover width-pruning groups with persistent model-local cache support."""

    start = time.monotonic()
    normalized_cache_mode = str(cache_mode).strip().lower()
    if normalized_cache_mode not in DISCOVERY_CACHE_MODES:
        raise ValueError(f"cache_mode must be one of {', '.join(DISCOVERY_CACHE_MODES)}")
    normalized_order = _normalize_discovery_order(discovery_order, normalized_cache_mode)
    model_config = _model_config(model)
    cache_metadata = _discovery_cache_metadata(
        model,
        model_id=model_id,
        width_targets=width_targets,
        include_weight_magnitude=include_weight_magnitude,
        model_config=model_config,
    )
    resolved_cache_path = _discovery_cache_path(model_id, cache_metadata, cache_dir)

    cache_status = "disabled" if normalized_cache_mode == "disabled" else "miss"
    if normalized_cache_mode != "disabled" and normalized_cache_mode != "overwrite" and "cache" in normalized_order:
        cached = _load_cached_discovery(resolved_cache_path, cache_metadata)
        if cached is not None:
            duration = time.monotonic() - start
            _emit_discovery_log(
                "cache_hit",
                model_id=model_id,
                cache_path=str(resolved_cache_path),
                artifact_hash=cached.artifact_hash,
                duration_seconds=round(duration, 6),
            )
            return QwenWidthPruningDiscoveryResult(
                group_map=cached,
                source="cache",
                cache_status="hit",
                cache_path=str(resolved_cache_path),
                scoring_device=str(cached.config.get("scoring_device", "")),
                duration_seconds=duration,
            )
        cache_status = "stale_or_missing" if resolved_cache_path.exists() else "miss"
    elif normalized_cache_mode == "overwrite":
        cache_status = "overwrite"

    last_error: Exception | None = None
    for source in normalized_order:
        if source == "cache":
            continue
        try:
            group_map = discover_qwen_width_pruning_groups(
                model,
                model_id=model_id,
                width_targets=width_targets,
                max_workers=max_workers if source != "cuda" else 1,
                include_weight_magnitude=include_weight_magnitude,
                score_device=source,
            )
        except Exception as exc:
            last_error = exc
            _emit_discovery_log(
                "compute_failed",
                model_id=model_id,
                source=source,
                error=str(exc),
            )
            continue
        group_map = _with_cache_metadata(group_map, cache_metadata, source)
        if normalized_cache_mode != "disabled":
            _write_cached_discovery(resolved_cache_path, group_map)
            cache_status = "written" if normalized_cache_mode != "overwrite" else "overwritten"
        duration = time.monotonic() - start
        _emit_discovery_log(
            "cache_complete",
            model_id=model_id,
            source=source,
            cache_status=cache_status,
            cache_path=str(resolved_cache_path) if normalized_cache_mode != "disabled" else "",
            artifact_hash=group_map.artifact_hash,
            duration_seconds=round(duration, 6),
        )
        return QwenWidthPruningDiscoveryResult(
            group_map=group_map,
            source=source,
            cache_status=cache_status,
            cache_path=str(resolved_cache_path) if normalized_cache_mode != "disabled" else None,
            scoring_device=source if include_weight_magnitude else "",
            duration_seconds=duration,
        )

    if last_error is not None:
        raise RuntimeError("width-pruning discovery failed for all configured compute sources") from last_error
    raise ValueError("width-pruning discovery order contains no compute source")


def _collect_layer_module_names(modules: Mapping[str, Any]) -> dict[int, list[str]]:
    layer_pattern = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    layer_modules: dict[int, list[str]] = {}
    for name in modules:
        match = layer_pattern.search(name)
        if match:
            layer_modules.setdefault(int(match.group(1)), []).append(name)
    return layer_modules


def _discover_layer_groups(
    layer_index: int,
    module_names: tuple[str, ...],
    modules: Mapping[str, Any],
    width_targets: tuple[str, ...],
    model_config: Mapping[str, int | None],
    include_weight_magnitude: bool,
    score_device: str,
) -> tuple[QwenWidthPruningGroup, ...]:
    groups: list[QwenWidthPruningGroup] = []
    if "self_attn" in width_targets:
        groups.extend(
            _attention_groups(layer_index, module_names, modules, model_config, include_weight_magnitude, score_device)
        )
    if "mlp" in width_targets:
        groups.extend(_mlp_groups(layer_index, module_names, modules, include_weight_magnitude, score_device))
    return tuple(groups)


def _attention_groups(
    layer_index: int,
    module_names: Sequence[str],
    modules: Mapping[str, Any],
    model_config: Mapping[str, int | None],
    include_weight_magnitude: bool,
    score_device: str,
) -> tuple[QwenWidthPruningGroup, ...]:
    projections = _projection_modules(module_names, modules, "self_attn", ("q_proj", "k_proj", "v_proj", "o_proj"))
    if set(projections) != {"q_proj", "k_proj", "v_proj", "o_proj"}:
        return ()

    q_out = _out_features(projections["q_proj"][1])
    k_out = _out_features(projections["k_proj"][1])
    v_out = _out_features(projections["v_proj"][1])
    o_in = _in_features(projections["o_proj"][1])
    if not q_out or not k_out or not v_out or not o_in:
        return ()
    if q_out != o_in or k_out != v_out:
        raise ValueError(f"layer {layer_index} attention projection dimensions are incompatible")

    num_heads = model_config.get("num_attention_heads")
    num_kv_heads = model_config.get("num_key_value_heads") or num_heads
    if not num_heads or q_out % int(num_heads) != 0:
        channel_indices = tuple(range(q_out))
        return (
            QwenWidthPruningGroup(
                group_id=f"layer{layer_index}.self_attn.all",
                layer_index=layer_index,
                target="self_attn",
                kind="attention_all_channels",
                module_names=tuple(name for name, _ in projections.values()),
                channel_indices=channel_indices,
                score=_group_score(
                    (module for _, module in projections.values()),
                    channel_indices,
                    include_weight_magnitude,
                    score_device,
                ),
            ),
        )

    head_dim = q_out // int(num_heads)
    if k_out % int(num_kv_heads) != 0 or k_out // int(num_kv_heads) != head_dim:
        raise ValueError(f"layer {layer_index} attention head dimensions are incompatible")

    groups: list[QwenWidthPruningGroup] = []
    q_name, q_module = projections["q_proj"]
    k_name, k_module = projections["k_proj"]
    v_name, v_module = projections["v_proj"]
    o_name, o_module = projections["o_proj"]
    kv_groups_per_head = max(1, int(num_heads) // int(num_kv_heads))
    q_scores = _module_channel_scores(q_module, q_out, include_weight_magnitude, score_device)
    k_scores = _module_channel_scores(k_module, k_out, include_weight_magnitude, score_device)
    v_scores = _module_channel_scores(v_module, v_out, include_weight_magnitude, score_device)
    o_scores = _module_channel_scores(o_module, o_in, include_weight_magnitude, score_device)
    for head_index in range(int(num_heads)):
        start = head_index * head_dim
        indices = tuple(range(start, start + head_dim))
        kv_head_index = min(int(num_kv_heads) - 1, head_index // kv_groups_per_head)
        kv_start = kv_head_index * head_dim
        kv_indices = tuple(range(kv_start, kv_start + head_dim))
        module_channel_indices = {
            q_name: indices,
            k_name: kv_indices,
            v_name: kv_indices,
            o_name: indices,
        }
        groups.append(
            QwenWidthPruningGroup(
                group_id=f"layer{layer_index}.self_attn.head{head_index}",
                layer_index=layer_index,
                target="self_attn",
                kind="attention_head",
                module_names=tuple(name for name, _ in projections.values()),
                channel_indices=indices,
                module_channel_indices=module_channel_indices,
                score=_mean_module_scores(
                    (q_scores, indices),
                    (k_scores, kv_indices),
                    (v_scores, kv_indices),
                    (o_scores, indices),
                ),
            )
        )
    return tuple(groups)


def _mlp_groups(
    layer_index: int,
    module_names: Sequence[str],
    modules: Mapping[str, Any],
    include_weight_magnitude: bool,
    score_device: str,
) -> tuple[QwenWidthPruningGroup, ...]:
    projections = _projection_modules(module_names, modules, "mlp", ("gate_proj", "up_proj", "down_proj"))
    if set(projections) != {"gate_proj", "up_proj", "down_proj"}:
        return ()

    gate_out = _out_features(projections["gate_proj"][1])
    up_out = _out_features(projections["up_proj"][1])
    down_in = _in_features(projections["down_proj"][1])
    if not gate_out or not up_out or not down_in:
        return ()
    if gate_out != up_out or gate_out != down_in:
        raise ValueError(f"layer {layer_index} MLP projection dimensions are incompatible")

    modules_for_score = tuple(module for _, module in projections.values())
    group_scores = _shared_channel_scores(modules_for_score, gate_out, include_weight_magnitude, score_device)
    groups: list[QwenWidthPruningGroup] = []
    for channel_index in range(gate_out):
        groups.append(
            QwenWidthPruningGroup(
                group_id=f"layer{layer_index}.mlp.channel{channel_index}",
                layer_index=layer_index,
                target="mlp",
                kind="mlp_intermediate_channel",
                module_names=tuple(name for name, _ in projections.values()),
                channel_indices=(channel_index,),
                module_channel_indices={name: (channel_index,) for name, _ in projections.values()},
                score=group_scores[channel_index] if group_scores is not None else None,
            )
        )
    return tuple(groups)


def _projection_modules(
    module_names: Sequence[str],
    modules: Mapping[str, Any],
    parent: str,
    suffixes: Sequence[str],
) -> dict[str, tuple[str, Any]]:
    projections: dict[str, tuple[str, Any]] = {}
    for name in sorted(module_names):
        for suffix in suffixes:
            if name.endswith(f".{parent}.{suffix}"):
                projections[suffix] = (name, modules[name])
    return projections


def _in_features(module: Any) -> int:
    return int(getattr(module, "in_features", 0) or 0)


def _out_features(module: Any) -> int:
    return int(getattr(module, "out_features", 0) or 0)


def _model_config(model: Any) -> dict[str, int | None]:
    config = getattr(model, "config", None)
    return {
        "num_attention_heads": _int_or_none(getattr(config, "num_attention_heads", None)),
        "num_key_value_heads": _int_or_none(getattr(config, "num_key_value_heads", None)),
        "hidden_size": _int_or_none(getattr(config, "hidden_size", None)),
        "intermediate_size": _int_or_none(getattr(config, "intermediate_size", None)),
    }


def _int_or_none(value: Any) -> int | None:
    return int(value) if value is not None else None


def _group_score(
    modules: Sequence[Any],
    channel_indices: Sequence[int],
    enabled: bool,
    score_device: str = "cpu",
) -> float | None:
    return _group_score_by_module(((module, channel_indices) for module in modules), enabled, score_device)


def _group_score_by_module(
    module_indices: Iterable[tuple[Any, Sequence[int]]],
    enabled: bool,
    score_device: str = "cpu",
) -> float | None:
    if not enabled:
        return None
    values: list[float] = []
    for module, channel_indices in module_indices:
        channel_scores = _module_channel_scores(module, max(channel_indices) + 1, enabled, score_device)
        mean_score = _mean_channel_score(channel_scores, channel_indices)
        if mean_score is not None:
            values.append(mean_score)
    return round(sum(values) / len(values), 8) if values else None


def _shared_channel_scores(
    modules: Sequence[Any],
    channel_count: int,
    enabled: bool,
    score_device: str,
) -> tuple[float | None, ...] | None:
    if not enabled:
        return None
    module_scores = [_module_channel_scores(module, channel_count, enabled, score_device) for module in modules]
    scores: list[float | None] = []
    for index in range(channel_count):
        values = [
            float(scores_by_channel[index])
            for scores_by_channel in module_scores
            if scores_by_channel[index] is not None
        ]
        scores.append(round(sum(values) / len(values), 8) if values else None)
    return tuple(scores)


def _module_channel_scores(
    module: Any,
    channel_count: int,
    enabled: bool,
    score_device: str,
) -> tuple[float | None, ...]:
    if not enabled:
        return tuple(None for _ in range(channel_count))
    weight = getattr(module, "weight", None)
    if weight is None:
        return tuple(None for _ in range(channel_count))
    magnitudes = weight.detach()
    device = _normalize_score_device(score_device)
    if device == "cuda":
        _require_cuda_available()
        magnitudes = magnitudes.to("cuda")
    else:
        magnitudes = magnitudes.to("cpu")
    magnitudes = magnitudes.abs()
    if magnitudes.ndim < 1:
        return tuple(None for _ in range(channel_count))
    row_means = magnitudes.reshape(magnitudes.shape[0], -1).mean(dim=1)
    col_means = None
    if magnitudes.ndim >= 2:
        col_means = magnitudes.reshape(magnitudes.shape[0], magnitudes.shape[1], -1).mean(dim=(0, 2))
    scores: list[float | None] = []
    for index in range(channel_count):
        value = None
        if 0 <= index < int(row_means.shape[0]):
            value = row_means[index]
        elif col_means is not None and 0 <= index < int(col_means.shape[0]):
            value = col_means[index]
        scores.append(float(value.detach().cpu().item()) if value is not None else None)
    return tuple(scores)


def _mean_module_scores(*module_indices: tuple[Sequence[float | None], Sequence[int]]) -> float | None:
    values = [
        mean_score
        for scores, channel_indices in module_indices
        if (mean_score := _mean_channel_score(scores, channel_indices)) is not None
    ]
    return round(sum(values) / len(values), 8) if values else None


def _mean_channel_score(scores: Sequence[float | None], channel_indices: Sequence[int]) -> float | None:
    values = [
        float(scores[index])
        for index in channel_indices
        if 0 <= index < len(scores) and scores[index] is not None
    ]
    return sum(values) / len(values) if values else None


def _normalize_score_device(score_device: str) -> str:
    device = str(score_device or "cpu").strip().lower()
    if device == "gpu":
        device = "cuda"
    if device not in ("cuda", "cpu"):
        raise ValueError("score_device must be cuda or cpu")
    return device


def _require_cuda_available() -> None:
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover - runtime dependency guard
        raise RuntimeError("CUDA width-group scoring requires torch") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA width-group scoring requested but torch.cuda.is_available() is false")


def _normalize_discovery_order(discovery_order: Sequence[str], cache_mode: str) -> tuple[str, ...]:
    order: list[str] = []
    for raw_source in discovery_order:
        source = str(raw_source).strip().lower()
        if not source:
            continue
        if source == "gpu":
            source = "cuda"
        if source not in DISCOVERY_SOURCES:
            raise ValueError(f"discovery_order entries must be one of {', '.join(DISCOVERY_SOURCES)}")
        if source == "cache" and cache_mode == "disabled":
            continue
        if source not in order:
            order.append(source)
    if cache_mode == "overwrite":
        order = [source for source in order if source != "cache"]
    if not order:
        order.append("cpu")
    if not any(source in ("cuda", "cpu") for source in order):
        order.append("cpu")
    return tuple(order)


def _discovery_cache_metadata(
    model: Any,
    *,
    model_id: str,
    width_targets: Sequence[str],
    include_weight_magnitude: bool,
    model_config: Mapping[str, int | None],
) -> dict[str, object]:
    config = getattr(model, "config", None)
    return {
        "schema_version": DISCOVERY_CACHE_SCHEMA_VERSION,
        "format_version": DISCOVERY_CACHE_FORMAT_VERSION,
        "discovery_version": DISCOVERY_VERSION,
        "model_id": str(model_id),
        "resolved_revision": str(getattr(config, "_commit_hash", "") or ""),
        "width_targets": sorted(str(target) for target in width_targets),
        "include_weight_magnitude": bool(include_weight_magnitude),
        "score_strategy": "weight_magnitude" if include_weight_magnitude else "none",
        "model_config": {
            "num_attention_heads": model_config.get("num_attention_heads"),
            "num_key_value_heads": model_config.get("num_key_value_heads"),
            "hidden_size": model_config.get("hidden_size"),
            "intermediate_size": model_config.get("intermediate_size"),
        },
    }


def _with_cache_metadata(
    group_map: QwenWidthPruningGroupMap,
    cache_metadata: Mapping[str, object],
    source: str,
) -> QwenWidthPruningGroupMap:
    config = dict(group_map.config)
    config["discovery_cache"] = dict(cache_metadata)
    config["discovery_source"] = source
    config["scoring_device"] = source if config.get("include_weight_magnitude") else ""
    return QwenWidthPruningGroupMap(
        model_id=group_map.model_id,
        discovery_version=group_map.discovery_version,
        width_targets=group_map.width_targets,
        layers=group_map.layers,
        groups=group_map.groups,
        config=config,
    )


def _discovery_cache_path(
    model_id: str,
    cache_metadata: Mapping[str, object],
    cache_dir: str | Path | None,
) -> Path:
    base = Path(cache_dir) if cache_dir else _default_discovery_cache_dir(model_id)
    cache_key = _stable_hash(cache_metadata)
    return base / f"qwen-width-pruning-group-map.{cache_key}.json"


def _default_discovery_cache_dir(model_id: str) -> Path:
    model_path = Path(str(model_id)).expanduser()
    if model_path.exists():
        return model_path / "slm-optimizer" / "width-discovery"
    hub_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        hub_root = Path(hub_cache).expanduser()
    else:
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
        hub_root = hf_home / "hub"
    model_cache_name = "models--" + str(model_id).replace("/", "--")
    return hub_root / model_cache_name / "slm-optimizer" / "width-discovery"


def _load_cached_discovery(path: Path, cache_metadata: Mapping[str, object]) -> QwenWidthPruningGroupMap | None:
    if not path.exists():
        return None
    try:
        group_map = load_qwen_width_group_map(str(path))
    except Exception as exc:
        _emit_discovery_log("cache_invalid", cache_path=str(path), error=str(exc))
        return None
    cached_metadata = dict(group_map.config.get("discovery_cache", {}) or {})
    if _canonical_json_value(cached_metadata) != _canonical_json_value(dict(cache_metadata)):
        _emit_discovery_log("cache_stale", cache_path=str(path))
        return None
    return group_map


def _write_cached_discovery(path: Path, group_map: QwenWidthPruningGroupMap) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.parent / ".width-discovery.lock"
    with open(lock_path, "a", encoding="utf-8") as lock_handle:
        _lock_file(lock_handle)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            tmp_path.write_text(qwen_width_group_map_to_json(group_map), encoding="utf-8")
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
            _unlock_file(lock_handle)


def _lock_file(handle: Any) -> None:
    try:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    except (ImportError, OSError):  # pragma: no cover - platform fallback
        return


def _unlock_file(handle: Any) -> None:
    try:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except (ImportError, OSError):  # pragma: no cover - platform fallback
        return


def _stable_hash(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _canonical_json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical_json_value(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, tuple):
        return [_canonical_json_value(item) for item in value]
    if isinstance(value, list):
        return [_canonical_json_value(item) for item in value]
    return value


def _emit_discovery_log(state: str, **fields: object) -> None:
    payload = {
        "event": "qwen_width_pruning_discovery",
        "stage": "width_group_discovery",
        "state": state,
        **fields,
    }
    print(json.dumps(payload, sort_keys=True), file=sys.stderr, flush=True)
