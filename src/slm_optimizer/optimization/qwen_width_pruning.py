"""Width-pruning group discovery for Qwen optimization."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


DISCOVERY_VERSION = "qwen-width-pruning-groups-v1"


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
    }

    jobs = [
        (layer_index, tuple(module_names), modules, targets, model_config, include_weight_magnitude)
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
) -> tuple[QwenWidthPruningGroup, ...]:
    groups: list[QwenWidthPruningGroup] = []
    if "self_attn" in width_targets:
        groups.extend(_attention_groups(layer_index, module_names, modules, model_config, include_weight_magnitude))
    if "mlp" in width_targets:
        groups.extend(_mlp_groups(layer_index, module_names, modules, include_weight_magnitude))
    return tuple(groups)


def _attention_groups(
    layer_index: int,
    module_names: Sequence[str],
    modules: Mapping[str, Any],
    model_config: Mapping[str, int | None],
    include_weight_magnitude: bool,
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
                score=_group_score((module for _, module in projections.values()), channel_indices, include_weight_magnitude),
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
                score=_group_score_by_module(
                    ((q_module, indices), (k_module, kv_indices), (v_module, kv_indices), (o_module, indices)),
                    include_weight_magnitude,
                ),
            )
        )
    return tuple(groups)


def _mlp_groups(
    layer_index: int,
    module_names: Sequence[str],
    modules: Mapping[str, Any],
    include_weight_magnitude: bool,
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
                score=_group_score(modules_for_score, (channel_index,), include_weight_magnitude),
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


def _group_score(modules: Sequence[Any], channel_indices: Sequence[int], enabled: bool) -> float | None:
    return _group_score_by_module(((module, channel_indices) for module in modules), enabled)


def _group_score_by_module(module_indices: Iterable[tuple[Any, Sequence[int]]], enabled: bool) -> float | None:
    if not enabled:
        return None
    values: list[float] = []
    for module, channel_indices in module_indices:
        weight = getattr(module, "weight", None)
        if weight is None:
            continue
        try:
            magnitudes = weight.detach().abs()
            if magnitudes.ndim >= 1:
                max_requested = max(channel_indices)
                axis = 0
                if max_requested >= magnitudes.shape[0] and magnitudes.ndim >= 2 and max_requested < magnitudes.shape[1]:
                    axis = 1
                max_index = magnitudes.shape[axis] - 1
                safe_indices = [index for index in channel_indices if 0 <= index <= max_index]
                if safe_indices:
                    selected = magnitudes[safe_indices] if axis == 0 else magnitudes[:, safe_indices]
                    values.append(float(selected.mean().cpu().item()))
        except Exception:
            continue
    return round(sum(values) / len(values), 8) if values else None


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
