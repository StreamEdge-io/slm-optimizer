import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from slm_optimizer.optimization.qwen_width_pruning import (
    QwenWidthPruningGroup,
    QwenWidthPruningGroupMap,
    _default_discovery_cache_dir,
    discover_qwen_width_pruning_groups,
    discover_qwen_width_pruning_groups_with_cache,
    load_qwen_width_group_map,
    qwen_width_group_map_to_json,
    validate_qwen_width_pruning_group_map,
)


class TinyProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4, bias=False)
        self.k_proj = torch.nn.Linear(4, 4, bias=False)
        self.v_proj = torch.nn.Linear(4, 4, bias=False)
        self.o_proj = torch.nn.Linear(4, 4, bias=False)


class TinyGQAProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4, bias=False)
        self.k_proj = torch.nn.Linear(4, 2, bias=False)
        self.v_proj = torch.nn.Linear(4, 2, bias=False)
        self.o_proj = torch.nn.Linear(4, 4, bias=False)


class TinyMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(4, 4, bias=False)
        self.up_proj = torch.nn.Linear(4, 4, bias=False)
        self.down_proj = torch.nn.Linear(4, 4, bias=False)


class TinyLayer(torch.nn.Module):
    def __init__(self, projection_cls=TinyProjection):
        super().__init__()
        self.self_attn = projection_cls()
        self.mlp = TinyMLP()


class TinyQwen(torch.nn.Module):
    def __init__(self, *, projection_cls=TinyProjection, num_attention_heads=2, num_key_value_heads=2):
        super().__init__()
        self.config = types.SimpleNamespace(
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            hidden_size=4,
            intermediate_size=4,
        )
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([TinyLayer(projection_cls), TinyLayer(projection_cls)])


class QwenWidthPruningGroupDiscoveryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1347)

    def test_discovers_attention_and_mlp_groups_with_stable_ids(self):
        group_map = discover_qwen_width_pruning_groups(
            TinyQwen(),
            model_id="tiny-qwen",
            width_targets=("self_attn", "mlp"),
            max_workers=2,
            include_weight_magnitude=True,
        )

        group_ids = [group.group_id for group in group_map.groups]
        self.assertEqual(group_map.layers, (0, 1))
        self.assertIn("layer0.self_attn.head0", group_ids)
        self.assertIn("layer0.self_attn.head1", group_ids)
        self.assertIn("layer0.mlp.channel0", group_ids)
        self.assertEqual(len(group_map.groups), 12)
        self.assertTrue(group_map.artifact_hash)
        self.assertTrue(all(group.score is not None for group in group_map.groups))

        repeated = discover_qwen_width_pruning_groups(TinyQwen(), model_id="tiny-qwen", max_workers=1)
        self.assertEqual(
            [group.group_id for group in repeated.groups],
            [group.group_id for group in discover_qwen_width_pruning_groups(TinyQwen(), model_id="tiny-qwen").groups],
        )

    def test_validation_rejects_duplicate_group_ids(self):
        group = QwenWidthPruningGroup(
            group_id="duplicate",
            layer_index=0,
            target="mlp",
            kind="mlp_intermediate_channel",
            module_names=("model.layers.0.mlp.gate_proj",),
            channel_indices=(0,),
        )
        group_map = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version="test",
            width_targets=("mlp",),
            layers=(0,),
            groups=(group, group),
        )

        with self.assertRaisesRegex(ValueError, "duplicate width-pruning group_id"):
            validate_qwen_width_pruning_group_map(group_map)

    def test_group_map_round_trips_as_a_search_space_artifact(self):
        group_map = discover_qwen_width_pruning_groups(TinyQwen(), model_id="tiny-qwen")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "group-map.json"
            path.write_text(qwen_width_group_map_to_json(group_map), encoding="utf-8")
            loaded = load_qwen_width_group_map(str(path))

        self.assertEqual(loaded.artifact_hash, group_map.artifact_hash)
        self.assertEqual([group.group_id for group in loaded.groups], [group.group_id for group in group_map.groups])

    def test_group_map_hash_is_stable_across_semantically_equivalent_ordering(self):
        group_a = QwenWidthPruningGroup(
            group_id="layer0.mlp.channel0",
            layer_index=0,
            target="mlp",
            kind="mlp_intermediate_channel",
            module_names=("model.layers.0.mlp.up_proj", "model.layers.0.mlp.gate_proj"),
            channel_indices=(2, 0),
            module_channel_indices={
                "model.layers.0.mlp.up_proj": (2, 0),
                "model.layers.0.mlp.gate_proj": (2, 0),
            },
            score=0.25,
        )
        group_b = QwenWidthPruningGroup(
            group_id="layer0.self_attn.head0",
            layer_index=0,
            target="self_attn",
            kind="attention_head",
            module_names=("model.layers.0.self_attn.o_proj", "model.layers.0.self_attn.q_proj"),
            channel_indices=(1, 0),
            module_channel_indices={
                "model.layers.0.self_attn.q_proj": (1, 0),
                "model.layers.0.self_attn.o_proj": (1, 0),
            },
        )

        first = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version="test",
            width_targets=("mlp", "self_attn"),
            layers=(1, 0),
            groups=(group_a, group_b),
            config={"b": {"y": 2, "x": 1}, "a": [3, {"d": 4, "c": 5}]},
        )
        second = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version="test",
            width_targets=("self_attn", "mlp"),
            layers=(0, 1),
            groups=(group_b, group_a),
            config={"a": [3, {"c": 5, "d": 4}], "b": {"x": 1, "y": 2}},
        )

        self.assertEqual(second.artifact_hash, first.artifact_hash)

    def test_group_map_hash_changes_when_group_content_changes(self):
        base_group = QwenWidthPruningGroup(
            group_id="layer0.mlp.channel0",
            layer_index=0,
            target="mlp",
            kind="mlp_intermediate_channel",
            module_names=("model.layers.0.mlp.up_proj",),
            channel_indices=(0,),
        )
        changed_group = QwenWidthPruningGroup(
            group_id="layer0.mlp.channel0",
            layer_index=0,
            target="mlp",
            kind="mlp_intermediate_channel",
            module_names=("model.layers.0.mlp.up_proj",),
            channel_indices=(1,),
        )

        base = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version="test",
            width_targets=("mlp",),
            layers=(0,),
            groups=(base_group,),
        )
        changed = QwenWidthPruningGroupMap(
            model_id="tiny-qwen",
            discovery_version="test",
            width_targets=("mlp",),
            layers=(0,),
            groups=(changed_group,),
        )

        self.assertNotEqual(changed.artifact_hash, base.artifact_hash)

    def test_load_rejects_group_map_with_stale_artifact_hash(self):
        group_map = discover_qwen_width_pruning_groups(TinyQwen(), model_id="tiny-qwen")
        payload = group_map.to_dict()
        payload["groups"][0]["channel_indices"] = [99]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stale-group-map.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "artifact_hash mismatch"):
                load_qwen_width_group_map(str(path))

    def test_attention_groups_map_q_heads_to_shared_kv_heads(self):
        group_map = discover_qwen_width_pruning_groups(
            TinyQwen(projection_cls=TinyGQAProjection, num_attention_heads=2, num_key_value_heads=1),
            model_id="tiny-gqa-qwen",
            width_targets=("self_attn",),
            max_workers=1,
        )

        head1 = next(group for group in group_map.groups if group.group_id == "layer0.self_attn.head1")

        self.assertEqual(head1.channel_indices, (2, 3))
        self.assertEqual(head1.module_channel_indices["model.layers.0.self_attn.q_proj"], (2, 3))
        self.assertEqual(head1.module_channel_indices["model.layers.0.self_attn.o_proj"], (2, 3))
        self.assertEqual(head1.module_channel_indices["model.layers.0.self_attn.k_proj"], (0, 1))
        self.assertEqual(head1.module_channel_indices["model.layers.0.self_attn.v_proj"], (0, 1))

    def test_weight_magnitude_scores_match_scalar_reference(self):
        model = TinyQwen()
        group_map = discover_qwen_width_pruning_groups(
            model,
            model_id="tiny-qwen",
            width_targets=("mlp",),
            max_workers=1,
            include_weight_magnitude=True,
        )

        group = next(group for group in group_map.groups if group.group_id == "layer0.mlp.channel2")
        modules = (
            model.model.layers[0].mlp.gate_proj,
            model.model.layers[0].mlp.up_proj,
            model.model.layers[0].mlp.down_proj,
        )
        expected = _scalar_group_score(modules, (2,))

        self.assertEqual(group.score, expected)

    def test_discovery_cache_writes_and_reuses_model_local_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            first = discover_qwen_width_pruning_groups_with_cache(
                TinyQwen(),
                model_id="tiny-qwen",
                width_targets=("mlp",),
                max_workers=1,
                include_weight_magnitude=True,
                cache_mode="auto",
                discovery_order=("cache", "cpu"),
                cache_dir=cache_dir,
            )
            second = discover_qwen_width_pruning_groups_with_cache(
                TinyQwen(),
                model_id="tiny-qwen",
                width_targets=("mlp",),
                max_workers=1,
                include_weight_magnitude=True,
                cache_mode="auto",
                discovery_order=("cache", "cpu"),
                cache_dir=cache_dir,
            )

            self.assertEqual(first.source, "cpu")
            self.assertEqual(first.cache_status, "written")
            self.assertEqual(second.source, "cache")
            self.assertEqual(second.cache_status, "hit")
            self.assertEqual(second.group_map.artifact_hash, first.group_map.artifact_hash)
            self.assertEqual(len(list(cache_dir.glob("qwen-width-pruning-group-map.*.json"))), 1)

    def test_discovery_cache_disabled_and_overwrite_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            disabled = discover_qwen_width_pruning_groups_with_cache(
                TinyQwen(),
                model_id="tiny-qwen",
                width_targets=("mlp",),
                max_workers=1,
                include_weight_magnitude=True,
                cache_mode="disabled",
                discovery_order=("cache", "cpu"),
                cache_dir=cache_dir,
            )
            self.assertEqual(disabled.cache_status, "disabled")
            self.assertEqual(disabled.cache_path, None)
            self.assertFalse(cache_dir.exists())

            written = discover_qwen_width_pruning_groups_with_cache(
                TinyQwen(),
                model_id="tiny-qwen",
                width_targets=("mlp",),
                max_workers=1,
                include_weight_magnitude=True,
                cache_mode="auto",
                discovery_order=("cache", "cpu"),
                cache_dir=cache_dir,
            )
            overwritten = discover_qwen_width_pruning_groups_with_cache(
                TinyQwen(),
                model_id="tiny-qwen",
                width_targets=("mlp",),
                max_workers=1,
                include_weight_magnitude=True,
                cache_mode="overwrite",
                discovery_order=("cache", "cpu"),
                cache_dir=cache_dir,
            )

            self.assertEqual(written.cache_status, "written")
            self.assertEqual(overwritten.cache_status, "overwritten")
            self.assertEqual(overwritten.source, "cpu")

    def test_discovery_cache_invalidates_when_targets_change(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            mlp = discover_qwen_width_pruning_groups_with_cache(
                TinyQwen(),
                model_id="tiny-qwen",
                width_targets=("mlp",),
                max_workers=1,
                cache_mode="auto",
                discovery_order=("cache", "cpu"),
                cache_dir=cache_dir,
            )
            attention = discover_qwen_width_pruning_groups_with_cache(
                TinyQwen(),
                model_id="tiny-qwen",
                width_targets=("self_attn",),
                max_workers=1,
                cache_mode="auto",
                discovery_order=("cache", "cpu"),
                cache_dir=cache_dir,
            )

            self.assertEqual(mlp.source, "cpu")
            self.assertEqual(attention.source, "cpu")
            self.assertNotEqual(mlp.cache_path, attention.cache_path)
            self.assertEqual(len(list(cache_dir.glob("qwen-width-pruning-group-map.*.json"))), 2)

    def test_default_discovery_cache_dir_prefers_standard_hf_hub_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {
                "HF_HUB_CACHE": str(root / "standard-hub-cache"),
                "HUGGINGFACE_HUB_CACHE": str(root / "deprecated-hub-cache"),
                "HF_HOME": str(root / "hf-home"),
            }
            with mock.patch.dict("os.environ", env, clear=False):
                cache_dir = _default_discovery_cache_dir("Qwen/Qwen2-1.5B")

            self.assertEqual(
                cache_dir,
                root / "standard-hub-cache" / "models--Qwen--Qwen2-1.5B" / "slm-optimizer" / "width-discovery",
            )

def _scalar_group_score(modules, channel_indices):
    values = []
    for module in modules:
        magnitudes = module.weight.detach().abs()
        max_requested = max(channel_indices)
        axis = 0
        if max_requested >= magnitudes.shape[0] and magnitudes.ndim >= 2 and max_requested < magnitudes.shape[1]:
            axis = 1
        max_index = magnitudes.shape[axis] - 1
        safe_indices = [index for index in channel_indices if 0 <= index <= max_index]
        if safe_indices:
            selected = magnitudes[safe_indices] if axis == 0 else magnitudes[:, safe_indices]
            values.append(float(selected.mean().cpu().item()))
    return round(sum(values) / len(values), 8)


if __name__ == "__main__":
    unittest.main()
