import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from slm_optimizer.optimization.qwen_width_pruning import (
    QwenWidthPruningGroup,
    QwenWidthPruningGroupMap,
    discover_qwen_width_pruning_groups,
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


class TinyMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(4, 4, bias=False)
        self.up_proj = torch.nn.Linear(4, 4, bias=False)
        self.down_proj = torch.nn.Linear(4, 4, bias=False)


class TinyLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = TinyProjection()
        self.mlp = TinyMLP()


class TinyQwen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(
            num_attention_heads=2,
            num_key_value_heads=2,
            hidden_size=4,
            intermediate_size=4,
        )
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([TinyLayer(), TinyLayer()])


class QwenWidthPruningGroupDiscoveryTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
