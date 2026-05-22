import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from slm_optimizer.optimization.qwen_quality_search import QwenPruningMaskSpec, apply_qwen_pruning_masks


class TinyProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4, bias=False)
        self.k_proj = torch.nn.Linear(4, 4, bias=False)
        self.v_proj = torch.nn.Linear(4, 4, bias=False)
        self.o_proj = torch.nn.Linear(4, 4, bias=False)

    def forward(self, hidden_states):
        return self.o_proj(self.q_proj(hidden_states) + self.k_proj(hidden_states) + self.v_proj(hidden_states))


class TinyMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(4, 4, bias=False)
        self.up_proj = torch.nn.Linear(4, 4, bias=False)
        self.down_proj = torch.nn.Linear(4, 4, bias=False)

    def forward(self, hidden_states):
        return self.down_proj(self.gate_proj(hidden_states) + self.up_proj(hidden_states))


class TinyLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = TinyProjection()
        self.mlp = TinyMLP()

    def forward(self, hidden_states):
        return self.mlp(self.self_attn(hidden_states))


class TinyQwen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([TinyLayer(), TinyLayer()])
        self.config = types.SimpleNamespace(hidden_size=4, num_attention_heads=2)

    def forward(self):
        hidden_states = torch.ones(1, 1, 4)
        for layer in self.model.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class QwenSeededWidthMaskTests(unittest.TestCase):
    def test_seeded_random_width_selection_is_reproducible(self):
        spec = QwenPruningMaskSpec(
            candidate_id="seeded",
            width_keep_ratio=0.5,
            width_targets=("self_attn",),
            width_mask_seed=1234,
        )

        with apply_qwen_pruning_masks(torch, TinyQwen(), spec, device="cpu") as first:
            first_metadata = first.width_mask_metadata
        with apply_qwen_pruning_masks(torch, TinyQwen(), spec, device="cpu") as second:
            second_metadata = second.width_mask_metadata

        self.assertEqual(first_metadata, second_metadata)

    def test_different_width_seeds_can_select_different_masks(self):
        base = {
            "candidate_id": "seeded",
            "width_keep_ratio": 0.5,
            "width_targets": ("self_attn",),
        }

        with apply_qwen_pruning_masks(torch, TinyQwen(), QwenPruningMaskSpec(**base, width_mask_seed=1), device="cpu") as first:
            first_indices = first.width_mask_metadata["groups"][0]["selected_indices"]
        with apply_qwen_pruning_masks(torch, TinyQwen(), QwenPruningMaskSpec(**base, width_mask_seed=5), device="cpu") as second:
            second_indices = second.width_mask_metadata["groups"][0]["selected_indices"]

        self.assertNotEqual(first_indices, second_indices)

    def test_random_width_selection_groups_coupled_projection_shapes(self):
        model = TinyQwen()
        spec = QwenPruningMaskSpec(
            candidate_id="grouped",
            width_keep_ratio=0.5,
            width_targets=("self_attn", "mlp"),
            width_mask_seed=7,
        )

        with apply_qwen_pruning_masks(torch, model, spec, device="cpu") as masks:
            groups = masks.width_mask_metadata["groups"]
            smoke_output = model.forward()

        layer0_attention = next(group for group in groups if group["group_id"] == "layer0-self_attn-out4")
        layer0_mlp = next(group for group in groups if group["group_id"] == "layer0-mlp-out4")
        self.assertEqual(tuple(smoke_output.shape), (1, 1, 4))
        self.assertEqual(layer0_attention["keep_count"], 2)
        self.assertEqual(layer0_attention["selected_groups"], [0])
        self.assertEqual(layer0_mlp["keep_count"], 2)
        self.assertEqual(
            layer0_attention["module_names"],
            [
                "model.layers.0.self_attn.k_proj",
                "model.layers.0.self_attn.o_proj",
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.v_proj",
            ],
        )
        self.assertEqual(
            layer0_mlp["module_names"],
            [
                "model.layers.0.mlp.down_proj",
                "model.layers.0.mlp.gate_proj",
                "model.layers.0.mlp.up_proj",
            ],
        )

    def test_invalid_attention_head_recipe_is_rejected_before_evaluation(self):
        spec = QwenPruningMaskSpec(
            candidate_id="invalid-heads",
            width_keep_ratio=0.75,
            width_targets=("self_attn",),
            width_mask_seed=7,
            attention_head_dim=3,
        )

        with self.assertRaisesRegex(ValueError, "divisible by attention_head_dim"):
            apply_qwen_pruning_masks(torch, TinyQwen(), spec, device="cpu")


if __name__ == "__main__":
    unittest.main()
