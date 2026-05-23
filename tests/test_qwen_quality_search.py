import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from slm_optimizer.optimization.qwen_quality_search import (
    QwenPruningMaskSpec,
    QwenQualitySearchConfig,
    apply_qwen_pruning_masks,
    run_qwen_quality_search,
)
from slm_optimizer.optimization.qwen_width_pruning import discover_qwen_width_pruning_groups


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
    load_kwargs = {}
    load_count = 0
    last_instance = None

    def __init__(self, losses=None):
        super().__init__()
        self.forward_count = 0
        self.config = types.SimpleNamespace(
            num_attention_heads=2,
            num_key_value_heads=2,
            hidden_size=4,
            intermediate_size=4,
        )
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([TinyLayer(), TinyLayer()])
        self.losses = list(losses or [1.0])

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.load_kwargs = dict(kwargs)
        cls.load_count += 1
        cls.last_instance = cls(losses=[1.0, 1.03, 1.20])
        return cls.last_instance

    def forward(self, **kwargs):
        self.forward_count += 1
        hidden_states = torch.ones(1, 1, 4)
        for layer in self.model.layers:
            hidden_states = layer(hidden_states)
        index = min(len(self.losses) - 1, getattr(self, "_loss_index", 0))
        self._loss_index = index + 1
        return types.SimpleNamespace(loss=torch.tensor(self.losses[index]))

    def generate(self, **kwargs):
        input_ids = kwargs["input_ids"]
        batch = input_ids.shape[0]
        return torch.ones(batch, input_ids.shape[1] + 2, dtype=torch.long)


class TinyTokenizer:
    load_kwargs = {}
    load_count = 0
    padding_sides = []
    pad_token_id = 0

    def __init__(self):
        self.padding_side = "right"

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.load_kwargs = dict(kwargs)
        cls.load_count += 1
        cls.padding_sides = []
        return cls()

    def __call__(self, prompts, return_tensors=None, padding=False):
        self.__class__.padding_sides.append(self.padding_side)
        batch = len(tuple(prompts))
        return {
            "input_ids": torch.ones(batch, 4, dtype=torch.long),
            "attention_mask": torch.ones(batch, 4, dtype=torch.long),
        }


class QwenQualitySearchTests(unittest.TestCase):
    def test_pruning_masks_apply_and_restore_without_reloading_model(self):
        model = TinyQwen(losses=[1.0])
        spec = QwenPruningMaskSpec(
            candidate_id="mask-smoke",
            depth_layers=(0,),
            width_keep_ratio=0.5,
            width_targets=("self_attn", "mlp"),
        )

        with apply_qwen_pruning_masks(torch, model, spec, device="cpu") as masks:
            self.assertGreater(masks.count, 1)
            self.assertFalse(masks.restored)

        self.assertTrue(masks.restored)

    def test_quality_search_accepts_candidates_within_loss_regression_threshold(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_quality_search._require_hf_runtime",
            return_value=(torch, TinyTokenizer, TinyQwen),
        ):
            report = run_qwen_quality_search(
                QwenQualitySearchConfig(
                    run_id="quality-search",
                    output_dir=Path(directory),
                    device="cpu",
                    local_files_only=True,
                    max_loss_regression=0.05,
                    candidates=(
                        QwenPruningMaskSpec(candidate_id="accepted", width_keep_ratio=0.95),
                        QwenPruningMaskSpec(candidate_id="rejected", width_keep_ratio=0.50),
                    ),
                )
            )
            payload = json.loads((Path(directory) / "qwen-quality-search-report.json").read_text(encoding="utf-8"))
            group_map_written = (Path(directory) / "qwen-width-pruning-group-map.json").exists()

        self.assertEqual(TinyTokenizer.load_kwargs["local_files_only"], True)
        self.assertEqual(TinyQwen.load_kwargs["local_files_only"], True)
        self.assertEqual(report.base_heldout_loss, 1.0)
        self.assertEqual(report.accepted_count, 1)
        self.assertEqual(report.rejected_count, 1)
        self.assertTrue(report.candidates[0].accepted)
        self.assertFalse(report.candidates[1].accepted)
        self.assertTrue(all(candidate.masks_restored for candidate in report.candidates))
        self.assertEqual(payload["accepted_count"], 1)
        self.assertEqual(payload["candidates"][0]["width_targets"], ["self_attn", "mlp"])
        self.assertEqual(payload["width_pruning_group_map"]["group_count"], 12)
        self.assertTrue(group_map_written)
        self.assertEqual(payload["candidates"][0]["search_benchmark_iterations"], 3)
        self.assertIn("search_latency_p95_seconds", payload["candidates"][0])
        self.assertEqual(TinyTokenizer.padding_sides, ["right", "right", "left", "right", "left"])

    def test_accepted_candidate_creates_mlflow_run_when_tracking_is_configured(self):
        mlflow = mock.MagicMock()
        active_run = types.SimpleNamespace(info=types.SimpleNamespace(run_id="mlflow-candidate-1"))
        mlflow.start_run.return_value.__enter__.return_value = active_run

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_quality_search._require_hf_runtime",
            return_value=(torch, TinyTokenizer, TinyQwen),
        ), mock.patch.dict(sys.modules, {"mlflow": mlflow}):
            report = run_qwen_quality_search(
                QwenQualitySearchConfig(
                    run_id="quality-search-mlflow",
                    output_dir=Path(directory),
                    device="cpu",
                    candidates=(QwenPruningMaskSpec(candidate_id="accepted", width_keep_ratio=0.95),),
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    mlflow_experiment_name="qwen-quality-search-test",
                )
            )

        mlflow.set_tracking_uri.assert_called_once_with("http://mlflow.example:5000")
        mlflow.set_experiment.assert_called_once_with("qwen-quality-search-test")
        mlflow.start_run.assert_called_once()
        logged_metrics = mlflow.log_metrics.call_args.args[0]
        self.assertEqual(logged_metrics["quality.accepted"], 1.0)
        self.assertIn("search.latency_p95_seconds", logged_metrics)
        self.assertEqual(logged_metrics["search.benchmark_iterations"], 3.0)
        self.assertEqual(report.candidates[0].mlflow["run_id"], "mlflow-candidate-1")

    def test_caller_owned_mlflow_mode_returns_payload_without_creating_run(self):
        mlflow = mock.MagicMock()

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_quality_search._require_hf_runtime",
            return_value=(torch, TinyTokenizer, TinyQwen),
        ), mock.patch.dict(sys.modules, {"mlflow": mlflow}):
            report = run_qwen_quality_search(
                QwenQualitySearchConfig(
                    run_id="quality-search-caller-owned",
                    output_dir=Path(directory),
                    device="cpu",
                    candidates=(QwenPruningMaskSpec(candidate_id="accepted", width_keep_ratio=0.95),),
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    mlflow_logging_mode="caller-owned",
                )
            )

        mlflow.start_run.assert_not_called()
        self.assertTrue(report.candidates[0].mlflow["caller_owned"])

    def test_cuda_request_fails_before_model_load_when_cuda_unavailable(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_quality_search._require_hf_runtime",
            return_value=(torch, TinyTokenizer, TinyQwen),
        ), mock.patch.object(
            torch.cuda,
            "is_available",
            return_value=False,
        ):
            report = run_qwen_quality_search(
                QwenQualitySearchConfig(run_id="cuda-missing", output_dir=Path(directory), device="cuda")
            )

        self.assertIn("cuda_unavailable", report.failure_modes)
        self.assertEqual(report.accepted_count, 0)

    def test_pruning_masks_can_reference_preflight_group_ids(self):
        model = TinyQwen(losses=[1.0])
        group_map = discover_qwen_width_pruning_groups(model, model_id="tiny-qwen", max_workers=1)
        spec = QwenPruningMaskSpec(
            candidate_id="group-mask",
            width_keep_ratio=1.0,
            width_group_ids=("layer0.mlp.channel0",),
        )

        with apply_qwen_pruning_masks(torch, model, spec, device="cpu", width_group_map=group_map) as masks:
            self.assertEqual(masks.count, 3)

        self.assertTrue(masks.restored)

    def test_group_masks_still_honor_width_keep_ratio(self):
        model = TinyQwen(losses=[1.0])
        group_map = discover_qwen_width_pruning_groups(model, model_id="tiny-qwen", max_workers=1)
        spec = QwenPruningMaskSpec(
            candidate_id="group-mask-with-ratio",
            width_keep_ratio=0.5,
            width_targets=("self_attn", "mlp"),
            width_group_ids=("layer0.mlp.channel0",),
        )

        with apply_qwen_pruning_masks(torch, model, spec, device="cpu", width_group_map=group_map) as masks:
            self.assertEqual(masks.count, 17)

        self.assertTrue(masks.restored)


if __name__ == "__main__":
    unittest.main()
