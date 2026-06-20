import json
import os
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
    QwenResidentQualityEvaluator,
    _heldout_next_token_loss,
    _heldout_prompt_hash,
    _prepare_prompt_batch,
    apply_qwen_pruning_masks,
    load_qwen_heldout_prompts,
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
    call_count = 0
    padding_sides = []
    pad_token_id = 0

    def __init__(self):
        self.padding_side = "right"

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.load_kwargs = dict(kwargs)
        cls.load_count += 1
        cls.call_count = 0
        cls.padding_sides = []
        return cls()

    def __call__(self, prompts, return_tensors=None, padding=False):
        self.__class__.call_count += 1
        self.__class__.padding_sides.append(self.padding_side)
        batch = len(tuple(prompts))
        return {
            "input_ids": torch.ones(batch, 4, dtype=torch.long),
            "attention_mask": torch.ones(batch, 4, dtype=torch.long),
        }


class VariableLengthTokenizer:
    pad_token_id = 0

    def __call__(self, prompts, return_tensors=None, padding=False):
        lengths = [int(str(prompt).split(":")[-1]) for prompt in prompts]
        max_length = max(lengths)
        rows = []
        for length in lengths:
            rows.append([1] * length + [0] * (max_length - length))
        input_ids = torch.tensor(rows, dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": (input_ids != 0).long()}


class SequenceLossModel(torch.nn.Module):
    def __init__(self, losses):
        super().__init__()
        self.losses = list(losses)
        self.index = 0

    def forward(self, **kwargs):
        loss = self.losses[self.index]
        self.index += 1
        return types.SimpleNamespace(loss=torch.tensor(loss, dtype=torch.float32))


class RecordingLossModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.forward_lengths = []

    def forward(self, **kwargs):
        self.forward_lengths.append(int(kwargs["input_ids"].shape[-1]))
        return types.SimpleNamespace(loss=torch.tensor(3.0, dtype=torch.float32))


class QwenQualitySearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._heldout_prompt_tmp = tempfile.TemporaryDirectory()
        cls.heldout_prompt_file = Path(cls._heldout_prompt_tmp.name) / "heldout.txt"
        cls.heldout_prompt_file.write_text(
            "quality search heldout prompt 1\nquality search heldout prompt 2\nquality search heldout prompt 3\n",
            encoding="utf-8",
        )
        cls._previous_heldout_prompt_env = os.environ.get("SLM_QWEN_HELDOUT_PROMPT_FILE")
        os.environ["SLM_QWEN_HELDOUT_PROMPT_FILE"] = str(cls.heldout_prompt_file)

    @classmethod
    def tearDownClass(cls):
        if cls._previous_heldout_prompt_env is None:
            os.environ.pop("SLM_QWEN_HELDOUT_PROMPT_FILE", None)
        else:
            os.environ["SLM_QWEN_HELDOUT_PROMPT_FILE"] = cls._previous_heldout_prompt_env
        cls._heldout_prompt_tmp.cleanup()
        super().tearDownClass()

    def test_text_heldout_prompt_file_is_deduped_counted_and_hashed(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_quality_search._require_hf_runtime",
            return_value=(torch, TinyTokenizer, TinyQwen),
        ):
            prompt_file = Path(directory) / "heldout.txt"
            prompt_file.write_text("Alpha prompt\nBeta prompt\nAlpha prompt\n", encoding="utf-8")
            report = run_qwen_quality_search(
                QwenQualitySearchConfig(
                    run_id="quality-search-text-prompts",
                    output_dir=Path(directory),
                    device="cpu",
                    heldout_prompt_file=prompt_file,
                    candidates=(QwenPruningMaskSpec(candidate_id="accepted", width_keep_ratio=1.0),),
                )
            )
            payload = json.loads((Path(directory) / "qwen-quality-search-report.json").read_text(encoding="utf-8"))

        expected_hash = _heldout_prompt_hash(("Alpha prompt", "Beta prompt"))
        self.assertEqual(report.heldout_prompt_count, 2)
        self.assertEqual(report.heldout_prompt_hash, expected_hash)
        self.assertEqual(payload["heldout_prompt_count"], 2)
        self.assertEqual(payload["heldout_prompt_hash"], expected_hash)
        self.assertEqual(payload["prompt_cache"]["heldout_prompt_duplicate_count"], 1)
        self.assertEqual(payload["prompt_cache"]["heldout_prompt_file"], str(prompt_file))

    def test_json_heldout_prompt_file_is_auto_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            prompt_file = Path(directory) / "heldout.json"
            prompt_file.write_text(json.dumps({"prompts": ["Json prompt one", "Json prompt two"]}), encoding="utf-8")

            prompts, metadata = load_qwen_heldout_prompts(prompt_file)

        self.assertEqual(prompts, ("Json prompt one", "Json prompt two"))
        self.assertEqual(metadata["heldout_prompt_count"], 2)
        self.assertEqual(metadata["heldout_prompt_format"], "json")
        self.assertEqual(metadata["heldout_prompt_hash"], _heldout_prompt_hash(prompts))

    def test_missing_heldout_prompt_file_is_hard_startup_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "heldout prompt file does not exist"):
                run_qwen_quality_search(
                    QwenQualitySearchConfig(
                        output_dir=Path(directory),
                        device="cpu",
                        heldout_prompt_file=Path(directory) / "missing.txt",
                    )
                )

    def test_invalid_heldout_prompt_file_is_hard_startup_error(self):
        with tempfile.TemporaryDirectory() as directory:
            prompt_file = Path(directory) / "heldout.json"
            prompt_file.write_text(json.dumps({"prompts": ["valid", 42]}), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "heldout prompt 1 must be a string"):
                load_qwen_heldout_prompts(prompt_file)

    def test_quality_proxy_loss_is_token_weighted_across_microbatches(self):
        tokenizer = VariableLengthTokenizer()
        prompt_batch = _prepare_prompt_batch(
            torch,
            tokenizer,
            ("tokens:3", "tokens:1", "tokens:2"),
            "cpu",
            batch_size=2,
            include_labels=True,
        )
        model = SequenceLossModel([2.0, 5.0])

        loss = _heldout_next_token_loss(
            torch,
            model,
            tokenizer,
            ("tokens:3", "tokens:1", "tokens:2"),
            "cpu",
            prompt_batch=prompt_batch,
        )

        self.assertEqual(prompt_batch.batch_count, 2)
        self.assertEqual(prompt_batch.prompt_batch_size, 2)
        self.assertEqual(prompt_batch.max_prompt_tokens, 3)
        self.assertAlmostEqual(loss, ((2.0 * 2) + (5.0 * 1)) / 3)

    def test_quality_proxy_loss_skips_zero_valid_token_microbatches_before_forward(self):
        tokenizer = VariableLengthTokenizer()
        prompt_batch = _prepare_prompt_batch(
            torch,
            tokenizer,
            ("tokens:1", "tokens:3"),
            "cpu",
            batch_size=1,
            include_labels=True,
        )
        model = RecordingLossModel()

        with self.assertLogs("slm_optimizer.optimization.qwen_quality_search", level="WARNING") as logs:
            loss = _heldout_next_token_loss(
                torch,
                model,
                tokenizer,
                ("tokens:1", "tokens:3"),
                "cpu",
                prompt_batch=prompt_batch,
            )

        self.assertEqual(loss, 3.0)
        self.assertEqual(model.forward_lengths, [3])
        self.assertTrue(any("zero valid shifted label tokens" in message for message in logs.output))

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
        ), mock.patch(
            "slm_optimizer.optimization.qwen_quality_search._run_generate_benchmark",
            wraps=__import__(
                "slm_optimizer.optimization.qwen_quality_search",
                fromlist=["_run_generate_benchmark"],
            )._run_generate_benchmark,
        ) as benchmark_mock:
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
        self.assertEqual(payload["prompt_cache"]["heldout_prompts_reused"], True)
        self.assertEqual(payload["prompt_cache"]["benchmark_prompts_reused"], True)
        self.assertEqual(payload["prompt_cache"]["heldout_prompt_batch_size"], 8)
        self.assertEqual(payload["prompt_cache"]["heldout_prompt_batch_count"], 1)
        self.assertEqual(payload["prompt_cache"]["heldout_skipped_zero_token_microbatch_count"], 0)
        self.assertEqual(payload["prompt_cache"]["benchmark_prompt_batch_size"], 1)
        self.assertEqual(payload["prompt_cache"]["benchmark_prompt_batch_count"], 2)
        self.assertEqual(payload["candidates"][0]["quality_proxy_microbatch_count"], 1)
        self.assertEqual(payload["candidates"][0]["quality_proxy_skipped_zero_token_microbatch_count"], 0)
        self.assertEqual(payload["candidates"][0]["search_benchmark_iterations"], 3)
        self.assertGreater(payload["candidates"][0]["search_generated_tokens"], 0)
        self.assertEqual(payload["candidates"][0]["search_latency_semantics"], "per_prompt_generation_complete")
        self.assertEqual(payload["candidates"][0]["search_prompt_batch_size"], 1)
        self.assertEqual(payload["candidates"][0]["search_prompt_batch_count"], 2)
        self.assertGreater(payload["candidates"][0]["search_max_prompt_tokens"], 0)
        self.assertFalse(payload["candidates"][0]["search_latency_skipped"])
        self.assertIn("search_latency_p95_seconds", payload["candidates"][0])
        self.assertEqual(payload["candidates"][1]["search_benchmark_iterations"], 0)
        self.assertEqual(payload["candidates"][1]["quality_proxy_microbatch_count"], 1)
        self.assertEqual(payload["candidates"][1]["quality_proxy_skipped_zero_token_microbatch_count"], 0)
        self.assertEqual(payload["candidates"][1]["search_generated_tokens"], 0)
        self.assertEqual(payload["candidates"][1]["search_latency_semantics"], "")
        self.assertEqual(payload["candidates"][1]["search_prompt_batch_size"], 0)
        self.assertTrue(payload["candidates"][1]["search_latency_skipped"])
        self.assertEqual(payload["candidates"][1]["search_latency_skip_reason"], "quality_gate_rejected")
        self.assertEqual(benchmark_mock.call_count, 1)
        self.assertEqual(TinyTokenizer.call_count, 3)
        self.assertEqual(TinyTokenizer.padding_sides, ["right", "left", "left"])

    def test_resident_quality_search_reuses_cached_prompt_batches(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_quality_search._require_hf_runtime",
            return_value=(torch, TinyTokenizer, TinyQwen),
        ):
            evaluator = QwenResidentQualityEvaluator.from_config(
                QwenQualitySearchConfig(
                    run_id="quality-search-cache",
                    output_dir=Path(directory),
                    device="cpu",
                    local_files_only=True,
                )
            )
            TinyTokenizer.call_count = 0
            report = evaluator.evaluate(
                QwenQualitySearchConfig(
                    run_id="quality-search-cache",
                    output_dir=Path(directory),
                    device="cpu",
                    local_files_only=True,
                    candidates=(
                        QwenPruningMaskSpec(candidate_id="candidate-a", width_keep_ratio=0.95),
                        QwenPruningMaskSpec(candidate_id="candidate-b", width_keep_ratio=0.90),
                    ),
                )
            )

        self.assertEqual(TinyTokenizer.call_count, 0)
        self.assertTrue(report.prompt_cache["heldout_prompts_reused"])
        self.assertTrue(report.prompt_cache["benchmark_prompts_reused"])
        self.assertEqual(len(report.candidates), 2)

    def test_resident_quality_search_recomputes_base_loss_for_new_heldout_prompts(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_quality_search._require_hf_runtime",
            return_value=(torch, TinyTokenizer, TinyQwen),
        ):
            evaluator = QwenResidentQualityEvaluator.from_config(
                QwenQualitySearchConfig(
                    run_id="quality-search-base-loss",
                    output_dir=Path(directory),
                    device="cpu",
                    local_files_only=True,
                )
            )
            prompt_file = Path(directory) / "heldout.txt"
            prompt_file.write_text("new heldout prompt\n", encoding="utf-8")
            report = evaluator.evaluate(
                QwenQualitySearchConfig(
                    run_id="quality-search-base-loss",
                    output_dir=Path(directory),
                    device="cpu",
                    local_files_only=True,
                    heldout_prompt_file=prompt_file,
                    candidates=(QwenPruningMaskSpec(candidate_id="candidate-a", width_keep_ratio=1.0),),
                )
            )

        self.assertFalse(report.prompt_cache["heldout_prompts_reused"])
        self.assertEqual(report.base_heldout_loss, 1.03)
        self.assertEqual(report.heldout_prompt_count, 1)

    def test_reject_latency_sampling_can_benchmark_rejected_candidates(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_quality_search._require_hf_runtime",
            return_value=(torch, TinyTokenizer, TinyQwen),
        ), mock.patch(
            "slm_optimizer.optimization.qwen_quality_search._run_generate_benchmark",
            wraps=__import__(
                "slm_optimizer.optimization.qwen_quality_search",
                fromlist=["_run_generate_benchmark"],
            )._run_generate_benchmark,
        ) as benchmark_mock:
            report = run_qwen_quality_search(
                QwenQualitySearchConfig(
                    run_id="quality-search-reject-sampling",
                    output_dir=Path(directory),
                    device="cpu",
                    local_files_only=True,
                    max_loss_regression=0.05,
                    reject_latency_sample_rate=1.0,
                    candidates=(
                        QwenPruningMaskSpec(candidate_id="accepted", width_keep_ratio=0.95),
                        QwenPruningMaskSpec(candidate_id="rejected", width_keep_ratio=0.50),
                    ),
                )
            )

        self.assertEqual(report.accepted_count, 1)
        self.assertEqual(report.rejected_count, 1)
        self.assertEqual(benchmark_mock.call_count, 2)
        self.assertFalse(report.candidates[1].search_latency_skipped)
        self.assertEqual(report.candidates[1].search_benchmark_iterations, 3)
        self.assertGreater(report.candidates[1].search_generated_tokens, 0)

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
        logged_params = mlflow.log_params.call_args.args[0]
        self.assertEqual(logged_metrics["quality.accepted"], 1.0)
        self.assertIn("search.latency_p95_seconds", logged_metrics)
        self.assertEqual(logged_metrics["search.benchmark_iterations"], 3.0)
        self.assertEqual(logged_params["heldout_prompt_count"], "3")
        self.assertEqual(logged_params["quality_proxy_batch_size"], "8")
        self.assertEqual(logged_params["benchmark_prompt_batch_size"], "1")
        self.assertEqual(logged_params["heldout_prompt_hash"], report.heldout_prompt_hash)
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

    def test_group_masks_do_not_apply_broad_width_keep_ratio_masks(self):
        model = TinyQwen(losses=[1.0])
        group_map = discover_qwen_width_pruning_groups(model, model_id="tiny-qwen", max_workers=1)
        spec = QwenPruningMaskSpec(
            candidate_id="group-mask-with-ratio",
            width_keep_ratio=0.5,
            width_targets=("self_attn", "mlp"),
            width_group_ids=("layer0.mlp.channel0",),
        )

        with apply_qwen_pruning_masks(torch, model, spec, device="cpu", width_group_map=group_map) as masks:
            self.assertEqual(masks.count, 3)
            self.assertEqual(masks.width_mask_metadata["width_keep_ratio_role"], "structured_budget_metadata")
            self.assertEqual(masks.width_mask_metadata["structured_group_ids"], ["layer0.mlp.channel0"])
            self.assertEqual(masks.width_mask_metadata["structured_group_count"], 1)
            self.assertEqual(masks.width_mask_metadata["structured_module_mask_count"], 3)
            self.assertEqual(masks.width_mask_metadata["broad_ratio_group_count"], 0)
            self.assertEqual(masks.width_mask_metadata["groups"], [])

        self.assertTrue(masks.restored)

    def test_group_masks_require_group_map(self):
        spec = QwenPruningMaskSpec(
            candidate_id="group-mask-without-map",
            width_keep_ratio=0.5,
            width_group_ids=("layer0.mlp.channel0",),
        )

        with self.assertRaisesRegex(ValueError, "width_group_ids require a width_pruning_group_map"):
            apply_qwen_pruning_masks(torch, TinyQwen(losses=[1.0]), spec, device="cpu")

    def test_legacy_width_keep_ratio_still_applies_broad_masks(self):
        spec = QwenPruningMaskSpec(
            candidate_id="ratio-mask",
            width_keep_ratio=0.5,
            width_targets=("self_attn", "mlp"),
        )

        with apply_qwen_pruning_masks(torch, TinyQwen(losses=[1.0]), spec, device="cpu") as masks:
            self.assertEqual(masks.count, 14)
            self.assertEqual(masks.width_mask_metadata["width_keep_ratio_role"], "broad_ratio_mask")
            self.assertEqual(masks.width_mask_metadata["structured_group_count"], 0)
            self.assertEqual(masks.width_mask_metadata["structured_module_mask_count"], 0)
            self.assertEqual(masks.width_mask_metadata["broad_ratio_group_count"], 4)
            self.assertEqual(len(masks.width_mask_metadata["groups"]), 4)

        self.assertTrue(masks.restored)


if __name__ == "__main__":
    unittest.main()
