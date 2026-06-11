import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from slm_optimizer.optimization import (
    QwenCandidateMaterializationConfig,
    QwenWidthPruningGroup,
    QwenWidthPruningGroupMap,
    materialize_qwen_candidates,
)
from slm_optimizer.optimization.qwen_candidate_materialization import (
    _load_materialized_candidate_state_dict,
    prepare_qwen_candidate_model_for_structural_reload,
)
from slm_optimizer.optimization.qwen_width_pruning import qwen_width_group_map_to_json


class FakeTokenizer:
    load_kwargs = {}

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_kwargs = {"model_id": model_id, **kwargs}
        return cls()

    def save_pretrained(self, path):
        Path(path, "tokenizer.json").write_text("{}", encoding="utf-8")
        Path(path, "tokenizer_config.json").write_text("{}", encoding="utf-8")


class FakeModel:
    load_kwargs = {}

    def __init__(self):
        self.config = types.SimpleNamespace(num_hidden_layers=4, layer_types=["full_attention"] * 4)
        self.model = types.SimpleNamespace(layers=["layer-0", "layer-1", "layer-2", "layer-3"])

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_kwargs = {"model_id": model_id, **kwargs}
        return cls()

    def save_pretrained(self, path):
        Path(path, "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen2",
                    "num_hidden_layers": self.config.num_hidden_layers,
                    "layer_types": self.config.layer_types,
                }
            ),
            encoding="utf-8",
        )
        Path(path, "model.safetensors").write_bytes(b"fake-weights")


class TinyQwenLayer(torch.nn.Module):
    def __init__(self, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = torch.nn.Module()
        self.self_attn.layer_idx = layer_idx
        self.self_attn.num_heads = 2
        self.self_attn.num_key_value_heads = 2
        self.self_attn.q_proj = torch.nn.Linear(4, 4, bias=False)
        self.self_attn.k_proj = torch.nn.Linear(4, 4, bias=False)
        self.self_attn.v_proj = torch.nn.Linear(4, 4, bias=False)
        self.self_attn.o_proj = torch.nn.Linear(4, 4, bias=False)
        self.mlp = torch.nn.Module()
        self.mlp.gate_proj = torch.nn.Linear(4, 4, bias=False)
        self.mlp.up_proj = torch.nn.Linear(4, 4, bias=False)
        self.mlp.down_proj = torch.nn.Linear(4, 4, bias=False)


class StructuralFakeModel(torch.nn.Module):
    load_kwargs = {}

    def __init__(self, *, layer_count: int = 1):
        super().__init__()
        self.config = types.SimpleNamespace(
            num_hidden_layers=layer_count,
            layer_types=["full_attention"] * layer_count,
            hidden_size=4,
            intermediate_size=4,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([TinyQwenLayer(index) for index in range(layer_count)])

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_kwargs = {"model_id": model_id, **kwargs}
        return cls()

    def save_pretrained(self, path):
        layer = self.model.layers[0]
        Path(path, "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen2",
                    "num_hidden_layers": self.config.num_hidden_layers,
                    "intermediate_size": self.config.intermediate_size,
                    "num_attention_heads": self.config.num_attention_heads,
                    "num_key_value_heads": self.config.num_key_value_heads,
                    "layer_indices": [layer.layer_idx for layer in self.model.layers],
                    "attention_layer_indices": [layer.self_attn.layer_idx for layer in self.model.layers],
                    "mlp_gate_out_features": layer.mlp.gate_proj.out_features,
                    "mlp_down_in_features": layer.mlp.down_proj.in_features,
                    "attn_q_out_features": layer.self_attn.q_proj.out_features,
                    "attn_k_out_features": layer.self_attn.k_proj.out_features,
                    "attn_v_out_features": layer.self_attn.v_proj.out_features,
                    "attn_o_in_features": layer.self_attn.o_proj.in_features,
                    "attn_num_heads": layer.self_attn.num_heads,
                    "attn_num_key_value_heads": layer.self_attn.num_key_value_heads,
                }
            ),
            encoding="utf-8",
        )
        Path(path, "model.safetensors").write_bytes(b"fake-weights")


class TwoLayerStructuralFakeModel(StructuralFakeModel):
    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.load_kwargs = {"model_id": model_id, **kwargs}
        return cls(layer_count=2)


class FakeLoadResult:
    def __init__(self, *, missing_keys=(), unexpected_keys=()):
        self.missing_keys = list(missing_keys)
        self.unexpected_keys = list(unexpected_keys)


class TiedWeightFakeModel:
    def __init__(self, load_result, *, tie_word_embeddings=True):
        self.load_result = load_result
        self.config = types.SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
        self.strict_values = []
        self.tie_weights_called = False

    def load_state_dict(self, state_dict, strict=True):
        self.strict_values.append(strict)
        return self.load_result

    def tie_weights(self):
        self.tie_weights_called = True


def write_quality_report(
    path: Path,
    *,
    width_keep_ratio: float = 1.0,
    include_width_targets: bool = True,
    width_group_ids: list[str] | None = None,
    width_group_map: QwenWidthPruningGroupMap | None = None,
    depth_layers: list[int] | None = None,
    width_metadata: dict[str, object] | None = None,
) -> None:
    accepted_candidate = {
        "candidate_id": "depth1",
        "accepted": True,
        "heldout_loss": 5.1,
        "perplexity": 164.021907,
        "loss_regression": 0.02,
        "depth_layers": [1] if depth_layers is None else depth_layers,
        "width_keep_ratio": width_keep_ratio,
    }
    if include_width_targets:
        accepted_candidate["width_targets"] = ["self_attn", "mlp"]
    if width_group_ids is not None:
        accepted_candidate["width_group_ids"] = width_group_ids
    if width_metadata:
        accepted_candidate.update(width_metadata)
    if width_group_map is not None:
        (path.parent / "qwen-width-pruning-group-map.json").write_text(
            qwen_width_group_map_to_json(width_group_map),
            encoding="utf-8",
        )
    path.write_text(
        json.dumps(
            {
                "run_id": "quality-run-137",
                "model_id": "Qwen/Qwen2-1.5B",
                "base_heldout_loss": 5.0,
                "base_perplexity": 148.413159,
                "max_loss_regression": 0.05,
                "candidates": [
                    accepted_candidate,
                    {
                        "candidate_id": "rejected",
                        "accepted": False,
                        "heldout_loss": 9.0,
                        "perplexity": 8103.083928,
                        "loss_regression": 0.8,
                        "depth_layers": [2],
                        "width_keep_ratio": 1.0,
                        "width_targets": ["self_attn"],
                    },
                ],
                "width_pruning_group_map": {
                    "artifact_path": "qwen-width-pruning-group-map.json",
                    "artifact_hash": width_group_map.artifact_hash if width_group_map else "",
                }
                if width_group_map
                else None,
            }
        ),
        encoding="utf-8",
    )


class QwenCandidateMaterializationTests(unittest.TestCase):
    def test_materializes_hf_candidate_directory_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(report_path)

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-137",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
            )
            candidate_dir = output_dir / "depth1"
            manifest = json.loads((candidate_dir / "manifest.json").read_text(encoding="utf-8"))
            config = json.loads((candidate_dir / "config.json").read_text(encoding="utf-8"))
            file_checks = {
                "weights": (candidate_dir / "model.safetensors").exists(),
                "tokenizer": (candidate_dir / "tokenizer.json").exists(),
                "metadata": (candidate_dir / "pruning_metadata.json").exists(),
                "card": (candidate_dir / "README.md").exists(),
            }

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(report.skipped_count, 0)
        self.assertEqual(config["num_hidden_layers"], 3)
        self.assertEqual(len(config["layer_types"]), 3)
        self.assertTrue(file_checks["weights"])
        self.assertTrue(file_checks["tokenizer"])
        self.assertTrue(file_checks["metadata"])
        self.assertTrue(file_checks["card"])
        self.assertEqual(manifest["candidate_id"], "depth1")
        self.assertEqual(manifest["pruning"]["removed_layer_count"], 1)
        self.assertTrue(manifest["validation"]["latency_claim_ready"])
        self.assertEqual(FakeModel.load_kwargs["local_files_only"], True)
        self.assertEqual(FakeTokenizer.load_kwargs["local_files_only"], True)

    def test_width_candidates_are_not_latency_ready_without_explicit_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(report_path, width_keep_ratio=0.95)

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-137",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
            )

        self.assertEqual(report.materialized_count, 0)
        self.assertEqual(report.skipped_count, 1)
        self.assertIn("width-pruned candidates", report.skipped_candidates[0]["reason"])

    def test_width_pruned_candidates_require_target_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(report_path, width_keep_ratio=0.95, include_width_targets=False)

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-137",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                    allow_width_dense_fallback=True,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
            )

        self.assertEqual(report.materialized_count, 0)
        self.assertEqual(report.skipped_count, 1)
        self.assertIn("width_targets metadata", report.skipped_candidates[0]["reason"])

    def test_structural_mlp_width_group_materialization_updates_coupled_shapes(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("mlp",),
            layers=(0,),
            groups=(
                QwenWidthPruningGroup(
                    group_id="layer0.mlp.channel1",
                    layer_index=0,
                    target="mlp",
                    kind="mlp_intermediate_channel",
                    module_names=(
                        "model.layers.0.mlp.gate_proj",
                        "model.layers.0.mlp.up_proj",
                        "model.layers.0.mlp.down_proj",
                    ),
                    channel_indices=(1,),
                    module_channel_indices={
                        "model.layers.0.mlp.gate_proj": (1,),
                        "model.layers.0.mlp.up_proj": (1,),
                        "model.layers.0.mlp.down_proj": (1,),
                    },
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.mlp.channel1"],
                width_group_map=group_map,
                depth_layers=[],
                width_metadata={
                    "width_target_family": "mlp",
                    "width_layer_index": 0,
                    "width_group_count": 1,
                    "width_budget_realized_group_count": 1,
                    "width_budget_realized_affected_channels": 1,
                },
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-structural-mlp",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=StructuralFakeModel,
            )
            manifest = json.loads((output_dir / "depth1" / "manifest.json").read_text(encoding="utf-8"))
            model_card = (output_dir / "depth1" / "README.md").read_text(encoding="utf-8")
            saved_config = json.loads((output_dir / "depth1" / "config.json").read_text(encoding="utf-8"))

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(saved_config["mlp_gate_out_features"], 3)
        self.assertEqual(saved_config["mlp_down_in_features"], 3)
        self.assertEqual(saved_config["intermediate_size"], 3)
        self.assertEqual(manifest["pruning"]["width_materialization"], "structural_tensor_surgery")
        self.assertEqual(manifest["pruning"]["width_group_ids"], ["layer0.mlp.channel1"])
        self.assertEqual(manifest["pruning"]["width_pruning_group_map_hash"], group_map.artifact_hash)
        self.assertEqual(manifest["pruning"]["width_target_family"], "mlp")
        self.assertEqual(manifest["pruning"]["width_layer_index"], 0)
        self.assertEqual(manifest["pruning"]["width_budget_realized_affected_channels"], 1)
        self.assertTrue(manifest["validation"]["latency_claim_ready"])
        self.assertIn("Width group IDs", model_card)
        self.assertIn(group_map.artifact_hash, model_card)
        self.assertEqual(report.candidates[0].mlflow_params()["width_materialization"], "structural_tensor_surgery")
        self.assertEqual(report.candidates[0].mlflow_params()["width_pruning_group_map_hash"], group_map.artifact_hash)
        self.assertEqual(report.candidates[0].mlflow_metrics()["pruning.width_surgery_group_count"], 1.0)
        module_changes = {
            change["module"]: change["after"] for change in manifest["pruning"]["width_surgery"]["groups"][0]["modules"]
        }
        self.assertEqual(module_changes["model.layers.0.mlp.gate_proj"]["out_features"], 3)
        self.assertEqual(module_changes["model.layers.0.mlp.down_proj"]["in_features"], 3)

    def test_structural_attention_width_group_materialization_updates_coupled_shapes(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("self_attn",),
            layers=(0,),
            groups=(
                QwenWidthPruningGroup(
                    group_id="layer0.self_attn.head0",
                    layer_index=0,
                    target="self_attn",
                    kind="attention_head",
                    module_names=(
                        "model.layers.0.self_attn.q_proj",
                        "model.layers.0.self_attn.k_proj",
                        "model.layers.0.self_attn.v_proj",
                        "model.layers.0.self_attn.o_proj",
                    ),
                    channel_indices=(0, 1),
                    module_channel_indices={
                        "model.layers.0.self_attn.q_proj": (0, 1),
                        "model.layers.0.self_attn.k_proj": (0, 1),
                        "model.layers.0.self_attn.v_proj": (0, 1),
                        "model.layers.0.self_attn.o_proj": (0, 1),
                    },
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.self_attn.head0"],
                width_group_map=group_map,
                depth_layers=[],
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-structural-attn",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=StructuralFakeModel,
            )
            saved_config = json.loads((output_dir / "depth1" / "config.json").read_text(encoding="utf-8"))

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(saved_config["attn_q_out_features"], 2)
        self.assertEqual(saved_config["attn_o_in_features"], 2)
        self.assertEqual(saved_config["attn_num_heads"], 1)
        self.assertEqual(saved_config["num_attention_heads"], 1)
        self.assertEqual(saved_config["attn_k_out_features"], 2)
        self.assertEqual(saved_config["attn_v_out_features"], 2)
        self.assertEqual(saved_config["attn_num_key_value_heads"], 1)
        self.assertEqual(saved_config["num_key_value_heads"], 1)

    def test_per_layer_mlp_width_group_is_not_hf_structural_on_multilayer_model(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("mlp",),
            layers=(0, 1),
            groups=(
                QwenWidthPruningGroup(
                    group_id="layer0.mlp.channel1",
                    layer_index=0,
                    target="mlp",
                    kind="mlp_intermediate_channel",
                    module_names=(
                        "model.layers.0.mlp.gate_proj",
                        "model.layers.0.mlp.up_proj",
                        "model.layers.0.mlp.down_proj",
                    ),
                    channel_indices=(1,),
                    module_channel_indices={
                        "model.layers.0.mlp.gate_proj": (1,),
                        "model.layers.0.mlp.up_proj": (1,),
                        "model.layers.0.mlp.down_proj": (1,),
                    },
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.mlp.channel1"],
                width_group_map=group_map,
                depth_layers=[],
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-per-layer-mlp-reject",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=TwoLayerStructuralFakeModel,
            )

        self.assertEqual(report.materialized_count, 0)
        self.assertEqual(report.skipped_count, 1)
        self.assertIn("globally uniform MLP", report.skipped_candidates[0]["reason"])

    def test_global_mlp_width_groups_materialize_on_multilayer_model(self):
        groups = tuple(
            QwenWidthPruningGroup(
                group_id=f"layer{layer}.mlp.channel1",
                layer_index=layer,
                target="mlp",
                kind="mlp_intermediate_channel",
                module_names=(
                    f"model.layers.{layer}.mlp.gate_proj",
                    f"model.layers.{layer}.mlp.up_proj",
                    f"model.layers.{layer}.mlp.down_proj",
                ),
                channel_indices=(1,),
                module_channel_indices={
                    f"model.layers.{layer}.mlp.gate_proj": (1,),
                    f"model.layers.{layer}.mlp.up_proj": (1,),
                    f"model.layers.{layer}.mlp.down_proj": (1,),
                },
            )
            for layer in (0, 1)
        )
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("mlp",),
            layers=(0, 1),
            groups=groups,
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.mlp.channel1", "layer1.mlp.channel1"],
                width_group_map=group_map,
                depth_layers=[],
                width_metadata={
                    "width_target_family": "mlp",
                    "width_layer_index": -1,
                    "width_group_count": 2,
                    "width_budget_realized_group_count": 2,
                    "width_budget_realized_affected_channels": 2,
                    "width_global_mlp_pruning": True,
                    "width_global_mlp": {
                        "mode": "global_uniform_intermediate_size",
                        "channels_removed_per_layer": 1,
                        "layer_count": 2,
                    },
                },
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-global-mlp",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=TwoLayerStructuralFakeModel,
            )
            saved_config = json.loads((output_dir / "depth1" / "config.json").read_text(encoding="utf-8"))
            manifest = json.loads((output_dir / "depth1" / "manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(saved_config["intermediate_size"], 3)
        self.assertEqual(manifest["pruning"]["width_materialization"], "structural_tensor_surgery")
        self.assertEqual(manifest["pruning"]["width_group_ids"], ["layer0.mlp.channel1", "layer1.mlp.channel1"])
        self.assertTrue(manifest["pruning"]["width_global_mlp_pruning"])
        self.assertEqual(manifest["pruning"]["width_global_mlp"]["mode"], "global_uniform_intermediate_size")

    def test_layer_local_attention_width_group_prefers_structural_when_fallback_allowed(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("self_attn",),
            layers=(0, 1),
            groups=(
                QwenWidthPruningGroup(
                    group_id="layer0.self_attn.head0",
                    layer_index=0,
                    target="self_attn",
                    kind="attention_head",
                    module_names=(
                        "model.layers.0.self_attn.q_proj",
                        "model.layers.0.self_attn.k_proj",
                        "model.layers.0.self_attn.v_proj",
                        "model.layers.0.self_attn.o_proj",
                    ),
                    channel_indices=(0, 1),
                    module_channel_indices={
                        "model.layers.0.self_attn.q_proj": (0, 1),
                        "model.layers.0.self_attn.k_proj": (0, 1),
                        "model.layers.0.self_attn.v_proj": (0, 1),
                        "model.layers.0.self_attn.o_proj": (0, 1),
                    },
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.self_attn.head0"],
                width_group_map=group_map,
                depth_layers=[],
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-sparse-attn-fallback",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                    allow_width_dense_fallback=True,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=TwoLayerStructuralFakeModel,
            )
            manifest = json.loads((output_dir / "depth1" / "manifest.json").read_text(encoding="utf-8"))
            saved_config = json.loads((output_dir / "depth1" / "config.json").read_text(encoding="utf-8"))

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(manifest["pruning"]["width_materialization"], "structural_tensor_surgery")
        self.assertEqual(manifest["pruning"]["width_group_ids"], ["layer0.self_attn.head0"])
        self.assertEqual(saved_config["num_attention_heads"], 1)
        self.assertEqual(saved_config["attn_num_heads"], 1)
        self.assertEqual(saved_config["num_key_value_heads"], 1)
        self.assertEqual(saved_config["attn_num_key_value_heads"], 1)
        self.assertTrue(manifest["validation"]["latency_claim_ready"])

    def test_layer_local_attention_width_group_materializes_without_dense_fallback(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("self_attn",),
            layers=(0, 1),
            groups=(
                QwenWidthPruningGroup(
                    group_id="layer0.self_attn.head0",
                    layer_index=0,
                    target="self_attn",
                    kind="attention_head",
                    module_names=(
                        "model.layers.0.self_attn.q_proj",
                        "model.layers.0.self_attn.k_proj",
                        "model.layers.0.self_attn.v_proj",
                        "model.layers.0.self_attn.o_proj",
                    ),
                    channel_indices=(0, 1),
                    module_channel_indices={
                        "model.layers.0.self_attn.q_proj": (0, 1),
                        "model.layers.0.self_attn.k_proj": (0, 1),
                        "model.layers.0.self_attn.v_proj": (0, 1),
                        "model.layers.0.self_attn.o_proj": (0, 1),
                    },
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.self_attn.head0"],
                width_group_map=group_map,
                depth_layers=[],
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-sparse-attn-no-fallback",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=TwoLayerStructuralFakeModel,
            )
            manifest = json.loads((output_dir / "depth1" / "manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(report.skipped_count, 0)
        self.assertEqual(manifest["pruning"]["width_materialization"], "structural_tensor_surgery")
        self.assertEqual(manifest["pruning"]["width_group_ids"], ["layer0.self_attn.head0"])

    def test_uniform_query_attention_with_nonuniform_kv_uses_dense_fallback(self):
        groups = (
            QwenWidthPruningGroup(
                group_id="layer0.self_attn.head0",
                layer_index=0,
                target="self_attn",
                kind="attention_head",
                module_names=(
                    "model.layers.0.self_attn.q_proj",
                    "model.layers.0.self_attn.k_proj",
                    "model.layers.0.self_attn.v_proj",
                    "model.layers.0.self_attn.o_proj",
                ),
                channel_indices=(0, 1),
                module_channel_indices={
                    "model.layers.0.self_attn.q_proj": (0, 1),
                    "model.layers.0.self_attn.k_proj": (0, 1),
                    "model.layers.0.self_attn.v_proj": (0, 1),
                    "model.layers.0.self_attn.o_proj": (0, 1),
                },
            ),
            QwenWidthPruningGroup(
                group_id="layer1.self_attn.head0",
                layer_index=1,
                target="self_attn",
                kind="attention_head",
                module_names=(
                    "model.layers.1.self_attn.q_proj",
                    "model.layers.1.self_attn.o_proj",
                ),
                channel_indices=(0, 1),
                module_channel_indices={
                    "model.layers.1.self_attn.q_proj": (0, 1),
                    "model.layers.1.self_attn.o_proj": (0, 1),
                },
            ),
        )
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("self_attn",),
            layers=(0, 1),
            groups=groups,
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.self_attn.head0", "layer1.self_attn.head0"],
                width_group_map=group_map,
                depth_layers=[],
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-nonuniform-kv-fallback",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                    allow_width_dense_fallback=True,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=TwoLayerStructuralFakeModel,
            )
            manifest = json.loads((output_dir / "depth1" / "manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(manifest["pruning"]["width_materialization"], "dense_mask_fallback")
        self.assertEqual(manifest["pruning"]["width_surgery"], {})

    def test_width_metadata_is_read_from_quality_search_width_mask_metadata(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("mlp",),
            layers=(0,),
            groups=(
                QwenWidthPruningGroup(
                    group_id="layer0.mlp.channel1",
                    layer_index=0,
                    target="mlp",
                    kind="mlp_intermediate_channel",
                    module_names=(
                        "model.layers.0.mlp.gate_proj",
                        "model.layers.0.mlp.up_proj",
                        "model.layers.0.mlp.down_proj",
                    ),
                    channel_indices=(1,),
                    module_channel_indices={
                        "model.layers.0.mlp.gate_proj": (1,),
                        "model.layers.0.mlp.up_proj": (1,),
                        "model.layers.0.mlp.down_proj": (1,),
                    },
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.mlp.channel1"],
                width_group_map=group_map,
                depth_layers=[],
                width_metadata={
                    "width_mask_metadata": {
                        "schema_version": "qwen-width-mask-v1",
                        "selection_strategy": "structured_groups",
                        "seed": 123,
                        "attention_head_dim": None,
                        "groups": [
                            {
                                "group_id": "layer0-mlp-out4",
                                "layer_index": 0,
                                "target": "mlp",
                                "out_features": 4,
                                "keep_count": 3,
                                "module_names": [
                                    "model.layers.0.mlp.gate_proj",
                                    "model.layers.0.mlp.up_proj",
                                    "model.layers.0.mlp.down_proj",
                                ],
                                "selected_indices": [0, 2, 3],
                            }
                        ],
                    }
                },
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-width-mask-metadata",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=StructuralFakeModel,
            )
            manifest = json.loads((output_dir / "depth1" / "manifest.json").read_text(encoding="utf-8"))
            pruning_metadata = json.loads((output_dir / "depth1" / "pruning_metadata.json").read_text(encoding="utf-8"))
            model_card = (output_dir / "depth1" / "README.md").read_text(encoding="utf-8")

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(manifest["pruning"]["width_target_family"], "mlp")
        self.assertEqual(manifest["pruning"]["width_layer_index"], 0)
        self.assertEqual(manifest["pruning"]["width_group_count"], 1)
        self.assertEqual(manifest["pruning"]["width_budget_total_affected_channels"], 4)
        self.assertEqual(manifest["pruning"]["width_budget_realized_affected_channels"], 1)
        self.assertEqual(pruning_metadata["pruning"]["width_selection_strategy"], "structured_groups")
        self.assertIn("Width group IDs", model_card)
        self.assertEqual(report.candidates[0].mlflow_params()["width_target_family"], "mlp")

    def test_structural_width_surgery_runs_before_depth_layer_removal(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("mlp",),
            layers=(1,),
            groups=(
                QwenWidthPruningGroup(
                    group_id="layer1.mlp.channel1",
                    layer_index=1,
                    target="mlp",
                    kind="mlp_intermediate_channel",
                    module_names=(
                        "model.layers.1.mlp.gate_proj",
                        "model.layers.1.mlp.up_proj",
                        "model.layers.1.mlp.down_proj",
                    ),
                    channel_indices=(1,),
                    module_channel_indices={
                        "model.layers.1.mlp.gate_proj": (1,),
                        "model.layers.1.mlp.up_proj": (1,),
                        "model.layers.1.mlp.down_proj": (1,),
                    },
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer1.mlp.channel1"],
                width_group_map=group_map,
                depth_layers=[0],
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-width-before-depth",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=TwoLayerStructuralFakeModel,
            )
            saved_config = json.loads((output_dir / "depth1" / "config.json").read_text(encoding="utf-8"))

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(saved_config["num_hidden_layers"], 1)
        self.assertEqual(saved_config["mlp_gate_out_features"], 3)
        self.assertEqual(saved_config["mlp_down_in_features"], 3)
        self.assertEqual(saved_config["layer_indices"], [0])
        self.assertEqual(saved_config["attention_layer_indices"], [0])

    def test_structural_candidate_reload_replays_per_layer_mlp_surgery_before_depth(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("mlp",),
            layers=(1,),
            groups=(
                QwenWidthPruningGroup(
                    group_id="layer1.mlp.channel1",
                    layer_index=1,
                    target="mlp",
                    kind="mlp_intermediate_channel",
                    module_names=(
                        "model.layers.1.mlp.gate_proj",
                        "model.layers.1.mlp.up_proj",
                        "model.layers.1.mlp.down_proj",
                    ),
                    channel_indices=(1,),
                    module_channel_indices={
                        "model.layers.1.mlp.gate_proj": (1,),
                        "model.layers.1.mlp.up_proj": (1,),
                        "model.layers.1.mlp.down_proj": (1,),
                    },
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer1.mlp.channel1"],
                width_group_map=group_map,
                depth_layers=[0],
            )
            materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-reload-width-before-depth",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=TwoLayerStructuralFakeModel,
            )
            model = TwoLayerStructuralFakeModel(layer_count=2)
            prepare_qwen_candidate_model_for_structural_reload(model, output_dir / "depth1")

        self.assertEqual(model.config.num_hidden_layers, 1)
        self.assertEqual(len(model.model.layers), 1)
        self.assertEqual(model.model.layers[0].layer_idx, 0)
        self.assertEqual(model.model.layers[0].self_attn.layer_idx, 0)
        self.assertEqual(model.model.layers[0].mlp.gate_proj.out_features, 3)
        self.assertEqual(model.model.layers[0].mlp.down_proj.in_features, 3)

    def test_structural_candidate_reload_replays_per_layer_attention_surgery(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("self_attn",),
            layers=(0,),
            groups=(
                QwenWidthPruningGroup(
                    group_id="layer0.self_attn.head0",
                    layer_index=0,
                    target="self_attn",
                    kind="attention_head",
                    module_names=(
                        "model.layers.0.self_attn.q_proj",
                        "model.layers.0.self_attn.k_proj",
                        "model.layers.0.self_attn.v_proj",
                        "model.layers.0.self_attn.o_proj",
                    ),
                    channel_indices=(0, 1),
                    module_channel_indices={
                        "model.layers.0.self_attn.q_proj": (0, 1),
                        "model.layers.0.self_attn.k_proj": (0, 1),
                        "model.layers.0.self_attn.v_proj": (0, 1),
                        "model.layers.0.self_attn.o_proj": (0, 1),
                    },
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.self_attn.head0"],
                width_group_map=group_map,
                depth_layers=[],
            )
            materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-reload-attention",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=StructuralFakeModel,
            )
            model = StructuralFakeModel(layer_count=1)
            prepare_qwen_candidate_model_for_structural_reload(model, output_dir / "depth1")

        self.assertEqual(model.model.layers[0].self_attn.q_proj.out_features, 2)
        self.assertEqual(model.model.layers[0].self_attn.o_proj.in_features, 2)
        self.assertEqual(model.model.layers[0].self_attn.num_heads, 1)
        self.assertEqual(model.model.layers[0].self_attn.num_key_value_heads, 1)

    def test_structural_candidate_reload_deduplicates_shared_kv_head_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            candidate_dir = Path(directory) / "candidate"
            candidate_dir.mkdir()
            q_indices = [0]
            modules = [
                {
                    "module": "model.layers.0.self_attn.q_proj",
                    "axis": "out_features",
                    "removed_indices": q_indices,
                },
                {
                    "module": "model.layers.0.self_attn.k_proj",
                    "axis": "out_features",
                    "removed_indices": [0],
                },
                {
                    "module": "model.layers.0.self_attn.v_proj",
                    "axis": "out_features",
                    "removed_indices": [0],
                },
                {
                    "module": "model.layers.0.self_attn.o_proj",
                    "axis": "in_features",
                    "removed_indices": q_indices,
                },
            ]
            (candidate_dir / "pruning_metadata.json").write_text(
                json.dumps(
                    {
                        "base_model_id": "Qwen/Qwen2-1.5B",
                        "pruning": {
                            "depth_layers": [],
                            "width_materialization": "structural_tensor_surgery",
                            "width_surgery": {
                                "groups": [
                                    {"kind": "attention_head", "group_id": "head0", "modules": modules},
                                    {
                                        "kind": "attention_head",
                                        "group_id": "head1",
                                        "modules": [
                                            {**module, "removed_indices": [1]}
                                            if module["module"].endswith(("q_proj", "o_proj"))
                                            else module
                                            for module in modules
                                        ],
                                    },
                                ]
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            model = StructuralFakeModel()
            model.model.layers[0].self_attn.num_heads = 4
            model.model.layers[0].self_attn.num_key_value_heads = 3
            prepare_qwen_candidate_model_for_structural_reload(model, candidate_dir)

        self.assertEqual(model.model.layers[0].self_attn.num_heads, 2)
        self.assertEqual(model.model.layers[0].self_attn.num_key_value_heads, 2)

    def test_structural_candidate_state_load_allows_tied_lm_head_missing_key(self):
        model = TiedWeightFakeModel(FakeLoadResult(missing_keys=("lm_head.weight",)))
        with mock.patch(
            "slm_optimizer.optimization.qwen_candidate_materialization._read_materialized_candidate_state_dict",
            return_value={},
        ):
            _load_materialized_candidate_state_dict(model, Path("/tmp/candidate"))

        self.assertEqual(model.strict_values, [False])
        self.assertTrue(model.tie_weights_called)

    def test_structural_candidate_state_load_rejects_unrelated_missing_key(self):
        model = TiedWeightFakeModel(FakeLoadResult(missing_keys=("model.layers.0.mlp.gate_proj.weight",)))
        with mock.patch(
            "slm_optimizer.optimization.qwen_candidate_materialization._read_materialized_candidate_state_dict",
            return_value={},
        ):
            with self.assertRaisesRegex(RuntimeError, "materialized_candidate_state_dict_mismatch"):
                _load_materialized_candidate_state_dict(model, Path("/tmp/candidate"))

        self.assertEqual(model.strict_values, [False])
        self.assertFalse(model.tie_weights_called)

    def test_structural_candidate_state_load_rejects_untied_lm_head_missing_key(self):
        model = TiedWeightFakeModel(FakeLoadResult(missing_keys=("lm_head.weight",)), tie_word_embeddings=False)
        with mock.patch(
            "slm_optimizer.optimization.qwen_candidate_materialization._read_materialized_candidate_state_dict",
            return_value={},
        ):
            with self.assertRaisesRegex(RuntimeError, "materialized_candidate_state_dict_mismatch"):
                _load_materialized_candidate_state_dict(model, Path("/tmp/candidate"))

        self.assertEqual(model.strict_values, [False])
        self.assertFalse(model.tie_weights_called)

    def test_partial_gqa_attention_width_group_is_skipped_without_dense_fallback(self):
        groups = (
            QwenWidthPruningGroup(
                group_id="layer0.self_attn.head0",
                layer_index=0,
                target="self_attn",
                kind="attention_head",
                module_names=(
                    "model.layers.0.self_attn.q_proj",
                    "model.layers.0.self_attn.k_proj",
                    "model.layers.0.self_attn.v_proj",
                    "model.layers.0.self_attn.o_proj",
                ),
                channel_indices=(0, 1),
                module_channel_indices={
                    "model.layers.0.self_attn.q_proj": (0, 1),
                    "model.layers.0.self_attn.k_proj": (0, 1),
                    "model.layers.0.self_attn.v_proj": (0, 1),
                    "model.layers.0.self_attn.o_proj": (0, 1),
                },
            ),
            QwenWidthPruningGroup(
                group_id="layer0.self_attn.head1",
                layer_index=0,
                target="self_attn",
                kind="attention_head",
                module_names=(
                    "model.layers.0.self_attn.q_proj",
                    "model.layers.0.self_attn.k_proj",
                    "model.layers.0.self_attn.v_proj",
                    "model.layers.0.self_attn.o_proj",
                ),
                channel_indices=(2, 3),
                module_channel_indices={
                    "model.layers.0.self_attn.q_proj": (2, 3),
                    "model.layers.0.self_attn.k_proj": (0, 1),
                    "model.layers.0.self_attn.v_proj": (0, 1),
                    "model.layers.0.self_attn.o_proj": (2, 3),
                },
            ),
        )
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("self_attn",),
            layers=(0,),
            groups=groups,
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.self_attn.head0"],
                width_group_map=group_map,
                depth_layers=[],
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-gqa-shared-kv",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=StructuralFakeModel,
            )

        self.assertEqual(report.materialized_count, 0)
        self.assertEqual(report.skipped_count, 1)
        self.assertIn("complete KV-share units", report.skipped_candidates[0]["reason"])
        self.assertFalse((output_dir / "depth1" / "config.json").exists())

    def test_complete_gqa_attention_kv_unit_materializes_structurally(self):
        class GqaStructuralFakeModel(StructuralFakeModel):
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                model = cls(layer_count=2)
                model.config.num_attention_heads = 4
                model.config.num_key_value_heads = 2
                for layer in model.model.layers:
                    layer.self_attn.num_heads = 4
                    layer.self_attn.num_key_value_heads = 2
                return model

        groups = tuple(
            QwenWidthPruningGroup(
                group_id=f"layer0.self_attn.head{head}",
                layer_index=0,
                target="self_attn",
                kind="attention_head",
                module_names=(
                    "model.layers.0.self_attn.q_proj",
                    "model.layers.0.self_attn.k_proj",
                    "model.layers.0.self_attn.v_proj",
                    "model.layers.0.self_attn.o_proj",
                ),
                channel_indices=(head,),
                module_channel_indices={
                    "model.layers.0.self_attn.q_proj": (head,),
                    "model.layers.0.self_attn.k_proj": (0 if head < 2 else 1,),
                    "model.layers.0.self_attn.v_proj": (0 if head < 2 else 1,),
                    "model.layers.0.self_attn.o_proj": (head,),
                },
            )
            for head in range(4)
        )
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("self_attn",),
            layers=(0, 1),
            groups=groups,
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.self_attn.head0", "layer0.self_attn.head1"],
                width_group_map=group_map,
                depth_layers=[],
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-gqa-complete-kv-unit",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=GqaStructuralFakeModel,
            )
            saved_config = json.loads((output_dir / "depth1" / "config.json").read_text(encoding="utf-8"))
            manifest = json.loads((output_dir / "depth1" / "manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(saved_config["attn_q_out_features"], 2)
        self.assertEqual(saved_config["attn_o_in_features"], 2)
        self.assertEqual(saved_config["attn_k_out_features"], 3)
        self.assertEqual(saved_config["attn_v_out_features"], 3)
        self.assertEqual(saved_config["attn_num_heads"], 2)
        self.assertEqual(saved_config["attn_num_key_value_heads"], 1)
        self.assertEqual(saved_config["num_attention_heads"], 2)
        self.assertEqual(saved_config["num_key_value_heads"], 1)
        self.assertEqual(saved_config["num_hidden_layers"], 2)
        changed_modules = {
            module["module"] for group in manifest["pruning"]["width_surgery"]["groups"] for module in group["modules"]
        }
        self.assertIn("model.layers.0.self_attn.k_proj", changed_modules)
        self.assertIn("model.layers.0.self_attn.v_proj", changed_modules)

    def test_structural_width_surgery_aggregates_multiple_groups_before_resizing(self):
        groups = tuple(
            QwenWidthPruningGroup(
                group_id=f"layer0.mlp.channel{index}",
                layer_index=0,
                target="mlp",
                kind="mlp_intermediate_channel",
                module_names=(
                    "model.layers.0.mlp.gate_proj",
                    "model.layers.0.mlp.up_proj",
                    "model.layers.0.mlp.down_proj",
                ),
                channel_indices=(index,),
                module_channel_indices={
                    "model.layers.0.mlp.gate_proj": (index,),
                    "model.layers.0.mlp.up_proj": (index,),
                    "model.layers.0.mlp.down_proj": (index,),
                },
            )
            for index in (1, 3)
        )
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("mlp",),
            layers=(0,),
            groups=groups,
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.mlp.channel1", "layer0.mlp.channel3"],
                width_group_map=group_map,
                depth_layers=[],
                width_metadata={
                    "width_group_count": 112,
                    "width_budget_realized_group_count": 112,
                    "width_budget_realized_affected_channels": 112,
                    "width_target_family": "mlp",
                    "width_layer_index": 0,
                },
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-structural-aggregate",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=StructuralFakeModel,
            )
            saved_config = json.loads((output_dir / "depth1" / "config.json").read_text(encoding="utf-8"))
            manifest = json.loads((output_dir / "depth1" / "manifest.json").read_text(encoding="utf-8"))
            pruning_metadata = json.loads((output_dir / "depth1" / "pruning_metadata.json").read_text(encoding="utf-8"))

        self.assertEqual(report.materialized_count, 1)
        self.assertEqual(saved_config["mlp_gate_out_features"], 2)
        self.assertEqual(saved_config["mlp_down_in_features"], 2)
        self.assertEqual(manifest["pruning"]["width_group_count"], 2)
        self.assertEqual(manifest["pruning"]["width_selected_group_count"], 2)
        self.assertEqual(
            manifest["pruning"]["width_selected_group_ids"],
            ["layer0.mlp.channel1", "layer0.mlp.channel3"],
        )
        self.assertEqual(manifest["pruning"]["width_budget_realized_group_count"], 2)
        self.assertEqual(manifest["pruning"]["width_budget_realized_affected_channels"], 2)
        self.assertEqual(manifest["pruning"]["search_width_mask_group_count"], 112)
        self.assertEqual(manifest["pruning"]["search_width_mask_realized_group_count"], 112)
        self.assertEqual(pruning_metadata["pruning"]["width_group_count"], 2)
        self.assertEqual(report.candidates[0].mlflow_params()["width_group_count"], "2")
        self.assertEqual(report.candidates[0].mlflow_params()["width_selected_group_count"], "2")
        self.assertEqual(report.candidates[0].mlflow_params()["width_budget_realized_group_count"], "2")
        self.assertEqual(report.candidates[0].mlflow_params()["width_budget_realized_affected_channels"], "2")
        self.assertEqual(report.candidates[0].mlflow_params()["search_width_mask_group_count"], "112")
        self.assertEqual(report.candidates[0].mlflow_params()["search_width_mask_realized_group_count"], "112")
        self.assertEqual(
            report.candidates[0].mlflow_params()["search_width_mask_realized_affected_channels"], "112"
        )
        gate_changes = [
            module
            for group in manifest["pruning"]["width_surgery"]["groups"]
            for module in group["modules"]
            if module["module"] == "model.layers.0.mlp.gate_proj"
        ]
        self.assertTrue(all(change["removed_indices"] == [1, 3] for change in gate_changes))

    def test_unsupported_structural_width_group_fails_early(self):
        group_map = QwenWidthPruningGroupMap(
            model_id="Qwen/Qwen2-1.5B",
            discovery_version="qwen-width-pruning-groups-v1",
            width_targets=("self_attn",),
            layers=(0,),
            groups=(
                QwenWidthPruningGroup(
                    group_id="layer0.self_attn.all",
                    layer_index=0,
                    target="self_attn",
                    kind="attention_all_channels",
                    module_names=("model.layers.0.self_attn.q_proj",),
                    channel_indices=(0, 1, 2, 3),
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(
                report_path,
                width_keep_ratio=0.95,
                width_group_ids=["layer0.self_attn.all"],
                width_group_map=group_map,
                depth_layers=[],
            )

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-unsupported",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=StructuralFakeModel,
            )

        self.assertEqual(report.materialized_count, 0)
        self.assertEqual(report.skipped_count, 1)
        self.assertIn("unsupported structural width group kind", report.skipped_candidates[0]["reason"])

    def test_manifest_exposes_mlflow_lineage_payload_and_logs_artifact(self):
        mlflow = mock.MagicMock()
        active_run = types.SimpleNamespace(info=types.SimpleNamespace(run_id="mlflow-materialized-depth1"))
        mlflow.start_run.return_value.__enter__.return_value = active_run
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": mlflow}):
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(report_path)

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-137",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    mlflow_experiment_name="qwen-candidates",
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
            )

        manifest = report.candidates[0]
        self.assertEqual(manifest.mlflow["run_id"], "mlflow-materialized-depth1")
        self.assertEqual(manifest.mlflow_params()["base_model_id"], "Qwen/Qwen2-1.5B")
        self.assertEqual(manifest.mlflow_params()["source_quality_run_id"], "quality-run-137")
        self.assertEqual(manifest.mlflow_metrics()["artifact.latency_claim_ready"], 1.0)
        mlflow.log_artifacts.assert_called_once()

    def test_caller_owned_mlflow_mode_skips_stage_run_creation(self):
        mlflow = mock.MagicMock()
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": mlflow}):
            report_path = Path(directory) / "quality-report.json"
            output_dir = Path(directory) / "candidates"
            write_quality_report(report_path)

            report = materialize_qwen_candidates(
                QwenCandidateMaterializationConfig(
                    run_id="materialize-137",
                    quality_report_path=report_path,
                    output_dir=output_dir,
                    mlflow_tracking_uri="http://mlflow.example:5000",
                    mlflow_logging_mode="caller-owned",
                ),
                tokenizer_cls=FakeTokenizer,
                model_cls=FakeModel,
            )

        self.assertTrue(report.candidates[0].mlflow["caller_owned"])
        mlflow.start_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
