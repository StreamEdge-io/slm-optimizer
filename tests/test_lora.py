import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization import (
    BaseLinearModel,
    LoRAConfig,
    LoRAExample,
    build_lora_pytorchjob_manifest,
    inject_lora_adapter,
    load_lora_adapter,
    merge_lora_adapter,
    save_lora_adapter,
    train_lora_adapter,
)


def examples():
    return (
        LoRAExample(features=(1.0, 0.0), label=0),
        LoRAExample(features=(0.8, 0.2), label=0),
        LoRAExample(features=(0.0, 1.0), label=1),
        LoRAExample(features=(0.2, 0.8), label=1),
    )


class LoRAAdapterTests(unittest.TestCase):
    def test_lora_adapter_injection_uses_attention_projection_defaults(self):
        model = BaseLinearModel.zeros(feature_count=2, class_count=2)
        adapter = inject_lora_adapter(model, LoRAConfig())

        self.assertEqual(adapter.target_modules, ("q_proj", "v_proj"))
        self.assertEqual(adapter.config.rank, 8)
        self.assertEqual(adapter.config.alpha, 16.0)
        self.assertEqual(adapter.config.dropout, 0.05)

    def test_lora_training_updates_adapter_and_reaches_smoke_quality(self):
        model = BaseLinearModel.zeros(feature_count=2, class_count=2)
        adapter = inject_lora_adapter(
            model,
            LoRAConfig(rank=2, alpha=2.0, dropout=0.0, learning_rate=0.4, training_steps=12),
        )

        result = train_lora_adapter(model, adapter, examples(), baseline_quality=0.95)

        self.assertLess(result.loss_curve[-1], result.loss_curve[0])
        self.assertGreaterEqual(result.quality_curve[-1], 0.95)
        self.assertNotEqual(result.adapter.delta_weights, [[0.0, 0.0], [0.0, 0.0]])
        self.assertIn("benchmark_score", result.metadata.mlflow_metrics())
        self.assertIn("adapter_artifact_uri", result.metadata.mlflow_params())

    def test_adapter_save_reload_and_merge_preserves_outputs(self):
        model = BaseLinearModel.zeros(feature_count=2, class_count=2)
        adapter = inject_lora_adapter(
            model,
            LoRAConfig(rank=2, alpha=2.0, dropout=0.0, learning_rate=0.4, training_steps=8),
        )
        result = train_lora_adapter(model, adapter, examples())

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.json"
            save_lora_adapter(result.adapter, path)
            loaded = load_lora_adapter(path)

        merged = merge_lora_adapter(model, loaded)
        self.assertEqual(merged.logits((1.0, 0.0)), result.merged_model.logits((1.0, 0.0)))

    def test_unsupported_target_module_raises(self):
        with self.assertRaises(ValueError):
            inject_lora_adapter(BaseLinearModel.zeros(2, 2), LoRAConfig(target_modules=("mlp.gate",)))

    def test_lora_training_manifest_targets_k3s_gpu_queue(self):
        manifest = build_lora_pytorchjob_manifest()

        self.assertEqual(manifest["kind"], "PyTorchJob")
        self.assertEqual(manifest["metadata"]["namespace"], "slm-training")
        container = manifest["spec"]["pytorchReplicaSpecs"]["Master"]["template"]["spec"]["containers"][0]
        self.assertEqual(container["resources"]["limits"]["nvidia.com/gpu"], 1)
        self.assertIn("slm_optimizer.optimization.lora", container["command"])

    def test_lora_config_validation_covers_pipeline_parameters(self):
        with self.assertRaises(ValueError):
            inject_lora_adapter(BaseLinearModel.zeros(2, 2), LoRAConfig(rank=0))
        with self.assertRaises(ValueError):
            inject_lora_adapter(BaseLinearModel.zeros(2, 2), LoRAConfig(dropout=1.0))
        with self.assertRaises(ValueError):
            inject_lora_adapter(BaseLinearModel.zeros(2, 2), LoRAConfig(training_steps=0))


if __name__ == "__main__":
    unittest.main()
