import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization import (
    CalibrationDataset,
    LayerSpec,
    PrecisionPolicy,
    PruningConfig,
    SparsityScheduler,
    apply_pruning,
    build_artifact_uri,
)


def layers():
    return [
        LayerSpec(
            name="layer_0",
            parameter_count=100,
            activation_norm=0.9,
            loss_sensitivity=0.9,
            cosine_similarity=0.6,
            ffn_weights=(0.1, 0.9, 0.8, 0.2),
            attention_weights=(0.4, 0.3, 0.2, 0.1),
        ),
        LayerSpec(
            name="layer_1",
            parameter_count=100,
            activation_norm=0.8,
            loss_sensitivity=0.8,
            cosine_similarity=0.5,
            ffn_weights=(0.3, 0.4, 0.5, 0.6),
            attention_weights=(0.7, 0.6, 0.5, 0.4),
        ),
        LayerSpec(
            name="layer_2",
            parameter_count=100,
            activation_norm=0.1,
            loss_sensitivity=0.2,
            cosine_similarity=0.3,
            ffn_weights=(0.9, 0.8, 0.7, 0.6),
            attention_weights=(0.2, 0.3, 0.4, 0.5),
        ),
        LayerSpec(
            name="layer_3",
            parameter_count=100,
            activation_norm=0.2,
            loss_sensitivity=0.1,
            cosine_similarity=0.4,
            ffn_weights=(0.5, 0.4, 0.3, 0.2),
            attention_weights=(0.9, 0.8, 0.7, 0.6),
        ),
    ]


class PruningTests(unittest.TestCase):
    def test_depth_pruning_prefers_second_half_low_activation_layers(self):
        plan = apply_pruning(
            layers(),
            PruningConfig(depth_pruning_count=1, width_pruning_ratio=0.0),
        )

        self.assertFalse(plan.depth_mask["layer_2"])
        self.assertEqual(plan.metadata.regime, "depth-only")
        self.assertEqual(plan.metadata.depth_pruned_layers, ("layer_2",))

    def test_width_pruning_ffn_only_applies_magnitude_mask(self):
        plan = apply_pruning(
            layers()[:1],
            PruningConfig(width_pruning_ratio=0.25, width_pruning_target="ffn_only"),
        )

        self.assertEqual(plan.width_masks["layer_0"]["ffn"], (False, True, True, True))
        self.assertEqual(plan.width_masks["layer_0"]["attention"], (True, True, True, True))
        self.assertEqual(plan.metadata.regime, "width-only")

    def test_width_pruning_can_use_gradient_weighted_importance(self):
        layer = LayerSpec(
            name="layer_0",
            parameter_count=100,
            ffn_weights=(0.1, 0.2, 0.3, 0.4),
            ffn_gradients=(10.0, 1.0, 1.0, 1.0),
            attention_weights=(),
        )
        plan = apply_pruning(
            [layer],
            PruningConfig(width_pruning_ratio=0.25, width_pruning_target="ffn_only"),
        )

        self.assertEqual(plan.width_masks["layer_0"]["ffn"], (True, False, True, True))

    def test_scheduler_trace_is_monotonic_and_reaches_final_ratio(self):
        scheduler = SparsityScheduler(start_ratio=0.0, final_ratio=0.3, warmup_steps=1, total_steps=4)
        plan = apply_pruning(
            layers()[:1],
            PruningConfig(width_pruning_ratio=0.3, scheduler=scheduler),
        )

        self.assertEqual(plan.scheduler_trace[0], 0.0)
        self.assertEqual(plan.scheduler_trace[-1], 0.3)
        self.assertEqual(sorted(plan.scheduler_trace), list(plan.scheduler_trace))

    def test_noop_configuration_preserves_parameters_and_emits_metadata(self):
        plan = apply_pruning(
            layers()[:1],
            PruningConfig(
                calibration_dataset=CalibrationDataset.PILE,
                precision=PrecisionPolicy.BF16,
                experiment_name="exp",
                run_id="run-1",
            ),
            pre_kd_metrics={"tinybench_score": 0.52},
        )

        self.assertEqual(plan.metadata.regime, "no-op")
        self.assertEqual(plan.metadata.parameter_count_before, plan.metadata.parameter_count_after)
        self.assertEqual(plan.metadata.sparsity, 0.0)
        self.assertTrue(plan.metadata.fp8_excluded)
        self.assertEqual(plan.metadata.mlflow_metrics()["pre_kd_tinybench_score"], 0.52)
        self.assertEqual(plan.metadata.mlflow_params()["precision"], "bf16")
        self.assertEqual(plan.metadata.mlflow_params()["layer_selection_strategy"], "activation_norm")

    def test_invalid_edge_configurations_raise(self):
        with self.assertRaises(ValueError):
            apply_pruning(layers()[:1], PruningConfig(depth_pruning_count=1))
        with self.assertRaises(ValueError):
            apply_pruning(layers()[:1], PruningConfig(width_pruning_ratio=0.36))
        with self.assertRaises(ValueError):
            apply_pruning([], PruningConfig())

    def test_artifact_uri_uses_kfp_minio_mlflow_convention(self):
        uri = build_artifact_uri(
            "s3://mlflow/artifacts/slm-optimizer",
            "structured-pruning",
            "run-123",
            "pruned-model",
        )

        self.assertEqual(
            uri,
            "s3://mlflow/artifacts/slm-optimizer/structured-pruning/run-123/pruning/pruned-model",
        )


if __name__ == "__main__":
    unittest.main()
