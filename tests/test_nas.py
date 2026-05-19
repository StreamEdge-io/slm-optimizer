import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization import (
    DeterministicTrial,
    NASConfig,
    NASTrial,
    SearchSpaceConfig,
    TrialState,
    compute_pareto_front,
    optuna_objective,
    run_nas_smoke,
    sample_search_space,
)


class OptunaNASTests(unittest.TestCase):
    def test_smoke_study_uses_nsga_ii_postgres_and_multi_objective_directions(self):
        result = run_nas_smoke(
            NASConfig(
                study_name="slm-nas-smoke",
                storage_url="postgresql://$(OPTUNA_POSTGRES_USER):$(OPTUNA_POSTGRES_PASSWORD)@postgresql/optuna",
                population_size=6,
                seed=2026,
            )
        )

        self.assertEqual(result.directions, ("maximize", "minimize"))
        self.assertEqual(result.sampler, "NSGAIISampler")
        self.assertEqual(result.population_size, 6)
        self.assertEqual(result.seed, 2026)
        self.assertTrue(result.storage_url.startswith("postgresql://"))
        self.assertEqual(len(result.completed_trials), 3)
        self.assertGreaterEqual(len(result.pareto_front), 1)

    def test_search_space_covers_pruning_kd_calibration_alignment_runtime_and_quantization(self):
        params = sample_search_space(DeterministicTrial(1))

        self.assertIn("width_pruning_ratio", params)
        self.assertIn("depth_pruning_count", params)
        self.assertIn("kd_temperature", params)
        self.assertIn("kd_alpha", params)
        self.assertIn("kd_loss_config", params)
        self.assertIn("calibration_dataset", params)
        self.assertIn("layer_alignment", params)
        self.assertIn("runtime_batch_size", params)
        self.assertIn("quantization", params)
        self.assertIn("precision", params)
        self.assertNotEqual(params["quantization"], "fp8")

    def test_fp8_is_explicitly_deferred_from_development_search(self):
        with self.assertRaises(ValueError):
            sample_search_space(
                DeterministicTrial(0),
                SearchSpaceConfig(quantization=("none", "fp8")),
            )

    def test_failed_trials_are_recorded_without_corrupting_pareto_front(self):
        result = run_nas_smoke(completed_trials=3, include_failed_trial=True)

        self.assertEqual(len(result.failed_trials), 1)
        self.assertEqual(result.failed_trials[0].state, TrialState.FAIL)
        self.assertEqual(len(result.completed_trials), 3)
        self.assertTrue(all(point.trial_number != result.failed_trials[0].number for point in result.pareto_front))
        self.assertEqual(result.mlflow_metrics()["nas_failed_trials"], 1.0)

    def test_pareto_front_keeps_non_dominated_latency_accuracy_points(self):
        front = compute_pareto_front(
            (
                NASTrial(number=0, params={}, benchmark_score=0.90, latency_p95=120.0),
                NASTrial(number=1, params={}, benchmark_score=0.92, latency_p95=118.0),
                NASTrial(number=2, params={}, benchmark_score=0.95, latency_p95=130.0),
                NASTrial(number=3, params={}, benchmark_score=0.88, latency_p95=110.0),
            )
        )

        self.assertEqual({point.trial_number for point in front}, {1, 2, 3})

    def test_pareto_data_exports_dashboard_records(self):
        result = run_nas_smoke(NASConfig(study_name="dashboard-smoke", run_id="run-57"))

        self.assertGreaterEqual(len(result.dashboard_records), 1)
        first = result.dashboard_records[0]
        self.assertEqual(first["study_name"], "dashboard-smoke")
        self.assertIn("benchmark_score", first)
        self.assertIn("latency_p95", first)
        self.assertIn("artifact_uri", first)
        self.assertIn("params", first)

    def test_objective_wrapper_returns_optuna_multi_objective_tuple(self):
        values = optuna_objective(
            DeterministicTrial(2),
            lambda params: (0.94, 123.4),
        )

        self.assertEqual(values, (0.94, 123.4))


if __name__ == "__main__":
    unittest.main()
