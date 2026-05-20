import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization.qwen_multi_objective import (
    QwenMultiObjectiveConfig,
    QwenMultiObjectiveSearchSpace,
    run_qwen_multi_objective_optimization,
    sample_qwen_multi_objective_params,
)
from slm_optimizer.optimization.qwen_tinybenchmarks import TinyBenchmarksReport, TinyBenchmarksTaskScore


class FakeTrial:
    def __init__(self):
        self.number = 3

    def suggest_int(self, name, low, high):
        return high

    def suggest_categorical(self, name, choices):
        return choices[0]


class QwenMultiObjectiveTests(unittest.TestCase):
    def test_samples_qwen_trial_parameters(self):
        params = sample_qwen_multi_objective_params(
            FakeTrial(),
            QwenMultiObjectiveSearchSpace(depth_layer_min=20, depth_layer_max=24, width_keep_ratios=(1.0,)),
        )

        self.assertEqual(params["depth_layer"], 24)
        self.assertEqual(params["width_keep_ratio"], 1.0)
        self.assertEqual(params["width_targets"], ("self_attn", "mlp"))

    def test_deterministic_smoke_writes_pareto_artifacts_and_objectives(self):
        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.75,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.75, metrics={"acc,none": 0.75}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        quality_result = types.SimpleNamespace(failure_modes=(), accepted_count=1)
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/candidate"), artifact_uri="s3://candidate")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_candidate = types.SimpleNamespace(
            latency_p95_seconds=0.42,
            tokens_per_second=80.0,
            quality={"loss_regression": 0.01},
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=quality_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=2,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            report_path = Path(directory) / "qwen-multi-objective-report.json"
            pareto_path = Path(directory) / "qwen-pareto-front.json"
            report_written = report_path.exists()
            pareto_written = pareto_path.exists()

        self.assertEqual(report.completed_count, 2)
        self.assertEqual(report.trials[0].benchmark_score, 0.75)
        self.assertEqual(report.trials[0].latency_p95_seconds, 0.42)
        self.assertTrue(report_written)
        self.assertTrue(pareto_written)

    def test_failed_trial_records_dominated_objectives(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            side_effect=RuntimeError("cuda_unavailable"),
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cuda",
                    trial_count=1,
                    use_optuna=False,
                )
            )

        self.assertEqual(report.failed_count, 1)
        self.assertEqual(report.trials[0].benchmark_score, 0.0)
        self.assertGreater(report.trials[0].latency_p95_seconds, 1000.0)
        self.assertIn("cuda_unavailable", report.trials[0].failure_modes[0])

    def test_optuna_path_creates_nsga_ii_study_with_multi_objective_directions(self):
        class FakeSampler:
            def __init__(self, population_size, seed):
                self.population_size = population_size
                self.seed = seed

        class FakeStudy:
            def __init__(self):
                self.objectives = []

            def optimize(self, objective, n_trials):
                for number in range(n_trials):
                    trial = FakeTrial()
                    trial.number = number
                    self.objectives.append(objective(trial))

        fake_study = FakeStudy()
        fake_optuna = types.SimpleNamespace(
            samplers=types.SimpleNamespace(NSGAIISampler=FakeSampler),
            create_study=mock.MagicMock(return_value=fake_study),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"optuna": fake_optuna}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial",
            side_effect=[
                types.SimpleNamespace(
                    trial_number=0,
                    candidate_id="trial-0",
                    params={"depth_layer": 20},
                    benchmark_score=0.8,
                    latency_p95_seconds=0.5,
                    state="COMPLETE",
                    pareto_candidate=False,
                    artifact_uri="s3://candidate",
                    metrics={},
                    failure_modes=(),
                )
            ],
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(run_id="multi", output_dir=Path(directory), trial_count=1, use_optuna=True)
            )

        fake_optuna.create_study.assert_called_once()
        kwargs = fake_optuna.create_study.call_args.kwargs
        self.assertEqual(kwargs["directions"], ["maximize", "minimize"])
        self.assertEqual(fake_study.objectives, [(0.8, 0.5)])
        self.assertEqual(report.completed_count, 1)


if __name__ == "__main__":
    unittest.main()
