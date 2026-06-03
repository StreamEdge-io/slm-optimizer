import sys
import tempfile
import types
import unittest
import json
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization.qwen_multi_objective import (
    MATERIALIZATION_POLICY_LEAN,
    MATERIALIZATION_POLICY_PER_TRIAL,
    QwenMultiObjectiveConfig,
    QwenMultiObjectiveReport,
    QwenMultiObjectiveSearchSpace,
    QwenMultiObjectiveTrialResult,
    _log_report_summary_to_mlflow,
    _prometheus_metrics,
    _select_finalist_trial_numbers,
    main,
    run_qwen_multi_objective_optimization,
    run_qwen_multi_objective_trial,
    sample_qwen_multi_objective_params,
)
from slm_optimizer.optimization.qwen_tinybenchmarks import TinyBenchmarksReport, TinyBenchmarksTaskScore


class FakeTrial:
    def __init__(self, categorical_index=0):
        self.number = 3
        self.params = {}
        self.categorical_index = categorical_index

    def suggest_int(self, name, low, high):
        self.params[name] = high
        return high

    def suggest_categorical(self, name, choices):
        value = choices[self.categorical_index % len(choices)]
        self.params[name] = value
        return value


def fake_quality_report(loss_regression: float, *, search_latency: float | None = None):
    search_latency = search_latency if search_latency is not None else 0.1 + loss_regression
    return types.SimpleNamespace(
        failure_modes=(),
        accepted_count=1,
        wall_clock_seconds=1.0 + loss_regression,
        candidates=(
            types.SimpleNamespace(
                accepted=True,
                loss_regression=loss_regression,
                heldout_loss=1.0 + loss_regression,
                perplexity=2.8,
                search_latency_p50_seconds=search_latency,
                search_latency_p95_seconds=search_latency,
                search_tokens_per_second=100.0,
                search_benchmark_iterations=3,
                search_benchmark_warmup_iterations=1,
            ),
        ),
    )


class QwenMultiObjectiveTests(unittest.TestCase):
    def test_samples_qwen_trial_parameters(self):
        params = sample_qwen_multi_objective_params(
            FakeTrial(),
            QwenMultiObjectiveSearchSpace(depth_layer_min=20, depth_layer_max=24, width_keep_ratios=(1.0,)),
        )

        self.assertEqual(params["depth_layers"], "20")
        self.assertEqual(params["width_keep_ratio"], 1.0)
        self.assertEqual(params["width_targets"], ("self_attn", "mlp"))

    def test_samples_one_layer_and_multi_layer_depth_recipes_as_canonical_params(self):
        search_space = QwenMultiObjectiveSearchSpace(
            depth_layer_min=20,
            depth_layer_max=24,
            depth_layer_choices=((20,), (20, 21), (21, 23)),
            width_keep_ratios=(1.0,),
        )

        one_layer = sample_qwen_multi_objective_params(FakeTrial(categorical_index=0), search_space)
        multi_layer = sample_qwen_multi_objective_params(FakeTrial(categorical_index=1), search_space)

        self.assertEqual(one_layer["depth_layers"], "20")
        self.assertEqual(multi_layer["depth_layers"], "20,21")

    def test_invalid_depth_recipe_config_fails_before_objective_evaluation(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial"
        ) as run_trial_mock:
            with self.assertRaisesRegex(ValueError, "canonical ascending"):
                run_qwen_multi_objective_optimization(
                    QwenMultiObjectiveConfig(
                        run_id="multi",
                        output_dir=Path(directory),
                        trial_count=1,
                        use_optuna=False,
                        search_space=QwenMultiObjectiveSearchSpace(
                            depth_layer_min=20,
                            depth_layer_max=22,
                            depth_layer_choices=((21, 20),),
                        ),
                    )
                )

        run_trial_mock.assert_not_called()

    def test_explicit_empty_depth_recipe_config_fails_before_objective_evaluation(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial"
        ) as run_trial_mock:
            with self.assertRaisesRegex(ValueError, "depth_layer_choices cannot be empty"):
                run_qwen_multi_objective_optimization(
                    QwenMultiObjectiveConfig(
                        run_id="multi",
                        output_dir=Path(directory),
                        trial_count=1,
                        use_optuna=False,
                        search_space=QwenMultiObjectiveSearchSpace(
                            depth_layer_min=20,
                            depth_layer_max=22,
                            depth_layer_choices=(),
                        ),
                    )
                )

        run_trial_mock.assert_not_called()

    def test_trial_params_match_evaluated_recipe_exactly(self):
        quality_result = fake_quality_report(0.01)
        params = {
            "depth_layers": "20,21",
            "width_keep_ratio": 1.0,
            "width_targets": ("self_attn", "mlp"),
        }

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            return_value=quality_result,
        ) as quality_mock:
            result = run_qwen_multi_objective_trial(
                0,
                params,
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=1,
                ),
            )

        evaluated_candidate = quality_mock.call_args.args[0].candidates[0]
        self.assertEqual(result.params, params)
        self.assertEqual(result.recipe["pruning"]["depth_layers"], [20, 21])
        self.assertEqual(evaluated_candidate.depth_layers, (20, 21))
        self.assertEqual(result.recipe["recipe_key"], '{"depth_layers":"20,21","width_keep_ratio":1.0,"width_targets":["self_attn","mlp"]}')

    def test_free_disk_guard_fails_early_with_diagnostic_report(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective._free_disk_gb",
            return_value=12.5,
        ):
            with self.assertRaisesRegex(RuntimeError, "free_disk_below_threshold"):
                run_qwen_multi_objective_optimization(
                    QwenMultiObjectiveConfig(
                        run_id="disk-guard",
                        output_dir=Path(directory),
                        device="cpu",
                        trial_count=1,
                        use_optuna=False,
                        min_free_disk_gb=50.0,
                    )
                )
            payload = json.loads((Path(directory) / "qwen-disk-guard-failure.json").read_text(encoding="utf-8"))

        self.assertEqual(payload["free_disk_gb"], 12.5)
        self.assertEqual(payload["min_free_disk_gb"], 50.0)
        self.assertEqual(payload["failure_mode"], "free_disk_below_threshold")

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

        quality_result = fake_quality_report(0.01)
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
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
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
        self.assertEqual(report.materialization_policy, MATERIALIZATION_POLICY_PER_TRIAL)
        self.assertEqual(report.trials[0].materialization_policy, MATERIALIZATION_POLICY_PER_TRIAL)
        self.assertTrue(report_written)
        self.assertTrue(pareto_written)

    def test_default_lean_policy_materializes_only_finalists_after_search(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.02, 0.03)]
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/finalist"), artifact_uri="s3://finalist")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_candidate = types.SimpleNamespace(
            latency_p95_seconds=0.33,
            tokens_per_second=90.0,
            quality={"loss_regression": 0.01},
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.82,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.82, metrics={"acc,none": 0.82}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            side_effect=quality_results,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ) as materialize_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ) as benchmark_mock:
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=1,
                    latency_calibration_enabled=False,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )

        self.assertEqual(materialize_mock.call_count, 2)
        self.assertEqual(benchmark_mock.call_count, 2)
        self.assertEqual(report.materialization_policy, MATERIALIZATION_POLICY_LEAN)
        self.assertEqual(report.completed_count, 3)
        finalists = [trial for trial in report.trials if trial.finalist_candidate]
        non_finalists = [trial for trial in report.trials if not trial.finalist_candidate]
        self.assertEqual(len(finalists), 2)
        self.assertTrue(all(trial.materialized for trial in finalists))
        self.assertTrue(all(trial.artifact_uri == "s3://finalist" for trial in finalists))
        self.assertTrue(all(trial.benchmark_score == 0.82 for trial in finalists))
        self.assertTrue(all(trial.latency_p95_seconds == 0.33 for trial in finalists))
        self.assertTrue(all(trial.artifact_uri is None for trial in non_finalists))
        self.assertTrue(all(not trial.materialized for trial in non_finalists))
        self.assertIn("pruning", non_finalists[0].recipe)
        self.assertEqual(non_finalists[0].recipe["base_model_id"], "Qwen/Qwen2-1.5B")
        self.assertEqual(non_finalists[0].metrics["materialization.skipped_per_trial"], 1.0)
        self.assertEqual(non_finalists[0].metrics["objective.benchmark_score"], 0.97)

    def test_lean_policy_proxy_score_prevents_every_trial_becoming_pareto(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.03, 0.05)]
        manifest = types.SimpleNamespace(candidate_dir=Path("/tmp/finalist"), artifact_uri="s3://finalist")
        materialization_result = types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))
        benchmark_candidate = types.SimpleNamespace(
            latency_p95_seconds=0.29,
            tokens_per_second=95.0,
            quality={"loss_regression": 0.01},
        )
        benchmark_result = types.SimpleNamespace(failed_count=0, candidates=(benchmark_candidate,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.83,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.83, metrics={"acc,none": 0.83}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            side_effect=quality_results,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            return_value=materialization_result,
        ) as materialize_mock, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            return_value=benchmark_result,
        ) as benchmark_mock:
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=1,
                    latency_calibration_enabled=False,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )

        self.assertEqual(materialize_mock.call_count, 2)
        self.assertEqual(benchmark_mock.call_count, 2)
        finalists = [trial for trial in report.trials if trial.finalist_candidate]
        non_finalists = [trial for trial in report.trials if not trial.finalist_candidate]
        self.assertEqual(len(finalists), 2)
        self.assertEqual(
            sorted(trial.metrics["quality.proxy_score"] for trial in finalists),
            [0.97, 0.99],
        )
        self.assertTrue(all(trial.benchmark_score == 0.83 for trial in finalists))
        self.assertEqual(len(non_finalists), 1)
        self.assertEqual(non_finalists[0].metrics["quality.proxy_score"], 0.95)
        self.assertEqual(report.pareto_count, 1)

    def test_latency_calibration_defaults_to_finalists_then_non_finalists_and_cleans_artifacts(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.02, 0.03)]
        materialization_dirs = []

        def fake_materialize(config):
            materialization_dirs.append(config.output_dir)
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.8,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.8, metrics={"acc,none": 0.8}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_results = [
            types.SimpleNamespace(
                failed_count=0,
                candidates=(
                    types.SimpleNamespace(
                        latency_p95_seconds=latency,
                        tokens_per_second=100.0,
                        quality={"loss_regression": 0.01},
                    ),
                ),
            )
            for latency in (0.25, 0.4)
        ]

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            side_effect=quality_results,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            side_effect=benchmark_results,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=0,
                    latency_calibration_count=2,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            finalist_dirs = [path for path in materialization_dirs if path.name == "finalist-materialization"]
            calibration_dirs = [path for path in materialization_dirs if path.name == "calibration-materialization"]
            finalist_dir_exists = finalist_dirs[0].exists()
            calibration_dir_exists = calibration_dirs[0].exists()

        calibrated = [trial for trial in report.trials if "deployment.latency_p95_seconds" in trial.metrics]
        finalists = [trial for trial in report.trials if trial.finalist_candidate]
        non_finalist_calibrated = [trial for trial in calibrated if not trial.finalist_candidate]
        self.assertEqual(len(calibrated), 2)
        self.assertEqual(len(finalists), 1)
        self.assertEqual(len(non_finalist_calibrated), 1)
        self.assertTrue(finalists[0].materialized)
        self.assertFalse(non_finalist_calibrated[0].materialized)
        self.assertIsNone(non_finalist_calibrated[0].artifact_uri)
        self.assertIn("latency.calibration.search_to_deployment_error_seconds", finalists[0].metrics)
        self.assertIn("latency.calibration.search_to_deployment_rank_correlation", finalists[0].metrics)
        self.assertTrue(finalist_dir_exists)
        self.assertFalse(calibration_dir_exists)

    def test_latency_calibration_failure_clears_non_finalist_artifact_state(self):
        quality_results = [fake_quality_report(loss_regression) for loss_regression in (0.01, 0.02, 0.03)]
        materialization_dirs = []

        def fake_materialize(config):
            materialization_dirs.append(config.output_dir)
            candidate_dir = config.output_dir / "candidate"
            candidate_dir.mkdir(parents=True)
            manifest = types.SimpleNamespace(candidate_dir=candidate_dir, artifact_uri=f"s3://{config.run_id}")
            return types.SimpleNamespace(materialized_count=1, skipped_candidates=(), candidates=(manifest,))

        def fake_tinybenchmarks(config):
            return TinyBenchmarksReport(
                run_id=config.run_id,
                model_path=config.model_path,
                tasks=config.tasks,
                benchmark_score=0.8,
                task_scores=(TinyBenchmarksTaskScore(task="tinyMMLU", score=0.8, metrics={"acc,none": 0.8}),),
                raw_results_path=str(config.output_dir / "raw.json"),
            )

        benchmark_results = [
            types.SimpleNamespace(
                failed_count=0,
                candidates=(
                    types.SimpleNamespace(
                        latency_p95_seconds=0.25,
                        tokens_per_second=100.0,
                        quality={"loss_regression": 0.01},
                    ),
                ),
            ),
            types.SimpleNamespace(
                failed_count=1,
                candidates=(types.SimpleNamespace(failure_modes=("benchmark_failed",)),),
            ),
        ]

        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_quality_search",
            side_effect=quality_results,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.materialize_qwen_candidates",
            side_effect=fake_materialize,
        ), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.benchmark_qwen_candidates",
            side_effect=benchmark_results,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    device="cpu",
                    trial_count=3,
                    finalist_top_k=0,
                    latency_calibration_count=2,
                    use_optuna=False,
                ),
                tinybenchmarks_runner=fake_tinybenchmarks,
            )
            calibration_dirs = [path for path in materialization_dirs if path.name == "calibration-materialization"]
            calibration_dir_exists = calibration_dirs[0].exists()

        non_finalist_calibrated = [
            trial for trial in report.trials if not trial.finalist_candidate and "latency.calibration_sample" in trial.metrics
        ]
        self.assertEqual(len(non_finalist_calibrated), 1)
        self.assertEqual(non_finalist_calibrated[0].state, "FAIL")
        self.assertFalse(non_finalist_calibrated[0].materialized)
        self.assertIsNone(non_finalist_calibrated[0].artifact_uri)
        self.assertEqual(non_finalist_calibrated[0].metrics["materialization.retained_artifact"], 0.0)
        self.assertIn("benchmark_failed", non_finalist_calibrated[0].failure_modes[0])
        self.assertFalse(calibration_dir_exists)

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
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    finalist_candidate=False,
                    materialized=True,
                    artifact_uri="s3://candidate",
                    recipe={"candidate_id": "trial-0"},
                    metrics={},
                    failure_modes=(),
                )
            ],
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    trial_count=1,
                    use_optuna=True,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                )
            )

        fake_optuna.create_study.assert_called_once()
        kwargs = fake_optuna.create_study.call_args.kwargs
        self.assertEqual(kwargs["directions"], ["maximize", "minimize"])
        self.assertEqual(fake_study.objectives, [(0.8, 0.5)])
        self.assertEqual(report.completed_count, 1)

    def test_optuna_duplicate_recipe_is_pruned_without_evaluating_replacement(self):
        class FakeTrialPruned(Exception):
            pass

        class FakeSampler:
            def __init__(self, population_size, seed):
                self.population_size = population_size
                self.seed = seed

        class DuplicateTrial(FakeTrial):
            def __init__(self, number):
                super().__init__(categorical_index=0)
                self.number = number

        class FakeStudy:
            def optimize(self, objective, n_trials):
                for number in range(n_trials):
                    try:
                        objective(DuplicateTrial(number))
                    except FakeTrialPruned:
                        continue

        fake_optuna = types.SimpleNamespace(
            TrialPruned=FakeTrialPruned,
            samplers=types.SimpleNamespace(NSGAIISampler=FakeSampler),
            create_study=mock.MagicMock(return_value=FakeStudy()),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"optuna": fake_optuna}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial",
            return_value=types.SimpleNamespace(
                trial_number=0,
                candidate_id="trial-0",
                params={"depth_layers": "20", "width_keep_ratio": 1.0, "width_targets": ("self_attn", "mlp")},
                benchmark_score=0.8,
                latency_p95_seconds=0.5,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                finalist_candidate=False,
                materialized=True,
                artifact_uri="s3://candidate",
                recipe={"candidate_id": "trial-0"},
                metrics={},
                failure_modes=(),
            ),
        ) as run_trial_mock:
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    trial_count=2,
                    use_optuna=True,
                    search_space=QwenMultiObjectiveSearchSpace(
                        depth_layer_min=20,
                        depth_layer_max=20,
                        depth_layer_choices=((20,),),
                    ),
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                )
            )

        self.assertEqual(run_trial_mock.call_count, 1)
        self.assertEqual(report.trial_count, 2)
        self.assertEqual(report.failed_count, 1)
        pruned = [trial for trial in report.trials if trial.state == "PRUNED"]
        self.assertEqual(len(pruned), 1)
        self.assertIn("duplicate_recipe", pruned[0].failure_modes[0])

    def test_optuna_sampling_value_error_is_not_pruned(self):
        class FakeTrialPruned(Exception):
            pass

        class FakeSampler:
            def __init__(self, population_size, seed):
                self.population_size = population_size
                self.seed = seed

        class FakeStudy:
            def optimize(self, objective, n_trials):
                objective(FakeTrial())

        fake_optuna = types.SimpleNamespace(
            TrialPruned=FakeTrialPruned,
            samplers=types.SimpleNamespace(NSGAIISampler=FakeSampler),
            create_study=mock.MagicMock(return_value=FakeStudy()),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"optuna": fake_optuna}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.sample_qwen_multi_objective_params",
            side_effect=ValueError("invalid categorical space"),
        ), mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial") as run_trial_mock:
            with self.assertRaisesRegex(ValueError, "invalid categorical space"):
                run_qwen_multi_objective_optimization(
                    QwenMultiObjectiveConfig(
                        run_id="multi",
                        output_dir=Path(directory),
                        trial_count=1,
                        use_optuna=True,
                        materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                    )
                )

        run_trial_mock.assert_not_called()

    def test_finalists_include_pareto_and_top_quality_candidates(self):
        trial_results = [
            types.SimpleNamespace(
                trial_number=0,
                candidate_id="slow-good",
                params={"depth_layer": 20},
                benchmark_score=0.9,
                latency_p95_seconds=10.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                finalist_candidate=False,
                materialized=False,
                artifact_uri=None,
                recipe={"candidate_id": "slow-good"},
                metrics={"quality.proxy_score": 0.9},
                failure_modes=(),
            ),
            types.SimpleNamespace(
                trial_number=1,
                candidate_id="fast-ok",
                params={"depth_layer": 21},
                benchmark_score=0.8,
                latency_p95_seconds=1.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                finalist_candidate=False,
                materialized=False,
                artifact_uri=None,
                recipe={"candidate_id": "fast-ok"},
                metrics={"quality.proxy_score": 0.8},
                failure_modes=(),
            ),
            types.SimpleNamespace(
                trial_number=2,
                candidate_id="dominated",
                params={"depth_layer": 22},
                benchmark_score=0.7,
                latency_p95_seconds=9.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                finalist_candidate=False,
                materialized=False,
                artifact_uri=None,
                recipe={"candidate_id": "dominated"},
                metrics={"quality.proxy_score": 0.7},
                failure_modes=(),
            ),
        ]

        class FakeSampler:
            def __init__(self, population_size, seed):
                self.population_size = population_size
                self.seed = seed

        class FakeStudy:
            def optimize(self, objective, n_trials):
                for number in range(n_trials):
                    trial = FakeTrial(categorical_index=number)
                    trial.number = number
                    objective(trial)

        fake_optuna = types.SimpleNamespace(
            samplers=types.SimpleNamespace(NSGAIISampler=FakeSampler),
            create_study=mock.MagicMock(return_value=FakeStudy()),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"optuna": fake_optuna}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_trial",
            side_effect=trial_results,
        ):
            report = run_qwen_multi_objective_optimization(
                QwenMultiObjectiveConfig(
                    run_id="multi",
                    output_dir=Path(directory),
                    trial_count=3,
                    finalist_top_k=1,
                    use_optuna=True,
                    materialization_policy=MATERIALIZATION_POLICY_PER_TRIAL,
                )
            )

        finalists = {trial.candidate_id for trial in report.trials if trial.finalist_candidate}
        self.assertEqual(finalists, {"slow-good", "fast-ok", "dominated"})
        self.assertEqual(report.finalist_top_k, 1)

    def test_finalist_top_k_adds_non_pareto_budget_after_pareto_trials(self):
        trial_results = [
            QwenMultiObjectiveTrialResult(
                trial_number=0,
                candidate_id="pareto-best-quality",
                params={},
                benchmark_score=0.99,
                latency_p95_seconds=5.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.99},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=1,
                candidate_id="pareto-best-latency",
                params={},
                benchmark_score=0.8,
                latency_p95_seconds=1.0,
                state="COMPLETE",
                pareto_candidate=True,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.8},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=2,
                candidate_id="additional-quality-finalist",
                params={},
                benchmark_score=0.95,
                latency_p95_seconds=6.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.95},
            ),
            QwenMultiObjectiveTrialResult(
                trial_number=3,
                candidate_id="dominated",
                params={},
                benchmark_score=0.7,
                latency_p95_seconds=8.0,
                state="COMPLETE",
                pareto_candidate=False,
                materialization_policy=MATERIALIZATION_POLICY_LEAN,
                metrics={"quality.proxy_score": 0.7},
            ),
        ]

        finalists = _select_finalist_trial_numbers(trial_results, {0, 1}, finalist_top_k=1)

        self.assertEqual(finalists, {0, 1, 2})

    def test_cli_materialization_policy_defaults_from_environment(self):
        with mock.patch.dict("os.environ", {"SLM_QWEN_MATERIALIZATION_POLICY": MATERIALIZATION_POLICY_PER_TRIAL}), mock.patch(
            "slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization"
        ) as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(["--run-id", "env-policy", "--deterministic-smoke"])

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertEqual(config.materialization_policy, MATERIALIZATION_POLICY_PER_TRIAL)

    def test_cli_latency_calibration_can_be_disabled_and_count_configured(self):
        with mock.patch("slm_optimizer.optimization.qwen_multi_objective.run_qwen_multi_objective_optimization") as run_mock:
            run_mock.return_value = types.SimpleNamespace(failed_count=0, to_dict=lambda: {"ok": True})
            exit_code = main(
                [
                    "--run-id",
                    "calibration",
                    "--deterministic-smoke",
                    "--disable-latency-calibration",
                    "--latency-calibration-count",
                    "5",
                    "--min-free-disk-gb",
                    "12.5",
                ]
            )

        self.assertEqual(exit_code, 0)
        config = run_mock.call_args.args[0]
        self.assertFalse(config.latency_calibration_enabled)
        self.assertEqual(config.latency_calibration_count, 5)
        self.assertEqual(config.min_free_disk_gb, 12.5)

    def test_summary_mlflow_and_prometheus_metrics_include_lean_state(self):
        trial = QwenMultiObjectiveTrialResult(
            trial_number=0,
            candidate_id="trial-0",
            params={"depth_layer": 20},
            benchmark_score=0.8,
            latency_p95_seconds=0.25,
            state="COMPLETE",
            pareto_candidate=True,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_candidate=True,
            materialized=True,
            artifact_uri="s3://candidate",
            recipe={"candidate_id": "trial-0"},
            metrics={
                "search.latency_p95_seconds": 0.1,
                "deployment.latency_p95_seconds": 0.25,
                "materialization.retained_artifact": 1.0,
            },
        )
        report = QwenMultiObjectiveReport(
            run_id="summary",
            study_name="summary",
            directions=("maximize", "minimize"),
            trial_count=1,
            completed_count=1,
            failed_count=0,
            pareto_count=1,
            wall_clock_seconds=1.0,
            materialization_policy=MATERIALIZATION_POLICY_LEAN,
            finalist_top_k=3,
            latency_calibration_enabled=True,
            latency_calibration_count=3,
            min_free_disk_gb=50.0,
            trials=(trial,),
        )
        fake_run = mock.MagicMock()
        fake_run.__enter__.return_value = fake_run
        fake_mlflow = types.SimpleNamespace(
            set_tracking_uri=mock.MagicMock(),
            set_experiment=mock.MagicMock(),
            start_run=mock.MagicMock(return_value=fake_run),
            log_params=mock.MagicMock(),
            log_metrics=mock.MagicMock(),
            set_tags=mock.MagicMock(),
        )

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"mlflow": fake_mlflow}):
            _log_report_summary_to_mlflow(
                QwenMultiObjectiveConfig(
                    run_id="summary",
                    output_dir=Path(directory),
                    mlflow_tracking_uri="http://mlflow",
                ),
                report,
            )
            prometheus = _prometheus_metrics(Path(directory), report)

        params = fake_mlflow.log_params.call_args.args[0]
        metrics = fake_mlflow.log_metrics.call_args.args[0]
        self.assertEqual(params["trial.0.finalist_candidate"], "true")
        self.assertEqual(params["trial.0.materialized"], "true")
        self.assertEqual(params["trial.0.artifact_uri"], "s3://candidate")
        self.assertEqual(metrics["summary.finalist_count"], 1.0)
        self.assertIn("slm_qwen_optimizer_trial_deployment_latency_p95_seconds", prometheus)
        self.assertIn("slm_qwen_optimizer_disk_free_gb", prometheus)


if __name__ == "__main__":
    unittest.main()
