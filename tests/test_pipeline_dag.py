import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization import (
    DeterministicTrial,
    PipelineTrialConfig,
    TinyBenchmarksCalibration,
    build_optuna_pipeline_objective,
    build_v5_pipeline_dag,
    compile_pipeline_dag,
    parse_vllm_prometheus_metrics,
    run_pipeline_smoke_search,
    run_pipeline_trial,
    sample_search_space,
    write_pipeline_upload_record,
)


class PipelineDAGTests(unittest.TestCase):
    def test_v5_dag_has_typed_components_and_expected_stage_edges(self):
        spec = build_v5_pipeline_dag("optimizer:dev")

        self.assertEqual(spec.version, "v5")
        self.assertEqual(
            tuple(component.name for component in spec.components),
            ("prune", "tinybenchmarks_gate", "kd", "vllm_benchmark", "quality_benchmark", "export"),
        )
        self.assertIn(("tinybenchmarks_gate", "kd"), spec.edges)
        kd_component = next(component for component in spec.components if component.name == "kd")
        self.assertTrue(all(io.type in {"Artifact", "Json"} for io in kd_component.inputs + kd_component.outputs))

    def test_pipeline_dag_compiles_and_writes_versioned_upload_record(self):
        spec = build_v5_pipeline_dag()
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            compiled = compile_pipeline_dag(spec, output_dir)
            upload_record = write_pipeline_upload_record(spec, compiled, output_dir)
            compiled_payload = json.loads(compiled.read_text(encoding="utf-8"))
            upload_payload = json.loads(upload_record.read_text(encoding="utf-8"))

        self.assertEqual(compiled_payload["name"], "slm-optimizer-v5")
        self.assertEqual(upload_payload["pipeline_version"], "v5")
        self.assertEqual(upload_payload["upload_mode"], "versioned-artifact")

    def test_pipeline_trial_runs_full_loop_and_writes_run_scoped_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            params = sample_search_space(DeterministicTrial(1))
            report_path = Path(directory) / "issue-68-trial-pipeline-result.json"
            result = run_pipeline_trial(
                params,
                PipelineTrialConfig(run_id="issue-68-trial", output_dir=Path(directory)),
                pareto_candidate=True,
            )
            report_exists = report_path.exists()

        self.assertEqual(
            result.stages,
            ("prune", "tinybenchmarks_gate", "kd", "vllm_benchmark", "quality_benchmark", "export"),
        )
        self.assertEqual(result.optuna_values, (result.benchmark_score, result.latency_p95))
        self.assertTrue(result.full_lm_eval_ran)
        self.assertIn("/issue-68-trial/pruning/pruned-model", result.artifacts["pruned_model"])
        self.assertIn("/issue-68-trial/kd/student-checkpoint", result.artifacts["kd_student"])
        self.assertIn("objective.benchmark_score", result.metrics)
        self.assertIn("vllm.ttft_p95", result.metrics)
        self.assertTrue(report_exists)

    def test_tinybenchmarks_gate_early_stops_with_irt_corrected_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_pipeline_trial(
                sample_search_space(DeterministicTrial(0)),
                PipelineTrialConfig(
                    run_id="gate-stop",
                    output_dir=Path(directory),
                    tinybench_calibration=TinyBenchmarksCalibration(threshold=0.95),
                ),
            )

        self.assertEqual(result.stages, ("prune", "tinybenchmarks_gate"))
        self.assertIn("tinybenchmarks_gate_below_threshold", result.failure_modes)
        self.assertIn("tinybenchmarks.irt_corrected_score", result.metrics)
        self.assertGreater(result.latency_p95, 0.0)
        self.assertEqual(result.metrics["objective.latency_p95"], result.latency_p95)

    def test_vllm_prometheus_metrics_are_parsed_for_objective_logging(self):
        metrics = parse_vllm_prometheus_metrics(
            """
            vllm:request_prefill_time_seconds_bucket{le="0.1"} 0.10
            vllm:request_prefill_time_seconds_bucket{engine="0",le="0.5",model_name="Qwen/Qwen2-1.5B"} 0.42
            vllm:request_prefill_time_seconds_bucket{le="1.0"} 1.00
            vllm:time_per_output_token_seconds_bucket{le="0.01"} 0.006
            vllm:time_per_output_token_seconds_bucket{engine="0",le="0.05",model_name="Qwen/Qwen2-1.5B"} 0.012
            vllm:time_per_output_token_seconds_bucket{le="0.1"} 0.090
            vllm:generation_tokens_total 128.0
            vllm:num_requests_waiting 3
            """
        )

        self.assertEqual(metrics.ttft_p95, 420.0)
        self.assertEqual(metrics.itl_p95, 12.0)
        self.assertEqual(metrics.tokens_per_second, 128.0)
        self.assertEqual(metrics.queue_depth, 3.0)

    def test_optuna_objective_invokes_pipeline_callable(self):
        with tempfile.TemporaryDirectory() as directory:
            objective = build_optuna_pipeline_objective(
                PipelineTrialConfig(run_id="optuna-callable", output_dir=Path(directory))
            )
            values = objective(DeterministicTrial(2))

        self.assertEqual(len(values), 2)
        self.assertGreater(values[0], 0.0)
        self.assertGreater(values[1], 0.0)

    def test_pipeline_trial_enables_sampled_lrc_loss_config(self):
        with tempfile.TemporaryDirectory() as directory:
            params = sample_search_space(DeterministicTrial(3))
            self.assertEqual(params["kd_loss_config"], "lrc")

            result = run_pipeline_trial(
                params,
                PipelineTrialConfig(run_id="lrc-loss-config", output_dir=Path(directory)),
                pareto_candidate=True,
            )

        self.assertIn("kd", result.stages)
        self.assertNotIn("unsupported_kd_loss_config", result.failure_modes)
        self.assertIn("kd_loss_final", result.metrics)

    def test_pipeline_trial_records_unsupported_kd_loss_config(self):
        with tempfile.TemporaryDirectory() as directory:
            params = sample_search_space(DeterministicTrial(0))
            params["kd_loss_config"] = "unsupported"

            result = run_pipeline_trial(
                params,
                PipelineTrialConfig(run_id="unsupported-loss-config", output_dir=Path(directory)),
            )

        self.assertEqual(result.stages, ("prune", "tinybenchmarks_gate", "kd"))
        self.assertFalse(result.pareto_candidate)
        self.assertIn("unsupported_kd_loss_config", result.failure_modes)
        self.assertGreater(result.latency_p95, 0.0)
        self.assertEqual(result.optuna_values, (result.benchmark_score, result.latency_p95))

    def test_smoke_search_runs_three_pipeline_trials_for_pareto_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            results = run_pipeline_smoke_search(PipelineTrialConfig(run_id="search", output_dir=Path(directory)))

        self.assertEqual(len(results), 3)
        self.assertTrue(all(result.pareto_candidate for result in results))
        self.assertTrue(all(result.full_lm_eval_ran for result in results))


if __name__ == "__main__":
    unittest.main()
