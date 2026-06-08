import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization.qwen_tinybenchmarks import (
    TinyBenchmarksConfig,
    build_tinybenchmarks_command,
    parse_tinybenchmarks_results,
    run_tinybenchmarks,
    _runtime_observations,
    _resolve_results_path,
)


class QwenTinyBenchmarksTests(unittest.TestCase):
    def test_builds_lm_eval_command_for_tinybenchmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            config = TinyBenchmarksConfig(
                run_id="tinybench",
                model_path="/tmp/candidate",
                output_dir=Path(directory),
                tasks=("tinyMMLU", "tinyHellaswag"),
                device="cuda",
                limit=10,
                generation_max_tokens=128,
            )
            command = build_tinybenchmarks_command(config, Path(directory) / "raw.json")

        self.assertEqual(command[1:4], ["-m", "lm_eval", "run"])
        self.assertIn("--tasks", command)
        self.assertIn("tinyMMLU,tinyHellaswag", command)
        model_args = command[command.index("--model_args") + 1]
        self.assertIn("pretrained=/tmp/candidate", model_args)
        self.assertIn("local_files_only=True", model_args)
        self.assertIn("dtype=float16", model_args)
        self.assertIn("--limit", command)
        self.assertIn("--gen_kwargs", command)
        self.assertIn("max_gen_toks=128", command)

    def test_tinybenchmarks_dtype_can_use_default_or_operator_override(self):
        with tempfile.TemporaryDirectory() as directory:
            command = build_tinybenchmarks_command(
                TinyBenchmarksConfig(
                    run_id="tinybench",
                    model_path="/tmp/candidate",
                    output_dir=Path(directory),
                    torch_dtype="default",
                    extra_model_args={"dtype": "bfloat16"},
                ),
                Path(directory) / "raw.json",
            )

        model_args = command[command.index("--model_args") + 1]
        self.assertIn("dtype=bfloat16", model_args)
        self.assertNotIn("dtype=default", model_args)

    def test_auto_device_dtype_follows_cuda_availability(self):
        class FakeCuda:
            def __init__(self, available):
                self._available = available

            def is_available(self):
                return self._available

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            sys.modules,
            {"torch": type("FakeTorch", (), {"cuda": FakeCuda(False)})},
        ):
            command = build_tinybenchmarks_command(
                TinyBenchmarksConfig(
                    run_id="tinybench",
                    model_path="/tmp/candidate",
                    output_dir=Path(directory),
                    device="auto",
                ),
                Path(directory) / "raw.json",
            )
            model_args = command[command.index("--model_args") + 1]
            self.assertIn("dtype=float32", model_args)

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(
            sys.modules,
            {"torch": type("FakeTorch", (), {"cuda": FakeCuda(True)})},
        ):
            command = build_tinybenchmarks_command(
                TinyBenchmarksConfig(
                    run_id="tinybench",
                    model_path="/tmp/candidate",
                    output_dir=Path(directory),
                    device="auto",
                ),
                Path(directory) / "raw.json",
            )
            model_args = command[command.index("--model_args") + 1]
            self.assertIn("dtype=float16", model_args)

    def test_parses_tinybenchmarks_scores_and_mlflow_metrics(self):
        payload = {
            "results": {
                "tinyMMLU": {"irt_score,none": 0.61, "irt_score_stderr,none": 0.01, "acc,none": 0.58},
                "tinyHellaswag": {"acc_norm,none": 0.72},
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            report = parse_tinybenchmarks_results(
                payload,
                TinyBenchmarksConfig(
                    run_id="tinybench",
                    model_path="/tmp/candidate",
                    output_dir=Path(directory),
                    tasks=("tinyMMLU", "tinyHellaswag"),
                ),
                Path(directory) / "raw.json",
                wall_clock_seconds=12.3456789,
                stdout_path=Path(directory) / "stdout.log",
                stderr_path=Path(directory) / "stderr.log",
            )

        self.assertEqual(report.benchmark_score, 0.665)
        self.assertEqual(report.wall_clock_seconds, 12.345679)
        self.assertEqual(report.requested_torch_dtype, "auto")
        self.assertEqual(report.resolved_torch_dtype, "float16")
        self.assertEqual(report.to_dict()["resolved_torch_dtype"], "float16")
        self.assertTrue(report.stdout_path.endswith("stdout.log"))
        self.assertTrue(report.stderr_path.endswith("stderr.log"))
        self.assertEqual(len(report.task_scores), 2)
        metrics = report.mlflow_metrics()
        self.assertEqual(metrics["objective.benchmark_score"], 0.665)
        self.assertEqual(metrics["tinybenchmarks.wall_clock_seconds"], 12.345679)
        self.assertIn("tinybenchmarks.tinymmlu.score", metrics)
        self.assertNotIn("tinybenchmarks.tinymmlu.irt_score_stderr_none", metrics)

    def test_parses_total_eval_time_and_runtime_observations(self):
        payload = {
            "total_evaluation_time_seconds": 42.75,
            "results": {
                "tinyGSM8k": {"exact_match,none": 0.33},
            },
        }
        observations = _runtime_observations(
            "Running generate_until requests: 100%|##########| 100/100 [53:15<00:00, 31.96s/it]\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            report = parse_tinybenchmarks_results(
                payload,
                TinyBenchmarksConfig(
                    run_id="tinybench",
                    model_path="/tmp/candidate",
                    output_dir=Path(directory),
                    tasks=("tinyGSM8k",),
                ),
                Path(directory) / "raw.json",
                runtime_observations=observations,
            )

        self.assertEqual(report.raw_total_evaluation_time_seconds, 42.75)
        self.assertEqual(report.runtime_observations[0]["operation"], "Running generate_until")
        self.assertEqual(report.runtime_observations[0]["completed_items"], 100)
        self.assertEqual(report.runtime_observations[0]["seconds_per_item"], 31.96)

    def test_uses_requested_group_score_instead_of_averaging_flat_results(self):
        payload = {
            "results": {
                "tinyMMLU": {"acc_norm,none": 0.6},
                "tinyHellaswag": {"acc_norm,none": 0.2},
            },
            "groups": {
                "tinyBenchmarks": {"irt_score,none": 0.77, "irt_score_stderr,none": 0.02},
            },
            "group_subtasks": {"tinyBenchmarks": ["tinyMMLU", "tinyHellaswag"]},
        }
        with tempfile.TemporaryDirectory() as directory:
            report = parse_tinybenchmarks_results(
                payload,
                TinyBenchmarksConfig(
                    run_id="tinybench",
                    model_path="/tmp/candidate",
                    output_dir=Path(directory),
                    tasks=("tinyBenchmarks",),
                ),
                Path(directory) / "raw.json",
            )

        self.assertEqual(report.benchmark_score, 0.77)
        self.assertEqual(len(report.task_scores), 2)

    def test_averages_only_requested_group_subtasks_when_group_score_is_absent(self):
        payload = {
            "results": {
                "tinyMMLU": {"acc_norm,none": 0.6},
                "tinyHellaswag": {"acc_norm,none": 0.2},
                "unrequested": {"acc_norm,none": 0.0},
            },
            "group_subtasks": {"tinyBenchmarks": ["tinyMMLU", "tinyHellaswag"]},
        }
        with tempfile.TemporaryDirectory() as directory:
            report = parse_tinybenchmarks_results(
                payload,
                TinyBenchmarksConfig(
                    run_id="tinybench",
                    model_path="/tmp/candidate",
                    output_dir=Path(directory),
                    tasks=("tinyBenchmarks",),
                ),
                Path(directory) / "raw.json",
            )

        self.assertEqual(report.benchmark_score, 0.4)

    def test_rejects_payload_without_usable_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                parse_tinybenchmarks_results(
                    {"results": {"tinyMMLU": {"acc_stderr,none": 0.1}}},
                    TinyBenchmarksConfig(run_id="tinybench", model_path="/tmp/candidate", output_dir=Path(directory)),
                    Path(directory) / "raw.json",
                )

    def test_rejects_limit_for_tinybenchmarks_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "requires the full selected item set"):
                run_tinybenchmarks(
                    TinyBenchmarksConfig(
                        run_id="tinybench",
                        model_path="/tmp/candidate",
                        output_dir=Path(directory),
                        tasks=("tinyMMLU",),
                        limit=1,
                    )
                )

    def test_rejects_non_positive_generation_max_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "generation_max_tokens must be positive"):
                run_tinybenchmarks(
                    TinyBenchmarksConfig(
                        run_id="tinybench",
                        model_path="/tmp/candidate",
                        output_dir=Path(directory),
                        generation_max_tokens=0,
                    )
                )

    def test_rejects_unknown_torch_dtype(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "torch_dtype must be one of"):
                run_tinybenchmarks(
                    TinyBenchmarksConfig(
                        run_id="tinybench",
                        model_path="/tmp/candidate",
                        output_dir=Path(directory),
                        torch_dtype="fp8",
                    )
                )

    def test_resolves_timestamped_lm_eval_output_file(self):
        with tempfile.TemporaryDirectory() as directory:
            requested = Path(directory) / "qwen-tinybenchmarks-raw-results.json"
            actual = Path(directory) / "qwen-tinybenchmarks-raw-results_2026-05-20T09-30-49.json"
            actual.write_text("{}", encoding="utf-8")

            self.assertEqual(_resolve_results_path(requested), actual)


if __name__ == "__main__":
    unittest.main()
