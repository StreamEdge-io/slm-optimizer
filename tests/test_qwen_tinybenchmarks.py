import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization.qwen_tinybenchmarks import (
    TinyBenchmarksConfig,
    build_tinybenchmarks_command,
    parse_tinybenchmarks_results,
    run_tinybenchmarks,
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
            )
            command = build_tinybenchmarks_command(config, Path(directory) / "raw.json")

        self.assertEqual(command[1:4], ["-m", "lm_eval", "run"])
        self.assertIn("--tasks", command)
        self.assertIn("tinyMMLU,tinyHellaswag", command)
        model_args = command[command.index("--model_args") + 1]
        self.assertIn("pretrained=/tmp/candidate", model_args)
        self.assertIn("local_files_only=True", model_args)
        self.assertIn("--limit", command)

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
            )

        self.assertEqual(report.benchmark_score, 0.665)
        self.assertEqual(len(report.task_scores), 2)
        metrics = report.mlflow_metrics()
        self.assertEqual(metrics["objective.benchmark_score"], 0.665)
        self.assertIn("tinybenchmarks.tinymmlu.score", metrics)
        self.assertNotIn("tinybenchmarks.tinymmlu.irt_score_stderr_none", metrics)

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

    def test_resolves_timestamped_lm_eval_output_file(self):
        with tempfile.TemporaryDirectory() as directory:
            requested = Path(directory) / "qwen-tinybenchmarks-raw-results.json"
            actual = Path(directory) / "qwen-tinybenchmarks-raw-results_2026-05-20T09-30-49.json"
            actual.write_text("{}", encoding="utf-8")

            self.assertEqual(_resolve_results_path(requested), actual)


if __name__ == "__main__":
    unittest.main()
