import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slm_optimizer.optimization.qwen_prompt_splits import (
    PROMPT_SOURCE_PROMPT_FILE,
    PROMPT_SOURCE_TINYBENCHMARKS,
    QwenPromptSplitConfig,
    normalize_tinybenchmark_dataset_weights,
    normalize_tinybenchmark_split_ratios,
    resolve_qwen_prompt_splits,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class QwenPromptSplitTests(unittest.TestCase):
    def test_prompt_file_source_uses_explicit_files_and_reports_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            quality_file = root / "quality.txt"
            kd_file = root / "kd.txt"
            benchmark_file = root / "benchmark.txt"
            quality_file.write_text("quality prompt\n", encoding="utf-8")
            kd_file.write_text("kd prompt\n", encoding="utf-8")
            benchmark_file.write_text("benchmark prompt\n", encoding="utf-8")

            resolved = resolve_qwen_prompt_splits(
                QwenPromptSplitConfig(
                    prompt_source=PROMPT_SOURCE_PROMPT_FILE,
                    heldout_prompt_file=quality_file,
                    kd_prompt_file=kd_file,
                    benchmark_prompt_file=benchmark_file,
                )
            )

        self.assertEqual(resolved.quality_proxy_prompts, ("quality prompt",))
        self.assertEqual(resolved.kd_prompts, ("kd prompt",))
        self.assertEqual(resolved.benchmark_prompts, ("benchmark prompt",))
        self.assertEqual(resolved.metadata["prompt_source"], "prompt_file")
        self.assertEqual(resolved.metadata["split_counts"], {"quality_proxy": 1, "kd": 1, "benchmark": 1})

    def test_tinybenchmarks_source_splits_deterministically_and_reports_counts(self):
        rows = []
        for dataset in ("mmlu", "winogrande"):
            for index in range(10):
                rows.append({"dataset": dataset, "prompt": f"{dataset} prompt {index}"})

        resolved = resolve_qwen_prompt_splits(
            QwenPromptSplitConfig(
                prompt_source=PROMPT_SOURCE_TINYBENCHMARKS,
                tinybenchmarks_split_datasets=("mmlu", "winogrande"),
                tinybenchmarks_split_ratios={"quality_proxy": 0.2, "kd": 0.3, "benchmark": 0.5},
                tinybenchmarks_split_seed=123,
            ),
            tinybenchmarks_loader=lambda datasets, source_file: rows,
        )
        resolved_again = resolve_qwen_prompt_splits(
            QwenPromptSplitConfig(
                prompt_source=PROMPT_SOURCE_TINYBENCHMARKS,
                tinybenchmarks_split_datasets=("mmlu", "winogrande"),
                tinybenchmarks_split_ratios={"quality_proxy": 0.2, "kd": 0.3, "benchmark": 0.5},
                tinybenchmarks_split_seed=123,
            ),
            tinybenchmarks_loader=lambda datasets, source_file: rows,
        )

        self.assertEqual(resolved.quality_proxy_prompts, resolved_again.quality_proxy_prompts)
        self.assertEqual(resolved.metadata["split_counts"], {"quality_proxy": 4, "kd": 6, "benchmark": 10})
        self.assertEqual(resolved.metadata["eligible_counts_by_dataset"], {"mmlu": 10, "winogrande": 10})
        self.assertEqual(
            resolved.metadata["split_counts_by_dataset"],
            {
                "mmlu": {"quality_proxy": 2, "kd": 3, "benchmark": 5},
                "winogrande": {"quality_proxy": 2, "kd": 3, "benchmark": 5},
            },
        )

    def test_tinybenchmarks_source_honors_dataset_weights(self):
        rows = []
        for dataset in ("mmlu", "gsm8k"):
            for index in range(10):
                rows.append({"dataset": dataset, "prompt": f"{dataset} prompt {index}"})

        resolved = resolve_qwen_prompt_splits(
            QwenPromptSplitConfig(
                prompt_source=PROMPT_SOURCE_TINYBENCHMARKS,
                tinybenchmarks_split_datasets=("mmlu", "gsm8k"),
                tinybenchmarks_split_dataset_weights={"mmlu": 0.8, "gsm8k": 0.2},
                tinybenchmarks_split_ratios={"quality_proxy": 0.25, "kd": 0.25, "benchmark": 0.5},
            ),
            tinybenchmarks_loader=lambda datasets, source_file: rows,
        )

        self.assertEqual(resolved.metadata["eligible_counts_by_dataset"], {"mmlu": 10, "gsm8k": 10})
        self.assertEqual(resolved.metadata["selected_counts_by_dataset"], {"mmlu": 10, "gsm8k": 2})
        self.assertEqual(
            resolved.metadata["split_counts_by_dataset"],
            {
                "mmlu": {"quality_proxy": 2, "kd": 2, "benchmark": 6},
                "gsm8k": {"quality_proxy": 0, "kd": 0, "benchmark": 2},
            },
        )

    def test_tinybenchmarks_source_file_loads_prompt_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            source_file = Path(directory) / "instances.json"
            source_file.write_text(
                json.dumps(
                    [
                        {"dataset": "gsm8k", "prompt": f"gsm prompt {index}"}
                        for index in range(6)
                    ]
                ),
                encoding="utf-8",
            )
            resolved = resolve_qwen_prompt_splits(
                QwenPromptSplitConfig(
                    prompt_source=PROMPT_SOURCE_TINYBENCHMARKS,
                    tinybenchmarks_split_datasets=("gsm8k",),
                    tinybenchmarks_split_ratios={"quality_proxy": 0.34, "kd": 0.33, "benchmark": 0.33},
                    tinybenchmarks_split_source_file=source_file,
                )
            )

        self.assertEqual(resolved.metadata["split_counts"], {"quality_proxy": 2, "kd": 2, "benchmark": 2})

    def test_default_equal_weights_and_explicit_ratios_are_normalized(self):
        self.assertEqual(
            normalize_tinybenchmark_dataset_weights(("mmlu", "gsm8k"), None),
            {"mmlu": 0.5, "gsm8k": 0.5},
        )
        self.assertEqual(
            normalize_tinybenchmark_split_ratios({"quality_proxy": 2, "kd": 3, "benchmark": 5}),
            {"quality_proxy": 0.2, "kd": 0.3, "benchmark": 0.5},
        )

    def test_no_hardcoded_optimization_prompt_literals_or_legacy_constant(self):
        scanned_paths = [
            REPO_ROOT / "src/slm_optimizer/optimization/qwen_quality_search.py",
            REPO_ROOT / "src/slm_optimizer/optimization/qwen_multi_objective.py",
            REPO_ROOT / "scripts/k3s/run-qwen-multi-objective-job-toaster.sh",
            REPO_ROOT / "infra/k3s/orchestrator/qwen-multi-objective-job.yaml",
        ]
        forbidden = (
            "DEFAULT_HELDOUT_PROMPTS",
            "Structured pruning removes redundant transformer capacity",
            "Knowledge distillation transfers behavior",
            "A deployment candidate must balance",
        )
        for path in scanned_paths:
            text = path.read_text(encoding="utf-8")
            for marker in forbidden:
                self.assertNotIn(marker, text, f"{marker!r} should not appear in {path}")


if __name__ == "__main__":
    unittest.main()
