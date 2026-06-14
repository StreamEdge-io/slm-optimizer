import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "infra/k3s/monitoring/grafana-qwen-optimization-dashboard.yaml"
RUNBOOK_PATH = Path(__file__).resolve().parents[1] / "docs/runbooks/qwen-optimization-dashboard.md"


def load_dashboard() -> dict:
    lines = DASHBOARD_PATH.read_text(encoding="utf-8").splitlines()
    start = lines.index("  qwen-optimization-dashboard.json: |-") + 1
    json_lines = []
    for line in lines[start:]:
        if line.startswith("    "):
            json_lines.append(line[4:])
        elif line.strip():
            break
    return json.loads("\n".join(json_lines))


class QwenOptimizationDashboardTests(unittest.TestCase):
    def test_dashboard_contains_required_quality_and_pipeline_panels(self):
        dashboard = load_dashboard()
        titles = {panel["title"] for panel in dashboard["panels"]}

        self.assertEqual(dashboard["uid"], "qwen-optimization-health")
        self.assertIn("Model Quality: Heldout Loss And Perplexity", titles)
        self.assertIn("Candidate Count And Pass/Fail Rate", titles)
        self.assertIn("Best And Current Loss Regression", titles)
        self.assertIn("Latency p95 And Throughput", titles)
        self.assertIn("GPU Utilization", titles)
        self.assertIn("GPU Framebuffer Memory", titles)
        self.assertIn("Pod Phase", titles)
        self.assertIn("Job Duration", titles)
        self.assertIn("Kueue Admission State", titles)
        self.assertIn("Pipeline Stage Progress", titles)
        self.assertIn("Current Optimization Stage", titles)
        self.assertIn("Failures", titles)
        self.assertIn("Pruning Runtime Exceptions", titles)
        self.assertIn("MLflow Run Links And Artifact URIs", titles)
        self.assertIn("KD Mode And Device Strategy", titles)
        self.assertIn("KD Teacher And Student Placement", titles)
        self.assertIn("KD Loss Progress", titles)
        self.assertIn("KD Duration", titles)
        self.assertIn("KD Teacher Logit Transfer Latency", titles)
        self.assertIn("KD Teacher Logit Transfer Samples", titles)
        self.assertIn("KD CUDA Peer Access", titles)
        self.assertIn("KD GPU Memory Peaks", titles)
        self.assertIn("KD GPU Utilization By Pod/GPU", titles)
        self.assertIn("KD Framebuffer Memory By Pod/GPU", titles)
        self.assertIn("Search Metrics", titles)
        self.assertIn("Search Volume Counts", titles)
        self.assertIn("Search Space Efficiency", titles)
        self.assertIn("Search Candidate Outcomes", titles)
        self.assertIn("Optimizer Duration", titles)
        self.assertIn("Generation-Complete Latency P95", titles)
        self.assertIn("Generation Max Tokens Context", titles)
        self.assertIn("Generation Throughput", titles)
        self.assertIn("Generation Latency By Token Budget", titles)
        self.assertIn("Search Throughput", titles)
        self.assertIn("Search Worker Utilization", titles)
        self.assertIn("Skipped Reject Latency", titles)
        self.assertIn("Search Stage Timing", titles)
        self.assertIn("Search Worker Density By GPU", titles)
        self.assertIn("Trial Failure Classifications", titles)
        self.assertIn("Search Exit Health", titles)
        self.assertIn("Disk Guardrails", titles)
        self.assertIn("Trial Milestones And Checkpoints", titles)
        self.assertIn("Adaptive Reject Learning", titles)
        self.assertIn("Adaptive Reject Learning Flags", titles)
        self.assertIn("Adaptive Reject Summary", titles)
        self.assertIn("Adaptive Reject Depth Risk", titles)
        self.assertIn("Adaptive Reject Width Risk", titles)
        self.assertIn("Adaptive Reject Highest-Risk Regions", titles)
        self.assertIn("Adaptive Search Weight Summary", titles)
        self.assertIn("Adaptive Search Depth Weights", titles)
        self.assertIn("Adaptive Search Width Weights", titles)

    def test_dashboard_uses_existing_toaster_datasources(self):
        dashboard = load_dashboard()
        datasource_uids = {
            panel["datasource"]["uid"]
            for panel in dashboard["panels"]
            if "datasource" in panel
        }
        expressions = "\n".join(
            target["expr"]
            for panel in dashboard["panels"]
            for target in panel.get("targets", [])
        )

        self.assertEqual(datasource_uids, {"prometheus", "loki"})
        self.assertIn("DCGM_FI_DEV_GPU_UTIL", expressions)
        self.assertIn("DCGM_FI_DEV_FB_USED", expressions)
        self.assertIn("kube_pod_status_phase", expressions)
        self.assertIn("kueue_admitted_workloads", expressions)
        self.assertIn("quality.heldout_loss", expressions)
        self.assertIn("benchmark.latency_p95_seconds", expressions)
        self.assertIn("qwen_optimizer_stage", expressions)
        self.assertIn("qwen_width_pruning_discovery", expressions)
        self.assertIn("qwen_pruning_runtime_exception", expressions)
        self.assertIn("slm_qwen_optimizer_pruning_runtime_exceptions", expressions)
        self.assertIn("qwen_kd_telemetry", expressions)
        self.assertIn("teacher_logits_transfer_latency_p95_seconds", expressions)
        self.assertIn("cuda_peer_access_available", expressions)

    def test_dashboard_includes_prometheus_search_metrics(self):
        dashboard = load_dashboard()
        expressions = "\n".join(
            target["expr"]
            for panel in dashboard["panels"]
            for target in panel.get("targets", [])
        )
        dashboard_json = json.dumps(dashboard)
        required_metrics = [
            "slm_qwen_optimizer_trials",
            "slm_qwen_optimizer_unique_candidates",
            "slm_qwen_optimizer_duplicate_candidates",
            "slm_qwen_optimizer_duplicate_pruned",
            "slm_qwen_optimizer_unique_candidate_rate",
            "slm_qwen_optimizer_duplicate_candidate_rate",
            "slm_qwen_optimizer_duplicate_pruned_rate",
            "slm_qwen_optimizer_completed_unique_candidate_rate",
            "slm_qwen_optimizer_estimated_search_space_size",
            "slm_qwen_optimizer_search_space_efficiency_warning",
            "slm_qwen_optimizer_search_space_efficiency_strict",
            "slm_qwen_optimizer_finalists",
            "slm_qwen_optimizer_materialized",
            "slm_qwen_optimizer_calibrated",
            "slm_qwen_optimizer_failed",
            "slm_qwen_optimizer_pruned",
            "slm_qwen_optimizer_benchmark_worker_failed",
            "slm_qwen_optimizer_quality_gate_rejections",
            "slm_qwen_optimizer_trial_failure_classifications",
            "slm_qwen_optimizer_generation_latency_seconds",
            "slm_qwen_optimizer_generation_throughput_tokens_per_second",
            "slm_qwen_optimizer_generation_latency_context",
            "slm_qwen_optimizer_generation_gpu_memory_megabytes",
            "slm_qwen_optimizer_search_trial_throughput_per_minute",
            "slm_qwen_optimizer_search_completed_trial_throughput_per_minute",
            "slm_qwen_optimizer_search_worker_wall_clock_seconds",
            "slm_qwen_optimizer_search_worker_utilization_ratio",
            "slm_qwen_optimizer_search_latency_skipped_total",
            "slm_qwen_optimizer_search_gpu_worker_density",
            "slm_qwen_optimizer_search_gpu_trials",
            "slm_qwen_optimizer_actual_duration_seconds",
            "slm_qwen_optimizer_exit_code",
            "slm_qwen_optimizer_exit_classified_failures",
            "slm_qwen_optimizer_exit_unclassified_failures",
            "slm_qwen_optimizer_benchmark_equivalence_equivalent",
            "slm_qwen_optimizer_benchmark_equivalence_checked_candidates",
            "slm_qwen_optimizer_benchmark_equivalence_mismatches",
            "slm_qwen_optimizer_benchmark_equivalence_missing_contracts",
            "slm_qwen_optimizer_benchmark_equivalence_baseline_parallel_mismatches",
            "slm_qwen_optimizer_disk_free_gb",
            "slm_qwen_optimizer_min_free_disk_gb",
            "slm_qwen_optimizer_trial_finalist",
            "slm_qwen_optimizer_trial_materialized",
            "slm_qwen_optimizer_trial_calibrated",
            "slm_qwen_optimizer_trial_checkpoint_materialized",
            "slm_qwen_optimizer_checkpoints",
            "slm_qwen_optimizer_checkpoints_retained",
        ]

        for metric in required_metrics:
            self.assertIn(metric, expressions)
        self.assertNotIn("slm_qwen_optimizer_trial_search_latency_p95_seconds", expressions)
        self.assertNotIn("slm_qwen_optimizer_trial_deployment_latency_p95_seconds", expressions)
        self.assertIn('quantile="0.95"', expressions)
        self.assertIn("@ {{max_tokens}} max tokens", dashboard_json)

    def test_dashboard_includes_adaptive_reject_metrics(self):
        dashboard = load_dashboard()
        expressions = "\n".join(
            target["expr"]
            for panel in dashboard["panels"]
            for target in panel.get("targets", [])
        )
        required_metrics = [
            "slm_qwen_optimizer_adaptive_reject_learning_enabled",
            "slm_qwen_optimizer_adaptive_reject_pruning_enabled",
            "slm_qwen_optimizer_adaptive_reject_quality_gate_rejections",
            "slm_qwen_optimizer_adaptive_reject_biased_regions",
            "slm_qwen_optimizer_adaptive_reject_pruned_regions",
            "slm_qwen_optimizer_adaptive_reject_region_samples",
            "slm_qwen_optimizer_adaptive_reject_region_rejects",
            "slm_qwen_optimizer_adaptive_reject_region_reject_rate",
            "slm_qwen_optimizer_adaptive_reject_region_action",
        ]

        for metric in required_metrics:
            self.assertIn(metric, expressions)

        self.assertIn('dimension=~"depth_layer|depth_bucket"', expressions)
        self.assertIn('dimension=~"width_group_id|width_group_layer|width_target_family"', expressions)
        self.assertIn('action=~"bias|prune"', expressions)

    def test_dashboard_includes_adaptive_search_weight_metrics(self):
        dashboard = load_dashboard()
        expressions = "\n".join(
            target["expr"]
            for panel in dashboard["panels"]
            for target in panel.get("targets", [])
        )
        required_metrics = [
            "slm_qwen_optimizer_adaptive_search_weights_enabled",
            "slm_qwen_optimizer_adaptive_search_weight_regions",
            "slm_qwen_optimizer_adaptive_search_weight_damped_regions",
            "slm_qwen_optimizer_adaptive_search_weight_boosted_regions",
            "slm_qwen_optimizer_adaptive_search_region_current_weight",
        ]

        for metric in required_metrics:
            self.assertIn(metric, expressions)

        self.assertIn('dimension=~"depth_removed_count|depth_bucket|depth_layer"', expressions)
        self.assertIn('dimension=~"width_keep_ratio|width_target_family|width_group_layer"', expressions)

    def test_dashboard_panel_ids_are_unique_and_boolean_mappings_are_named(self):
        dashboard = load_dashboard()
        panel_ids = [panel["id"] for panel in dashboard["panels"]]
        self.assertEqual(len(panel_ids), len(set(panel_ids)))

        flags_panel = next(
            panel
            for panel in dashboard["panels"]
            if panel["title"] == "Adaptive Reject Learning Flags"
        )
        mappings = flags_panel["fieldConfig"]["defaults"]["mappings"]
        value_options = mappings[0]["options"]

        self.assertEqual(value_options["0"]["text"], "False")
        self.assertEqual(value_options["1"]["text"], "True")

    def test_runbook_documents_search_and_adaptive_panels(self):
        runbook = RUNBOOK_PATH.read_text(encoding="utf-8")

        self.assertIn("## Search Prometheus Panels", runbook)
        self.assertIn("qwen-optimizer-metrics.prom", runbook)
        self.assertIn("Generation-Complete Latency P95", runbook)
        self.assertIn("max tokens", runbook)
        self.assertIn("## Adaptive Reject Learning Panels", runbook)
        self.assertIn("Boolean-like fields render as `True` or `False`", runbook)
        self.assertIn("Adaptive Reject Highest-Risk Regions", runbook)
        self.assertIn("## Adaptive Search Weight Panels", runbook)
        self.assertIn("Adaptive Search Depth Weights", runbook)


if __name__ == "__main__":
    unittest.main()
