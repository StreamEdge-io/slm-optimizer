import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "infra/k3s/monitoring/grafana-qwen-optimization-dashboard.yaml"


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

    def test_dashboard_uses_existing_toaster_datasources(self):
        dashboard = load_dashboard()
        datasource_uids = {panel["datasource"]["uid"] for panel in dashboard["panels"]}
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


if __name__ == "__main__":
    unittest.main()
