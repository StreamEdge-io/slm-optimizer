import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "infra/k3s/monitoring/grafana-kd-dashboard.yaml"


def load_dashboard() -> dict:
    lines = DASHBOARD_PATH.read_text(encoding="utf-8").splitlines()
    start = lines.index("  kd-dashboard.json: |-") + 1
    json_lines = []
    for line in lines[start:]:
        if line.startswith("    "):
            json_lines.append(line[4:])
        elif line.strip():
            break
    return json.loads("\n".join(json_lines))


class KDDashboardTests(unittest.TestCase):
    def test_dashboard_contains_required_kd_panels(self):
        dashboard = load_dashboard()
        titles = {panel["title"] for panel in dashboard["panels"]}

        self.assertEqual(dashboard["uid"], "kd-progress-health")
        self.assertEqual(dashboard["title"], "KD Progress And Health")
        self.assertIn("KD Progress", titles)
        self.assertIn("KD Duration p95", titles)
        self.assertIn("KD Loss Health", titles)
        self.assertIn("KD Quality Gap", titles)
        self.assertIn("Synthetic KD Epoch Summary", titles)
        self.assertIn("True Teacher-Student Iteration Summary", titles)
        self.assertIn("GPU Utilization During KD", titles)
        self.assertIn("GPU Framebuffer During KD", titles)
        self.assertIn("KD Pod Phase", titles)
        self.assertIn("KD Job Duration", titles)
        self.assertIn("KD Queue Admission", titles)
        self.assertIn("KD Failures And Runtime Events", titles)

    def test_dashboard_uses_kd_metrics_and_toaster_datasources(self):
        dashboard = load_dashboard()
        datasource_uids = {panel["datasource"]["uid"] for panel in dashboard["panels"]}
        expressions = "\n".join(
            target["expr"]
            for panel in dashboard["panels"]
            for target in panel.get("targets", [])
        )

        self.assertEqual(datasource_uids, {"prometheus", "loki"})
        self.assertIn('|= "kd.progress.percent"', expressions)
        self.assertIn('|= "kd.stage.duration_seconds_p95"', expressions)
        self.assertIn('|= "kd.loss.initial"', expressions)
        self.assertIn('|= "kd.quality.final"', expressions)
        self.assertIn('|= "kd.epoch.total"', expressions)
        self.assertIn('|= "kd.iteration.total"', expressions)
        self.assertNotIn('|= "kd\\.progress\\.percent"', expressions)
        self.assertNotIn('|= "kd\\.loss\\.initial"', expressions)
        self.assertIn("kd\\\\.progress\\\\.percent", expressions)
        self.assertIn("kd\\\\.stage\\\\.duration_seconds_p95", expressions)
        self.assertIn("kd\\\\.epoch\\\\.duration_seconds_p95", expressions)
        self.assertIn("kd\\\\.iteration\\\\.duration_seconds_p95", expressions)
        self.assertIn("kd\\\\.loss\\\\.delta", expressions)
        self.assertIn("kd\\\\.quality\\\\.gap", expressions)
        self.assertIn("kd\\\\.tokens\\\\.processed", expressions)
        self.assertIn("kd\\\\.cuda\\\\.memory_allocated_mb\\\\.final", expressions)
        self.assertIn("DCGM_FI_DEV_GPU_UTIL", expressions)
        self.assertIn("DCGM_FI_DEV_FB_USED", expressions)
        self.assertIn("kube_pod_status_phase", expressions)
        self.assertIn("kueue_admitted_workloads", expressions)


if __name__ == "__main__":
    unittest.main()
