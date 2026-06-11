import json
import unittest
from pathlib import Path


DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "infra/k3s/monitoring/grafana-dcgm-dashboard.yaml"


def load_dashboard() -> dict:
    lines = DASHBOARD_PATH.read_text(encoding="utf-8").splitlines()
    start = lines.index("  dcgm-gpu-dashboard.json: |-") + 1
    json_lines = []
    for line in lines[start:]:
        if line.startswith("    "):
            json_lines.append(line[4:])
        elif line.strip():
            break
    return json.loads("\n".join(json_lines))


class DCGMDashboardTests(unittest.TestCase):
    def test_dashboard_contains_core_dcgm_panels(self):
        dashboard = load_dashboard()
        titles = {panel["title"] for panel in dashboard["panels"]}

        self.assertEqual(dashboard["uid"], "toaster-dcgm-gpu")
        self.assertEqual(dashboard["title"], "Toaster DCGM GPU Metrics")
        self.assertIn("GPU Utilization", titles)
        self.assertIn("GPU Framebuffer Used", titles)
        self.assertIn("GPU Temperature", titles)
        self.assertIn("GPU Power Usage", titles)

    def test_dashboard_uses_dcgm_temperature_and_power_metrics(self):
        dashboard = load_dashboard()
        expressions = "\n".join(
            target["expr"]
            for panel in dashboard["panels"]
            for target in panel.get("targets", [])
        )

        self.assertIn("DCGM_FI_DEV_GPU_UTIL", expressions)
        self.assertIn("DCGM_FI_DEV_FB_USED", expressions)
        self.assertIn("DCGM_FI_DEV_GPU_TEMP", expressions)
        self.assertIn("DCGM_FI_DEV_POWER_USAGE", expressions)

    def test_temperature_and_power_units_are_named(self):
        dashboard = load_dashboard()
        panels = {panel["title"]: panel for panel in dashboard["panels"]}

        self.assertEqual(panels["GPU Temperature"]["fieldConfig"]["defaults"]["unit"], "celsius")
        self.assertEqual(panels["GPU Power Usage"]["fieldConfig"]["defaults"]["unit"], "watt")

    def test_panel_ids_are_unique(self):
        dashboard = load_dashboard()
        panel_ids = [panel["id"] for panel in dashboard["panels"]]

        self.assertEqual(len(panel_ids), len(set(panel_ids)))


if __name__ == "__main__":
    unittest.main()
