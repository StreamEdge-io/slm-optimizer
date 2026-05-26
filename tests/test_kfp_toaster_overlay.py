import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
KUSTOMIZATION = REPO_ROOT / "infra/k3s/orchestrator/kfp/env-dev/kustomization.yaml"
RUNBOOK = REPO_ROOT / "docs/runbooks/kfp-toaster.md"
VALIDATION_SCRIPT = REPO_ROOT / "scripts/k3s/validate-kfp-toaster.sh"


class KfpToasterOverlayTests(unittest.TestCase):
    def test_env_dev_overlay_preserves_seaweedfs_and_disables_proxy_agent(self):
        kustomization = KUSTOMIZATION.read_text(encoding="utf-8")

        self.assertIn("github.com/kubeflow/pipelines/manifests/kustomize/env/dev?ref=2.15.0", kustomization)
        self.assertIn("name: seaweedfs", kustomization)
        self.assertIn("name: http-s3-compat", kustomization)
        self.assertIn("targetPort: 8333", kustomization)
        self.assertIn("kind: Deployment", kustomization)
        self.assertIn("name: proxy-agent", kustomization)
        self.assertIn("replicas: 0", kustomization)

    def test_runbook_documents_proxy_agent_reason_and_validation(self):
        runbook = RUNBOOK.read_text(encoding="utf-8")

        self.assertIn("metadata.google.internal", runbook)
        self.assertIn("Deployment/proxy-agent", runbook)
        self.assertIn("0/0", runbook)
        self.assertIn("kubectl -n kubeflow get deploy proxy-agent", runbook)
        self.assertIn("kubectl -n kubeflow get pods -l app=proxy-agent", runbook)

    def test_validation_script_checks_proxy_agent_scaled_down(self):
        script = VALIDATION_SCRIPT.read_text(encoding="utf-8")

        self.assertIn('kubectl get deploy -n "$namespace" proxy-agent', script)
        self.assertIn("proxy_agent_replicas", script)
        self.assertIn('app=proxy-agent', script)
        self.assertIn("Expected no proxy-agent pods", script)
        self.assertIn("K3S_KFP_PROXY_AGENT_WAIT_SECONDS", script)
        self.assertIn("wait_for_no_proxy_agent_pods", script)


if __name__ == "__main__":
    unittest.main()
