import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_SCRIPT = REPO_ROOT / "scripts/k3s/deploy-mlflow-stack-toaster.sh"
VALIDATE_SCRIPT = REPO_ROOT / "scripts/k3s/validate-mlflow-stack-toaster.sh"
RUNBOOK = REPO_ROOT / "docs/runbooks/mlflow-stack-toaster.md"


class MlflowClientSecretTests(unittest.TestCase):
    def test_deploy_script_defaults_client_secret_to_training_namespace(self):
        script = DEPLOY_SCRIPT.read_text(encoding="utf-8")

        self.assertIn('client_secret_namespace="${K3S_MLFLOW_CLIENT_SECRET_NAMESPACE:-slm-training}"', script)
        self.assertIn('client_secret_name="${K3S_MLFLOW_CLIENT_SECRET_NAME:-$secret_name}"', script)
        self.assertIn('kubectl create namespace "$client_secret_namespace"', script)
        self.assertIn("minio-access-key-id", script)
        self.assertIn("minio-secret-access-key", script)
        self.assertIn("app.kubernetes.io/component: client-credentials", script)

    def test_deploy_script_mirrors_base64_data_without_decoding_or_printing(self):
        script = DEPLOY_SCRIPT.read_text(encoding="utf-8")

        self.assertIn('kubectl get secret -n "$namespace" "$secret_name" -o "go-template={{ index .data \\"$key\\" }}"', script)
        self.assertIn("data:", script)
        self.assertIn("minio-access-key-id: $minio_access_key_id_data", script)
        self.assertIn("minio-secret-access-key: $minio_secret_access_key_data", script)
        self.assertNotIn("base64 --decode", script)
        self.assertNotIn("echo \"$minio_access_key_id", script)
        self.assertNotIn("echo \"$minio_secret_access_key", script)

    def test_deploy_script_skips_sync_when_client_target_matches_stack_secret(self):
        script = DEPLOY_SCRIPT.read_text(encoding="utf-8")

        self.assertIn('[[ "$client_secret_namespace" == "$namespace" && "$client_secret_name" == "$secret_name" ]]', script)
        self.assertIn("sync_client_secret=false", script)
        self.assertIn("using stack Secret directly", script)
        self.assertNotIn("refusing to overwrite stack credentials", script)

    def test_validation_checks_client_secret_keys_without_printing_values(self):
        script = VALIDATE_SCRIPT.read_text(encoding="utf-8")

        self.assertIn('client_secret_namespace="${K3S_MLFLOW_CLIENT_SECRET_NAMESPACE:-slm-training}"', script)
        self.assertIn('run kubectl get secret -n "$client_secret_namespace" "$client_secret_name"', script)
        self.assertIn('{{ if index .data "minio-access-key-id" }}present{{ end }}', script)
        self.assertIn('{{ if index .data "minio-secret-access-key" }}present{{ end }}', script)
        self.assertNotIn(".data.minio-access-key-id", script)
        self.assertNotIn(".data.minio-secret-access-key", script)

    def test_runbook_documents_namespace_local_secret_policy(self):
        runbook = RUNBOOK.read_text(encoding="utf-8")

        self.assertIn("Kubernetes Secrets are namespace-scoped", runbook)
        self.assertIn("client Secret: `slm-training/mlflow-stack-secrets`", runbook)
        self.assertIn("Do not use the `default` namespace as a shared secret namespace", runbook)


if __name__ == "__main__":
    unittest.main()
