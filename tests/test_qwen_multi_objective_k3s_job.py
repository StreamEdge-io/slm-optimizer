import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
JOB_TEMPLATE = REPO_ROOT / "infra/k3s/orchestrator/qwen-multi-objective-job.yaml"
LAUNCH_SCRIPT = REPO_ROOT / "scripts/k3s/run-qwen-multi-objective-job-toaster.sh"
LIFECYCLE_VALIDATION_SCRIPT = REPO_ROOT / "scripts/k3s/validate-qwen-multi-objective-soak-lifecycle-toaster.sh"


class QwenMultiObjectiveK3sJobTests(unittest.TestCase):
    def test_job_template_runs_optimizer_as_gpu_pod(self):
        manifest = JOB_TEMPLATE.read_text(encoding="utf-8")

        self.assertIn("kind: Job", manifest)
        self.assertIn("runtimeClassName: nvidia", manifest)
        self.assertIn('nvidia.com/gpu.present: "true"', manifest)
        self.assertIn('nvidia.com/gpu: "__GPU_COUNT__"', manifest)
        self.assertIn("python3 - <<'PY'", manifest)
        self.assertIn("python3 -m slm_optimizer.optimization.qwen_multi_objective", manifest)
        self.assertNotIn(" python -m slm_optimizer.optimization.qwen_multi_objective", manifest)
        self.assertIn("--width-keep-ratios", manifest)
        self.assertIn("--width-targets", manifest)
        self.assertIn("--allow-width-dense-fallback", manifest)

    def test_job_template_uses_in_cluster_tracking_and_secrets(self):
        manifest = JOB_TEMPLATE.read_text(encoding="utf-8")

        self.assertIn("MLFLOW_TRACKING_URI", manifest)
        self.assertIn("__MLFLOW_TRACKING_URI__", manifest)
        self.assertIn("MLFLOW_S3_ENDPOINT_URL", manifest)
        self.assertIn("__MLFLOW_S3_ENDPOINT_URL__", manifest)
        self.assertIn("secretKeyRef:", manifest)
        self.assertIn("name: __MLFLOW_SECRET_NAME__", manifest)
        self.assertIn("key: minio-access-key-id", manifest)
        self.assertIn("key: minio-secret-access-key", manifest)
        self.assertNotIn("port-forward", manifest)

    def test_launch_script_renders_and_waits_for_k3s_job(self):
        script = LAUNCH_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("qwen-multi-objective-job.yaml", script)
        self.assertIn("kubectl create namespace", script)
        self.assertIn('kubectl get secret -n "$namespace" "$mlflow_secret_name"', script)
        self.assertIn("missing same-namespace MLflow client Secret", script)
        self.assertIn("minio-access-key-id minio-secret-access-key", script)
        self.assertIn("deploy-mlflow-stack-toaster.sh from 12.11", script)
        self.assertIn("kubectl apply -f \"$rendered\"", script)
        self.assertIn("kubectl wait -n \"$namespace\" --for=condition=complete", script)
        self.assertIn("kubectl logs -n \"$namespace\" \"job/$job_name\"", script)
        self.assertIn("K3S_MLFLOW_TRACKING_URI", script)
        self.assertIn("K3S_MLFLOW_S3_ENDPOINT_URL", script)
        self.assertIn("K3S_QWEN_LIFECYCLE_VALIDATE", script)
        self.assertIn("validate-qwen-multi-objective-soak-lifecycle-toaster.sh", script)
        self.assertNotIn("kubectl port-forward", script)

    def test_lifecycle_validation_script_collects_short_soak_evidence(self):
        script = LIFECYCLE_VALIDATION_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("K3S_QWEN_EXPECTED_MODEL_LOAD_COUNT_MAX", script)
        self.assertIn("K3S_QWEN_MODEL_LOAD_REGEX", script)
        self.assertIn("qwen-model-load-evidence.json", script)
        self.assertIn("container_memory_rss", script)
        self.assertIn("qwen-pod-rss-trend.json", script)
        self.assertIn("prometheus-active-targets.json", script)
        self.assertIn("qwen-prometheus-scrape-health.json", script)
        self.assertIn("apiserver|kubelet|node-exporter|dcgm|kube-state-metrics", script)
        self.assertIn("qwen-multi-objective-job.log", script)
        self.assertIn('"phase") == "Succeeded"', script)
        self.assertNotIn(".items[0].metadata.name", script)
        self.assertIn("post_warmup = values[warmup_samples:]", script)
        self.assertNotIn("if len(values) > warmup_samples else values", script)


if __name__ == "__main__":
    unittest.main()
