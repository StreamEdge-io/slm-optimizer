import os
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CONTAINERFILE = REPO_ROOT / "infra/images/slm-optimizer-qwen-runtime.Containerfile"
DOCKERIGNORE = REPO_ROOT / ".dockerignore"
BUILD_SCRIPT = REPO_ROOT / "scripts/k3s/build-qwen-runtime-image-toaster.sh"
CONTAINERD_BUILD_SCRIPT = REPO_ROOT / "scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh"
RUNBOOK = REPO_ROOT / "docs/runbooks/qwen-multi-objective-tinybenchmarks.md"
QUALITY_SEARCH_RUNBOOK = REPO_ROOT / "docs/runbooks/qwen-quality-search.md"


class QwenRuntimeImageTests(unittest.TestCase):
    def test_tracked_containerfile_matches_qwen_runtime_contract(self):
        containerfile = CONTAINERFILE.read_text(encoding="utf-8")

        self.assertIn("ARG SLM_OPTIMIZER_BASE_IMAGE=vllm/vllm-openai:v0.21.0", containerfile)
        self.assertIn("FROM ${SLM_OPTIMIZER_BASE_IMAGE}", containerfile)
        self.assertIn("WORKDIR /workspace/slm-optimizer", containerfile)
        self.assertIn("COPY . /workspace/slm-optimizer", containerfile)
        self.assertIn('python3 -m pip install --no-cache-dir --ignore-installed "blinker>=1.9"', containerfile)
        self.assertIn('python3 -m pip install --no-cache-dir -e ".[${SLM_OPTIMIZER_EXTRAS}]"', containerfile)
        self.assertIn("ENV PYTHONPATH=/workspace/slm-optimizer/src", containerfile)
        self.assertIn('ENTRYPOINT ["sleep"]', containerfile)
        self.assertIn('CMD ["infinity"]', containerfile)

    def test_dockerignore_excludes_common_local_secret_patterns(self):
        dockerignore = DOCKERIGNORE.read_text(encoding="utf-8")

        for pattern in [
            ".env",
            ".env*",
            ".envrc",
            "*.pem",
            "*.key",
            "*.kubeconfig",
            ".kube",
            ".aws",
            ".config/gcloud",
            ".pypirc",
            ".netrc",
            ".streamlit/secrets.toml",
            "*credentials*",
            "*secret*",
            "*token*",
        ]:
            self.assertIn(pattern, dockerignore)

    def test_build_script_uses_tracked_containerfile_and_immutable_default_tag(self):
        script = BUILD_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("infra/images/slm-optimizer-qwen-runtime.Containerfile", script)
        self.assertIn("qwen-runtime-${short_sha}-${stamp}", script)
        self.assertIn("--build-arg", script)
        self.assertIn("SLM_OPTIMIZER_BASE_IMAGE=$base_image", script)
        self.assertIn("SLM_OPTIMIZER_EXTRAS=$install_extras", script)
        self.assertIn("docker image inspect", script)
        self.assertIn("import slm_optimizer", script)
        self.assertIn("SLM_QWEN_ALLOW_DEPRECATED_DOCKER_IMAGE_BUILD", script)
        self.assertIn("--allow-deprecated-docker-build", script)
        self.assertIn("Deprecated Docker runtime image build path blocked", script)
        self.assertNotIn("docker save \"$IMAGE\"", script)
        self.assertNotIn("docker save $IMAGE", script)

    def test_docker_build_script_blocks_without_explicit_fallback_opt_in(self):
        subprocess.run(["bash", "-n", str(BUILD_SCRIPT)], check=True)
        result = subprocess.run(
            [str(BUILD_SCRIPT), "--dry-run"],
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn("Deprecated Docker runtime image build path blocked", result.stderr)
        self.assertIn("build-qwen-runtime-image-containerd-toaster.sh", result.stderr)

    def test_docker_build_script_shell_syntax_and_opt_in_dry_run(self):
        env = os.environ.copy()
        env["SLM_QWEN_ALLOW_DEPRECATED_DOCKER_IMAGE_BUILD"] = "1"
        result = subprocess.run(
            [str(BUILD_SCRIPT), "--dry-run"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )

        self.assertIn("docker build", result.stdout)
        self.assertIn(str(CONTAINERFILE), result.stdout)
        self.assertIn("vllm/vllm-openai:v0.21.0", result.stdout)
        self.assertIn("deprecated Docker Qwen runtime image build fallback", result.stderr)

    def test_runbook_points_to_tracked_build_script(self):
        runbook = RUNBOOK.read_text(encoding="utf-8")

        self.assertIn("scripts/k3s/build-qwen-runtime-image-toaster.sh", runbook)
        self.assertIn("scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh", runbook)
        self.assertIn("infra/images/slm-optimizer-qwen-runtime.Containerfile", runbook)
        self.assertIn("--address /run/k3s/containerd/containerd.sock --namespace k8s.io images ls", runbook)
        self.assertIn("--address /run/k3s/containerd/containerd.sock --namespace k8s.io images rm", runbook)
        self.assertNotIn("k3s ctr images ls | rg \"$IMAGE\"", runbook)
        self.assertIn("### Containerd-native image lifecycle", runbook)
        self.assertIn("Confirm prerequisites on toaster", runbook)
        self.assertIn("sudo -n buildctl debug workers", runbook)
        self.assertIn("BuildKit daemon", runbook)
        self.assertIn("--verify-only", runbook)
        self.assertIn("K3S_QWEN_MULTI_OBJECTIVE_IMAGE_PULL_POLICY=IfNotPresent", runbook)
        self.assertIn("SLM_QWEN_PARETO_FINALIST_TOP_K=1", runbook)
        self.assertNotIn("SLM_QWEN_PARETO_FINALISTS=1", runbook)
        self.assertIn("Clean up duplicate or obsolete local image copies", runbook)
        self.assertIn("Current toaster validation on June 18, 2026", runbook)

    def test_quality_search_runbook_builds_static_manifest_image_tag(self):
        runbook = QUALITY_SEARCH_RUNBOOK.read_text(encoding="utf-8")

        self.assertIn("SLM_QWEN_RUNTIME_IMAGE=slm-optimizer:local", runbook)
        self.assertIn("scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh", runbook)
        self.assertNotIn("docker save slm-optimizer:local", runbook)
        self.assertIn("static quality-search manifest", runbook)

    def test_containerd_build_script_uses_nerdctl_and_avoids_docker_transfer(self):
        script = CONTAINERD_BUILD_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("SLM_QWEN_CONTAINERD_ADDRESS", script)
        self.assertIn("/run/k3s/containerd/containerd.sock", script)
        self.assertIn("SLM_QWEN_CONTAINERD_NAMESPACE", script)
        self.assertIn("k8s.io", script)
        self.assertIn("SLM_QWEN_NERDCTL_BIN", script)
        self.assertIn("SLM_QWEN_NERDCTL_USE_SUDO", script)
        self.assertIn("nerdctl", script)
        self.assertIn("SLM_QWEN_K3S_CTR_NO_SUDO", script)
        self.assertIn("missing required command", script)
        self.assertIn('ctr --address "$containerd_address" --namespace "$containerd_namespace"', script)
        self.assertIn("--net none", script)
        self.assertNotIn("docker save", script)
        self.assertNotIn("docker build", script)
        self.assertNotIn("docker push", script)

    def test_containerd_build_script_shell_syntax_and_dry_run(self):
        subprocess.run(["bash", "-n", str(CONTAINERD_BUILD_SCRIPT)], check=True)
        result = subprocess.run(
            [str(CONTAINERD_BUILD_SCRIPT), "--dry-run"],
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertIn("nerdctl", result.stdout)
        self.assertIn("sudo -n nerdctl", result.stdout)
        self.assertIn("--address /run/k3s/containerd/containerd.sock", result.stdout)
        self.assertIn("--namespace k8s.io", result.stdout)
        self.assertIn(str(CONTAINERFILE), result.stdout)
        self.assertIn("vllm/vllm-openai:v0.21.0", result.stdout)

    def test_containerd_verify_only_does_not_require_nerdctl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_k3s = Path(tmpdir) / "k3s"
            fake_socket = Path(tmpdir) / "containerd.sock"
            containerd_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            containerd_socket.bind(str(fake_socket))
            fake_k3s.write_text(
                "#!/usr/bin/env bash\n"
                "printf 'slm-optimizer:test-old application/vnd.oci.image.manifest.v1+json sha256:old 1 MiB linux/amd64 -\\n'\n"
                "printf 'slm-optimizer:test application/vnd.oci.image.manifest.v1+json sha256:test 1 MiB linux/amd64 -\\n'\n",
                encoding="utf-8",
            )
            fake_k3s.chmod(0o755)

            env = os.environ.copy()
            env.update(
                {
                    "SLM_QWEN_RUNTIME_IMAGE": "slm-optimizer:test",
                    "SLM_QWEN_CONTAINERD_ADDRESS": str(fake_socket),
                    "SLM_QWEN_K3S_BIN": str(fake_k3s),
                    "SLM_QWEN_K3S_CTR_NO_SUDO": "1",
                    "SLM_QWEN_NERDCTL_BIN": str(Path(tmpdir) / "missing-nerdctl"),
                }
            )
            try:
                result = subprocess.run(
                    [str(CONTAINERD_BUILD_SCRIPT), "--verify-only"],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=env,
                )
            finally:
                containerd_socket.close()

        self.assertIn("slm-optimizer:test", result.stdout)
        self.assertNotIn("slm-optimizer:test-old", result.stdout)


if __name__ == "__main__":
    unittest.main()
