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
        self.assertIn("Optional diagnostics for toaster prerequisites", runbook)
        self.assertIn("The build script is the primary preflight", runbook)
        self.assertIn("--image \"$IMAGE\" --dry-run", runbook)
        self.assertIn("--skip-runtime-verify", runbook)
        self.assertIn("--base-image", runbook)
        self.assertIn("--install-extras", runbook)
        self.assertIn("--containerd-address", runbook)
        self.assertIn("--buildctl-bin", runbook)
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

        self.assertIn("--image slm-optimizer:local", runbook)
        self.assertIn("scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh", runbook)
        self.assertNotIn("docker save slm-optimizer:local", runbook)
        self.assertIn("static quality-search manifest", runbook)
        self.assertIn("--base-image", runbook)

    def test_containerd_build_script_uses_nerdctl_and_avoids_docker_transfer(self):
        script = CONTAINERD_BUILD_SCRIPT.read_text(encoding="utf-8")

        self.assertIn("SLM_QWEN_CONTAINERD_ADDRESS", script)
        self.assertIn("/run/k3s/containerd/containerd.sock", script)
        self.assertIn("SLM_QWEN_CONTAINERD_NAMESPACE", script)
        self.assertIn("k8s.io", script)
        self.assertIn("SLM_QWEN_NERDCTL_BIN", script)
        self.assertIn("SLM_QWEN_BUILDCTL_BIN", script)
        self.assertIn("SLM_QWEN_NERDCTL_USE_SUDO", script)
        self.assertIn("nerdctl", script)
        self.assertIn("buildctl", script)
        self.assertIn("debug workers", script)
        self.assertIn("SLM_QWEN_K3S_CTR_NO_SUDO", script)
        self.assertIn('image="${image_prefix}-${short_sha}-${stamp}"', script)
        self.assertIn("--image", script)
        self.assertIn("--short-sha", script)
        self.assertIn("--timestamp", script)
        self.assertIn("--base-image", script)
        self.assertIn("--install-extras", script)
        self.assertIn("--containerd-address", script)
        self.assertIn("--containerd-namespace", script)
        self.assertIn("--buildctl-bin", script)
        self.assertIn("--no-sudo-nerdctl", script)
        self.assertIn("--no-sudo-k3s-ctr", script)
        self.assertIn("--skip-runtime-verify", script)
        self.assertIn("missing required command", script)
        self.assertIn("sudo command preflight failed", script)
        self.assertIn("nerdctl_probe_cmd", script)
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
        self.assertIn("BuildKit check command:", result.stdout)
        self.assertIn("buildctl debug workers", result.stdout)
        self.assertIn("image list command:", result.stdout)

    def test_containerd_build_script_accepts_cli_overrides_in_dry_run(self):
        result = subprocess.run(
            [
                str(CONTAINERD_BUILD_SCRIPT),
                "--dry-run",
                "--image",
                "example/runtime:test",
                "--short-sha",
                "abc123",
                "--timestamp",
                "20260618T190000Z",
                "--base-image",
                "example/base:1",
                "--install-extras",
                "nas",
                "--containerd-address",
                "/tmp/example-containerd.sock",
                "--containerd-namespace",
                "example-ns",
                "--nerdctl-bin",
                "/opt/bin/nerdctl",
                "--buildctl-bin",
                "/opt/bin/buildctl",
                "--k3s-bin",
                "/opt/bin/k3s",
                "--no-sudo-nerdctl",
                "--no-sudo-buildctl",
                "--no-sudo-k3s-ctr",
                "--skip-runtime-verify",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertIn("image: example/runtime:test-abc123-20260618T190000Z", result.stdout)
        self.assertIn("image prefix: example/runtime:test", result.stdout)
        self.assertIn("image suffix short SHA: abc123", result.stdout)
        self.assertIn("image suffix timestamp: 20260618T190000Z", result.stdout)
        self.assertIn("base image: example/base:1", result.stdout)
        self.assertIn("install extras: nas", result.stdout)
        self.assertIn("containerd address: /tmp/example-containerd.sock", result.stdout)
        self.assertIn("containerd namespace: example-ns", result.stdout)
        self.assertIn("k3s ctr uses sudo: 0", result.stdout)
        self.assertIn("nerdctl uses sudo: 0", result.stdout)
        self.assertIn("buildctl uses sudo: 0", result.stdout)
        self.assertIn("-t example/runtime:test-abc123-20260618T190000Z", result.stdout)
        self.assertIn("/opt/bin/nerdctl --address /tmp/example-containerd.sock --namespace example-ns build", result.stdout)
        self.assertIn("/opt/bin/buildctl debug workers", result.stdout)
        self.assertIn("runtime verification command: skipped", result.stdout)

    def test_containerd_build_script_printed_image_round_trips_with_short_sha_override(self):
        generated = subprocess.run(
            [
                str(CONTAINERD_BUILD_SCRIPT),
                "--image",
                "example/runtime:test",
                "--short-sha",
                "abc123",
                "--timestamp",
                "20260618T190000Z",
                "--print-image",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        round_tripped = subprocess.run(
            [
                str(CONTAINERD_BUILD_SCRIPT),
                "--image",
                generated,
                "--short-sha",
                "abc123",
                "--timestamp",
                "20260618T190000Z",
                "--print-image",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        self.assertEqual(generated, "example/runtime:test-abc123-20260618T190000Z")
        self.assertEqual(round_tripped, generated)

    def test_containerd_verify_only_does_not_require_nerdctl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_k3s = Path(tmpdir) / "k3s"
            fake_socket = Path(tmpdir) / "containerd.sock"
            containerd_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            containerd_socket.bind(str(fake_socket))
            fake_k3s.write_text(
                "#!/usr/bin/env bash\n"
                "printf 'slm-optimizer:test-abc123-20260618T190000Z-old application/vnd.oci.image.manifest.v1+json sha256:old 1 MiB linux/amd64 -\\n'\n"
                "printf 'slm-optimizer:test-abc123-20260618T190000Z application/vnd.oci.image.manifest.v1+json sha256:test 1 MiB linux/amd64 -\\n'\n",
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
                    "SLM_QWEN_RUNTIME_SHORT_SHA": "abc123",
                    "SLM_QWEN_RUNTIME_TIMESTAMP": "20260618T190000Z",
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

        self.assertIn("slm-optimizer:test-abc123-20260618T190000Z", result.stdout)
        self.assertNotIn("slm-optimizer:test-abc123-20260618T190000Z-old", result.stdout)

    def test_containerd_build_script_runs_buildkit_preflight_before_build(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_k3s = Path(tmpdir) / "k3s"
            fake_nerdctl = Path(tmpdir) / "nerdctl"
            fake_buildctl = Path(tmpdir) / "buildctl"
            trace = Path(tmpdir) / "trace.log"
            fake_socket = Path(tmpdir) / "containerd.sock"
            containerd_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            containerd_socket.bind(str(fake_socket))
            fake_k3s.write_text(
                "#!/usr/bin/env bash\n"
                f"printf 'k3s %s\\n' \"$*\" >> {trace}\n"
                "printf 'slm-optimizer:test-abc123-20260618T190000Z application/vnd.oci.image.manifest.v1+json sha256:test 1 MiB linux/amd64 -\\n'\n",
                encoding="utf-8",
            )
            fake_nerdctl.write_text(
                "#!/usr/bin/env bash\n"
                f"printf 'nerdctl %s\\n' \"$*\" >> {trace}\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_buildctl.write_text(
                "#!/usr/bin/env bash\n"
                f"printf 'buildctl %s\\n' \"$*\" >> {trace}\n"
                "[ \"$1\" = debug ] && [ \"$2\" = workers ]\n",
                encoding="utf-8",
            )
            for fake_bin in [fake_k3s, fake_nerdctl, fake_buildctl]:
                fake_bin.chmod(0o755)

            try:
                result = subprocess.run(
                    [
                        str(CONTAINERD_BUILD_SCRIPT),
                        "--image",
                        "slm-optimizer:test",
                        "--short-sha",
                        "abc123",
                        "--timestamp",
                        "20260618T190000Z",
                        "--containerd-address",
                        str(fake_socket),
                        "--k3s-bin",
                        str(fake_k3s),
                        "--nerdctl-bin",
                        str(fake_nerdctl),
                        "--buildctl-bin",
                        str(fake_buildctl),
                        "--no-sudo-k3s-ctr",
                        "--no-sudo-nerdctl",
                        "--no-sudo-buildctl",
                        "--skip-runtime-verify",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                trace_lines = trace.read_text(encoding="utf-8").splitlines()
            finally:
                containerd_socket.close()

        self.assertIn("Built Qwen runtime image in k3s containerd: slm-optimizer:test-abc123-20260618T190000Z", result.stdout)
        self.assertIn("buildctl debug workers", trace_lines)
        self.assertTrue(any(line.startswith("nerdctl --address") and " build " in line for line in trace_lines))
        self.assertLess(
            trace_lines.index("buildctl debug workers"),
            next(index for index, line in enumerate(trace_lines) if line.startswith("nerdctl --address")),
        )


if __name__ == "__main__":
    unittest.main()
