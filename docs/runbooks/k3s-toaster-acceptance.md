# k3s toaster acceptance evidence

Use this checklist when validating issue #45 on `toaster`. Paste command output or attach `toaster-validate.log` to the pull request before marking the issue complete.

## Evidence bundle

Create a local evidence directory outside git and run the validation script:

```bash
mkdir -p /tmp/slm-optimizer-k3s-toaster-evidence
K3S_TOASTER_EVIDENCE_DIR=/tmp/slm-optimizer-k3s-toaster-evidence \
  scripts/k3s/toaster-validate.sh
```

Do not commit the evidence directory. It may contain cluster-specific node details.

## Acceptance criteria mapping

- [ ] k3s installed with the NVIDIA container runtime available to workloads, using a documented install command/config
  - Evidence: `docs/runbooks/k3s-toaster.md`, `infra/k3s/toaster/config.yaml`, and `sudo grep -n "nvidia" /var/lib/rancher/k3s/agent/etc/containerd/config.toml`.
- [ ] `kubectl get nodes` shows the toaster node as `Ready`
  - Evidence: `kubectl get nodes -o wide` in `toaster-validate.log`.
- [ ] GPU node labeled with a stable GPU-present label such as `nvidia.com/gpu.present=true`
  - Evidence: `kubectl get node toaster --show-labels` includes `nvidia.com/gpu.present=true`.
- [ ] `nvidia.com/gpu` resource visible after GPU Operator/device plugin setup is complete
  - Evidence: `kubectl get node toaster -o jsonpath='{.status.allocatable.nvidia\.com/gpu}{"\n"}'` returns a positive integer.
- [ ] Default local storage class configured for PV/PVC provisioning
  - Evidence: `kubectl get storageclass local-path` succeeds and `local-storage-smoke` completes.
- [ ] kubeconfig generated, sanitized where needed, and documented for developer access
  - Evidence: local admin kubeconfig procedure in `docs/runbooks/k3s-toaster.md`; the runbook documents that copied k3s kubeconfigs are not shareable, and no kubeconfig is committed.
- [ ] Basic CPU pod and GPU smoke pod both schedule successfully
  - Evidence: `cpu-smoke` and `gpu-smoke` jobs complete in `toaster-validate.log`.
- [ ] k3s service starts automatically on reboot and the recovery procedure is documented
  - Evidence: `systemctl is-enabled k3s`, `systemctl is-active k3s`, and recovery steps in `docs/runbooks/k3s-toaster.md`.
