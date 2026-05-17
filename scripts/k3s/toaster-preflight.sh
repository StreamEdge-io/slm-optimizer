#!/usr/bin/env bash
set -euo pipefail

required_commands=(
  curl
  nvidia-smi
  nvidia-container-cli
  systemctl
)

for command_name in "${required_commands[@]}"; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "missing required command: $command_name" >&2
    exit 1
  fi
done

hostname
nvidia-smi
nvidia-container-cli info
systemctl is-enabled k3s 2>/dev/null || true
systemctl is-active k3s 2>/dev/null || true
