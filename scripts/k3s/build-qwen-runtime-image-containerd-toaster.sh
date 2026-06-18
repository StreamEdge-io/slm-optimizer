#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
containerfile="${SLM_QWEN_RUNTIME_CONTAINERFILE:-$repo_root/infra/images/slm-optimizer-qwen-runtime.Containerfile}"
base_image="${SLM_QWEN_RUNTIME_BASE_IMAGE:-vllm/vllm-openai:v0.21.0}"
install_extras="${SLM_QWEN_RUNTIME_INSTALL_EXTRAS:-nas,tracking,benchmarks}"
image_repository="${SLM_QWEN_RUNTIME_IMAGE_REPOSITORY:-slm-optimizer}"
containerd_address="${SLM_QWEN_CONTAINERD_ADDRESS:-/run/k3s/containerd/containerd.sock}"
containerd_namespace="${SLM_QWEN_CONTAINERD_NAMESPACE:-k8s.io}"
nerdctl_bin="${SLM_QWEN_NERDCTL_BIN:-nerdctl}"
k3s_bin="${SLM_QWEN_K3S_BIN:-/usr/local/bin/k3s}"
sudo_bin="${SLM_QWEN_SUDO_BIN:-sudo}"
verify_image="${SLM_QWEN_RUNTIME_VERIFY:-1}"
nerdctl_use_sudo="${SLM_QWEN_NERDCTL_USE_SUDO:-}"
dry_run=0
print_image=0
verify_only=0

usage() {
  cat <<USAGE
Usage: scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh [--dry-run] [--print-image] [--verify-only]

Build the tracked Qwen optimizer runtime image directly into toaster k3s containerd.

Environment:
  SLM_QWEN_RUNTIME_IMAGE              Full image reference. Overrides repository/tag defaults.
  SLM_QWEN_RUNTIME_IMAGE_REPOSITORY   Image repository when full image is not set. Default: slm-optimizer
  SLM_QWEN_RUNTIME_IMAGE_TAG          Image tag when full image is not set. Default: qwen-runtime-<short-sha>-<UTC stamp>
  SLM_QWEN_RUNTIME_BASE_IMAGE         Runtime base image. Default: vllm/vllm-openai:v0.21.0
  SLM_QWEN_RUNTIME_INSTALL_EXTRAS     Editable install extras. Default: nas,tracking,benchmarks
  SLM_QWEN_RUNTIME_CONTAINERFILE      Containerfile path. Default: infra/images/slm-optimizer-qwen-runtime.Containerfile
  SLM_QWEN_CONTAINERD_ADDRESS         k3s containerd socket. Default: /run/k3s/containerd/containerd.sock
  SLM_QWEN_CONTAINERD_NAMESPACE       containerd namespace visible to k3s. Default: k8s.io
  SLM_QWEN_NERDCTL_BIN                nerdctl binary. Default: nerdctl
  SLM_QWEN_NERDCTL_USE_SUDO           Set to 0 to run nerdctl without sudo. Default: mirrors k3s ctr sudo policy.
  SLM_QWEN_K3S_BIN                    k3s binary used for verification. Default: /usr/local/bin/k3s
  SLM_QWEN_SUDO_BIN                   sudo binary used for k3s ctr verification. Default: sudo
  SLM_QWEN_K3S_CTR_NO_SUDO            Set to 1 to run k3s ctr without sudo.
  SLM_QWEN_RUNTIME_VERIFY             Verify image visibility and importability after build. Default: 1

The primary toaster path is nerdctl against the k3s containerd socket. It avoids
Docker tar export and local registry duplication for large CUDA/vLLM images.
USAGE
}

while (($#)); do
  case "$1" in
    --dry-run)
      dry_run=1
      ;;
    --print-image)
      print_image=1
      ;;
    --verify-only)
      verify_only=1
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

short_sha="$(git -C "$repo_root" rev-parse --short=12 HEAD)"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
image_tag="${SLM_QWEN_RUNTIME_IMAGE_TAG:-qwen-runtime-${short_sha}-${stamp}}"
image="${SLM_QWEN_RUNTIME_IMAGE:-${image_repository}:${image_tag}}"

if ((print_image)); then
  printf '%s\n' "$image"
  exit 0
fi

if [[ "${SLM_QWEN_K3S_CTR_NO_SUDO:-0}" == "1" ]]; then
  ctr_cmd=("$k3s_bin" ctr --address "$containerd_address" --namespace "$containerd_namespace")
else
  ctr_cmd=("$sudo_bin" -n "$k3s_bin" ctr --address "$containerd_address" --namespace "$containerd_namespace")
fi

if [[ -z "$nerdctl_use_sudo" ]]; then
  if [[ "${SLM_QWEN_K3S_CTR_NO_SUDO:-0}" == "1" ]]; then
    nerdctl_use_sudo=0
  else
    nerdctl_use_sudo=1
  fi
fi

if [[ "$nerdctl_use_sudo" == "1" ]]; then
  nerdctl_cmd=("$sudo_bin" -n "$nerdctl_bin")
else
  nerdctl_cmd=("$nerdctl_bin")
fi

created="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
build_cmd=(
  "${nerdctl_cmd[@]}"
  --address "$containerd_address"
  --namespace "$containerd_namespace"
  build
  --build-arg "SLM_OPTIMIZER_BASE_IMAGE=$base_image"
  --build-arg "SLM_OPTIMIZER_EXTRAS=$install_extras"
  --build-arg "SLM_OPTIMIZER_IMAGE_CREATED=$created"
  --build-arg "SLM_OPTIMIZER_IMAGE_REVISION=$short_sha"
  -t "$image"
  -f "$containerfile"
  "$repo_root"
)

image_list_cmd=("${ctr_cmd[@]}" images ls)
verify_import_cmd=(
  "${nerdctl_cmd[@]}"
  --address "$containerd_address"
  --namespace "$containerd_namespace"
  run
  --rm
  --net none
  --entrypoint python3
  "$image"
  -c 'import slm_optimizer; print("slm_optimizer import ok")'
)

print_command() {
  printf ' %q' "$@"
  printf '\n'
}

require_command() {
  local cmd="$1"
  local install_hint="$2"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    printf 'missing required command: %s\n' "$cmd" >&2
    printf '%s\n' "$install_hint" >&2
    exit 1
  fi
}

verify_ctr_prereqs() {
  if [[ ! -S "$containerd_address" ]]; then
    printf 'containerd socket does not exist: %s\n' "$containerd_address" >&2
    printf 'Set SLM_QWEN_CONTAINERD_ADDRESS to the k3s containerd socket path.\n' >&2
    exit 1
  fi
  if ! "${image_list_cmd[@]}" >/dev/null 2>&1; then
    printf 'cannot list k3s containerd images with:' >&2
    print_command "${image_list_cmd[@]}" >&2
    printf 'Grant passwordless access for k3s ctr image listing or set SLM_QWEN_K3S_CTR_NO_SUDO=1 if permitted.\n' >&2
    exit 1
  fi
}

verify_build_prereqs() {
  require_command "$nerdctl_bin" \
    "Install pinned nerdctl/BuildKit tooling on toaster or set SLM_QWEN_NERDCTL_BIN to its path."
  if [[ "$nerdctl_use_sudo" == "1" ]]; then
    require_command "$sudo_bin" \
      "Install sudo or set SLM_QWEN_NERDCTL_USE_SUDO=0 and SLM_QWEN_K3S_CTR_NO_SUDO=1 when direct socket access is permitted."
  fi
}

list_exact_image_ref() {
  "${image_list_cmd[@]}" | awk -v image="$image" '$1 == image { print; found = 1 } END { exit(found ? 0 : 1) }'
}

printf 'Building Qwen runtime image directly into k3s containerd:\n'
printf '  image: %s\n' "$image"
printf '  containerfile: %s\n' "$containerfile"
printf '  base image: %s\n' "$base_image"
printf '  install extras: %s\n' "$install_extras"
printf '  containerd address: %s\n' "$containerd_address"
printf '  containerd namespace: %s\n' "$containerd_namespace"
printf '  command:'
print_command "${build_cmd[@]}"

if ((dry_run)); then
  exit 0
fi

verify_ctr_prereqs

if ((verify_only)); then
  list_exact_image_ref
  exit 0
fi

verify_build_prereqs

"${build_cmd[@]}"

printf 'containerd image listing:\n'
list_exact_image_ref

if [[ "$verify_image" == "1" ]]; then
  printf 'containerd image import verification command:'
  print_command "${verify_import_cmd[@]}"
  "${verify_import_cmd[@]}"
fi

printf 'Built Qwen runtime image in k3s containerd: %s\n' "$image"
