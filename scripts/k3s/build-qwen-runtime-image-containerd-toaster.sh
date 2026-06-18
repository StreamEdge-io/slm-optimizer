#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
containerfile="${SLM_QWEN_RUNTIME_CONTAINERFILE:-$repo_root/infra/images/slm-optimizer-qwen-runtime.Containerfile}"
base_image="${SLM_QWEN_RUNTIME_BASE_IMAGE:-vllm/vllm-openai:v0.21.0}"
install_extras="${SLM_QWEN_RUNTIME_INSTALL_EXTRAS:-nas,tracking,benchmarks}"
image_repository="${SLM_QWEN_RUNTIME_IMAGE_REPOSITORY:-slm-optimizer}"
image_name="${SLM_QWEN_RUNTIME_IMAGE_NAME:-qwen-runtime}"
image_prefix="${SLM_QWEN_RUNTIME_IMAGE_PREFIX:-}"
containerd_address="${SLM_QWEN_CONTAINERD_ADDRESS:-/run/k3s/containerd/containerd.sock}"
containerd_namespace="${SLM_QWEN_CONTAINERD_NAMESPACE:-k8s.io}"
nerdctl_bin="${SLM_QWEN_NERDCTL_BIN:-nerdctl}"
buildctl_bin="${SLM_QWEN_BUILDCTL_BIN:-buildctl}"
k3s_bin="${SLM_QWEN_K3S_BIN:-/usr/local/bin/k3s}"
sudo_bin="${SLM_QWEN_SUDO_BIN:-sudo}"
verify_image="${SLM_QWEN_RUNTIME_VERIFY:-1}"
nerdctl_use_sudo="${SLM_QWEN_NERDCTL_USE_SUDO:-}"
buildctl_use_sudo="${SLM_QWEN_BUILDCTL_USE_SUDO:-}"
k3s_ctr_no_sudo="${SLM_QWEN_K3S_CTR_NO_SUDO:-0}"
dry_run=0
print_image=0
verify_only=0

usage() {
  cat <<USAGE
Usage: scripts/k3s/build-qwen-runtime-image-containerd-toaster.sh [options]

Build the tracked Qwen optimizer runtime image directly into toaster k3s containerd.

Options:
  --image IMAGE                 Full image reference. Overrides repository/tag defaults.
                                The script appends -<short-sha>-<timestamp>.
  --short-sha SHA               Override the git short SHA used in the generated tag suffix.
  --timestamp STAMP             Override the UTC timestamp used in the generated tag suffix.
  --base-image IMAGE            Runtime base image.
  --install-extras EXTRAS       Editable install extras.
  --containerfile PATH          Containerfile path.
  --containerd-address PATH     k3s containerd socket.
  --containerd-namespace NAME   containerd namespace visible to k3s.
  --nerdctl-bin PATH            nerdctl binary.
  --buildctl-bin PATH           buildctl binary.
  --k3s-bin PATH                k3s binary used for verification.
  --sudo-bin PATH               sudo binary.
  --sudo-nerdctl                Run nerdctl through sudo -n.
  --no-sudo-nerdctl             Run nerdctl without sudo.
  --sudo-buildctl               Run buildctl through sudo -n.
  --no-sudo-buildctl            Run buildctl without sudo.
  --sudo-k3s-ctr                Run k3s ctr through sudo -n.
  --no-sudo-k3s-ctr             Run k3s ctr without sudo.
  --skip-runtime-verify         Skip post-build import verification.
  --dry-run                     Print effective commands without checking host tools.
  --print-image                 Print the effective image reference and exit.
  --verify-only                 Verify the image exists in k3s containerd and exit.

Environment:
  SLM_QWEN_RUNTIME_IMAGE              Full image reference. Overrides repository/tag defaults.
                                      The script appends -<short-sha>-<timestamp>.
  SLM_QWEN_RUNTIME_IMAGE_REPOSITORY   Image repository when full image is not set. Default: slm-optimizer
  SLM_QWEN_RUNTIME_IMAGE_NAME         Image name/tag prefix when full image is not set. Default: qwen-runtime
  SLM_QWEN_RUNTIME_IMAGE_PREFIX       Explicit image prefix before suffix. Overrides repository/name defaults.
  SLM_QWEN_RUNTIME_SHORT_SHA          Short SHA suffix override. Default: git HEAD short SHA.
  SLM_QWEN_RUNTIME_TIMESTAMP          Timestamp suffix override. Default: current UTC stamp.
  SLM_QWEN_RUNTIME_BASE_IMAGE         Runtime base image. Default: vllm/vllm-openai:v0.21.0
  SLM_QWEN_RUNTIME_INSTALL_EXTRAS     Editable install extras. Default: nas,tracking,benchmarks
  SLM_QWEN_RUNTIME_CONTAINERFILE      Containerfile path. Default: infra/images/slm-optimizer-qwen-runtime.Containerfile
  SLM_QWEN_CONTAINERD_ADDRESS         k3s containerd socket. Default: /run/k3s/containerd/containerd.sock
  SLM_QWEN_CONTAINERD_NAMESPACE       containerd namespace visible to k3s. Default: k8s.io
  SLM_QWEN_NERDCTL_BIN                nerdctl binary. Default: nerdctl
  SLM_QWEN_BUILDCTL_BIN               buildctl binary. Default: buildctl
  SLM_QWEN_NERDCTL_USE_SUDO           Set to 0 to run nerdctl without sudo. Default: mirrors k3s ctr sudo policy.
  SLM_QWEN_BUILDCTL_USE_SUDO          Set to 0 to run buildctl without sudo. Default: mirrors nerdctl sudo policy.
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
    --image)
      image_prefix="${2:?--image requires a value}"
      shift
      ;;
    --short-sha)
      short_sha="${2:?--short-sha requires a value}"
      shift
      ;;
    --timestamp)
      stamp="${2:?--timestamp requires a value}"
      shift
      ;;
    --base-image)
      base_image="${2:?--base-image requires a value}"
      shift
      ;;
    --install-extras)
      install_extras="${2:?--install-extras requires a value}"
      shift
      ;;
    --containerfile)
      containerfile="${2:?--containerfile requires a value}"
      shift
      ;;
    --containerd-address)
      containerd_address="${2:?--containerd-address requires a value}"
      shift
      ;;
    --containerd-namespace)
      containerd_namespace="${2:?--containerd-namespace requires a value}"
      shift
      ;;
    --nerdctl-bin)
      nerdctl_bin="${2:?--nerdctl-bin requires a value}"
      shift
      ;;
    --buildctl-bin)
      buildctl_bin="${2:?--buildctl-bin requires a value}"
      shift
      ;;
    --k3s-bin)
      k3s_bin="${2:?--k3s-bin requires a value}"
      shift
      ;;
    --sudo-bin)
      sudo_bin="${2:?--sudo-bin requires a value}"
      shift
      ;;
    --sudo-nerdctl)
      nerdctl_use_sudo=1
      ;;
    --no-sudo-nerdctl)
      nerdctl_use_sudo=0
      ;;
    --sudo-buildctl)
      buildctl_use_sudo=1
      ;;
    --no-sudo-buildctl)
      buildctl_use_sudo=0
      ;;
    --sudo-k3s-ctr)
      k3s_ctr_no_sudo=0
      ;;
    --no-sudo-k3s-ctr)
      k3s_ctr_no_sudo=1
      ;;
    --skip-runtime-verify)
      verify_image=0
      ;;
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

short_sha="${short_sha:-${SLM_QWEN_RUNTIME_SHORT_SHA:-$(git -C "$repo_root" rev-parse --short=12 HEAD)}}"
stamp="${stamp:-${SLM_QWEN_RUNTIME_TIMESTAMP:-$(date -u +%Y%m%dT%H%M%SZ)}}"
image_prefix="${image_prefix:-${SLM_QWEN_RUNTIME_IMAGE:-}}"
image_prefix="${image_prefix:-${image_repository}:${image_name}}"
if [[ "$image_prefix" =~ -[0-9a-fA-F]{1,40}-[0-9]{8}T[0-9]{6}Z$ ]]; then
  image="$image_prefix"
else
  image="${image_prefix}-${short_sha}-${stamp}"
fi

if ((print_image)); then
  printf '%s\n' "$image"
  exit 0
fi

if [[ "$k3s_ctr_no_sudo" == "1" ]]; then
  ctr_cmd=("$k3s_bin" ctr --address "$containerd_address" --namespace "$containerd_namespace")
  ctr_uses_sudo=0
else
  ctr_cmd=("$sudo_bin" -n "$k3s_bin" ctr --address "$containerd_address" --namespace "$containerd_namespace")
  ctr_uses_sudo=1
fi

if [[ -z "$nerdctl_use_sudo" ]]; then
  if [[ "$k3s_ctr_no_sudo" == "1" ]]; then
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

if [[ -z "$buildctl_use_sudo" ]]; then
  buildctl_use_sudo="$nerdctl_use_sudo"
fi

if [[ "$buildctl_use_sudo" == "1" ]]; then
  buildctl_cmd=("$sudo_bin" -n "$buildctl_bin")
else
  buildctl_cmd=("$buildctl_bin")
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
buildkit_workers_cmd=("${buildctl_cmd[@]}" debug workers)
nerdctl_probe_cmd=("${nerdctl_cmd[@]}" --help)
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

require_sudo_command_allowed() {
  local command_label="$1"
  local hint="$2"
  shift 2

  require_command "$sudo_bin" \
    "Install sudo or set the relevant --no-sudo-* flag when direct access is permitted."
  if ! "$@" >/dev/null 2>&1; then
    printf 'sudo command preflight failed for %s with:' "$command_label" >&2
    print_command "$@" >&2
    printf '%s\n' "$hint" >&2
    exit 1
  fi
}

verify_ctr_prereqs() {
  if [[ ! -S "$containerd_address" ]]; then
    printf 'containerd socket does not exist: %s\n' "$containerd_address" >&2
    printf 'Set SLM_QWEN_CONTAINERD_ADDRESS or pass --containerd-address to the k3s containerd socket path.\n' >&2
    exit 1
  fi
  if ! "${image_list_cmd[@]}" >/dev/null 2>&1; then
    printf 'cannot list k3s containerd images with:' >&2
    print_command "${image_list_cmd[@]}" >&2
    printf 'Check --containerd-address, --containerd-namespace, --k3s-bin, and command-specific sudo policy for this exact image-list command.\n' >&2
    exit 1
  fi
}

verify_build_prereqs() {
  require_command "$nerdctl_bin" \
    "Install pinned nerdctl tooling on toaster or set SLM_QWEN_NERDCTL_BIN / pass --nerdctl-bin to its path."
  require_command "$buildctl_bin" \
    "Install BuildKit client tooling on toaster or set SLM_QWEN_BUILDCTL_BIN / pass --buildctl-bin to its path."
  if [[ "$nerdctl_use_sudo" == "1" ]]; then
    require_sudo_command_allowed "nerdctl build/run" \
      "Grant passwordless sudo for nerdctl, or pass --no-sudo-nerdctl / set SLM_QWEN_NERDCTL_USE_SUDO=0 when direct socket access is permitted." \
      "${nerdctl_probe_cmd[@]}"
  fi
  if ! "${buildkit_workers_cmd[@]}" >/dev/null 2>&1; then
    printf 'cannot reach BuildKit daemon with:' >&2
    print_command "${buildkit_workers_cmd[@]}" >&2
    printf 'Start BuildKit or adjust --buildctl-bin/--sudo-buildctl/--no-sudo-buildctl before starting the long image build. If sudo is enabled, grant NOPASSWD for this exact BuildKit worker check.\n' >&2
    exit 1
  fi
}

list_exact_image_ref() {
  "${image_list_cmd[@]}" | awk -v image="$image" '$1 == image { print; found = 1 } END { exit(found ? 0 : 1) }'
}

printf 'Building Qwen runtime image directly into k3s containerd:\n'
printf '  image: %s\n' "$image"
printf '  image prefix: %s\n' "$image_prefix"
printf '  image suffix short SHA: %s\n' "$short_sha"
printf '  image suffix timestamp: %s\n' "$stamp"
printf '  containerfile: %s\n' "$containerfile"
printf '  base image: %s\n' "$base_image"
printf '  install extras: %s\n' "$install_extras"
printf '  containerd address: %s\n' "$containerd_address"
printf '  containerd namespace: %s\n' "$containerd_namespace"
printf '  k3s ctr uses sudo: %s\n' "$ctr_uses_sudo"
printf '  nerdctl uses sudo: %s\n' "$nerdctl_use_sudo"
printf '  buildctl uses sudo: %s\n' "$buildctl_use_sudo"
printf '  image list command:'
print_command "${image_list_cmd[@]}"
printf '  BuildKit check command:'
print_command "${buildkit_workers_cmd[@]}"
printf '  nerdctl sudo preflight command:'
if [[ "$nerdctl_use_sudo" == "1" ]]; then
  print_command "${nerdctl_probe_cmd[@]}"
else
  printf ' skipped\n'
fi
printf '  build command:'
print_command "${build_cmd[@]}"
if [[ "$verify_image" == "1" ]]; then
  printf '  runtime verification command:'
  print_command "${verify_import_cmd[@]}"
else
  printf '  runtime verification command: skipped\n'
fi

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
