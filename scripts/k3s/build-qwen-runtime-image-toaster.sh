#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
containerfile="${SLM_QWEN_RUNTIME_CONTAINERFILE:-$repo_root/infra/images/slm-optimizer-qwen-runtime.Containerfile}"
base_image="${SLM_QWEN_RUNTIME_BASE_IMAGE:-vllm/vllm-openai:v0.21.0}"
install_extras="${SLM_QWEN_RUNTIME_INSTALL_EXTRAS:-nas,tracking,benchmarks}"
image_repository="${SLM_QWEN_RUNTIME_IMAGE_REPOSITORY:-slm-optimizer}"
verify_image="${SLM_QWEN_RUNTIME_VERIFY:-1}"
dry_run=0
print_image=0

usage() {
  cat <<USAGE
Usage: scripts/k3s/build-qwen-runtime-image-toaster.sh [--dry-run] [--print-image]

Build the tracked Qwen optimizer runtime image for toaster validation.

Environment:
  SLM_QWEN_RUNTIME_IMAGE              Full image reference. Overrides repository/tag defaults.
  SLM_QWEN_RUNTIME_IMAGE_REPOSITORY   Image repository when full image is not set. Default: slm-optimizer
  SLM_QWEN_RUNTIME_IMAGE_TAG          Image tag when full image is not set. Default: qwen-runtime-<short-sha>-<UTC stamp>
  SLM_QWEN_RUNTIME_BASE_IMAGE         Runtime base image. Default: vllm/vllm-openai:v0.21.0
  SLM_QWEN_RUNTIME_INSTALL_EXTRAS     Editable install extras. Default: nas,tracking,benchmarks
  SLM_QWEN_RUNTIME_CONTAINERFILE      Containerfile path. Default: infra/images/slm-optimizer-qwen-runtime.Containerfile
  SLM_QWEN_RUNTIME_VERIFY             Run import verification in the built image. Default: 1

This script intentionally only builds and verifies the Docker image. The follow-on
containerd-native build path is tracked in issue #426.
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

created="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
build_cmd=(
  docker build
  --build-arg "SLM_OPTIMIZER_BASE_IMAGE=$base_image"
  --build-arg "SLM_OPTIMIZER_EXTRAS=$install_extras"
  --build-arg "SLM_OPTIMIZER_IMAGE_CREATED=$created"
  --build-arg "SLM_OPTIMIZER_IMAGE_REVISION=$short_sha"
  -t "$image"
  -f "$containerfile"
  "$repo_root"
)

printf 'Building Qwen runtime image with tracked Containerfile:\n'
printf '  image: %s\n' "$image"
printf '  containerfile: %s\n' "$containerfile"
printf '  base image: %s\n' "$base_image"
printf '  install extras: %s\n' "$install_extras"
printf '  command:'
printf ' %q' "${build_cmd[@]}"
printf '\n'

if ((dry_run)); then
  exit 0
fi

"${build_cmd[@]}"
docker image inspect "$image" --format 'docker image {{.Id}} {{.RepoTags}}'

if [[ "$verify_image" == "1" ]]; then
  docker run --rm --entrypoint python3 "$image" -c 'import slm_optimizer; print("slm_optimizer import ok")'
fi

printf 'Built Qwen runtime image: %s\n' "$image"
