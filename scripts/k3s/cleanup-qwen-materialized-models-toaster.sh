#!/usr/bin/env bash
set -euo pipefail

delete=false
roots="${SLM_QWEN_CLEANUP_ROOTS:-/tmp}"
evidence_dir="${SLM_QWEN_CLEANUP_EVIDENCE_DIR:-/tmp/slm-optimizer-issue-163-cleanup-$(date -u +%Y%m%dT%H%M%SZ)}"
ssh_target="${SLM_QWEN_CLEANUP_SSH_TARGET:-streamedge@localhost}"

usage() {
  cat <<'USAGE'
Usage: scripts/k3s/cleanup-qwen-materialized-models-toaster.sh [--delete]

Inventory and optionally delete materialized Qwen model artifacts from previous
toaster optimization tests. The default mode is dry-run.

Environment:
  SLM_QWEN_CLEANUP_ROOTS        Space-separated roots to scan. Default: /tmp
  SLM_QWEN_CLEANUP_EVIDENCE_DIR Evidence output directory under /tmp by default
  SLM_QWEN_CLEANUP_SSH_TARGET   SSH target for kubectl fallback. Default: streamedge@localhost

The script only considers paths under slm-optimizer temporary output roots and
deletes candidate/checkpoint directories containing safetensors files. It writes
inventory and before/after evidence before removing anything.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --delete)
      delete=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

mkdir -p "$evidence_dir"

run_kubectl() {
  if kubectl "$@" >"$evidence_dir/kubectl.tmp" 2>"$evidence_dir/kubectl.err"; then
    cat "$evidence_dir/kubectl.tmp"
    return 0
  fi
  if command -v ssh >/dev/null 2>&1; then
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$ssh_target" \
      "KUBECONFIG=\${KUBECONFIG:-/etc/rancher/k3s/k3s.yaml} kubectl $*" \
      >"$evidence_dir/kubectl.tmp" 2>"$evidence_dir/kubectl.err" && {
        cat "$evidence_dir/kubectl.tmp"
        return 0
      }
  fi
  cat "$evidence_dir/kubectl.err" >&2 || true
  return 1
}

write_disk_evidence() {
  local suffix="$1"
  df -h / /tmp /home >"$evidence_dir/df-${suffix}.txt" 2>&1 || true
  df -B1 / /tmp /home >"$evidence_dir/df-${suffix}-bytes.txt" 2>&1 || true
  if run_kubectl get nodes -o wide >"$evidence_dir/kubectl-nodes-${suffix}.txt" 2>"$evidence_dir/kubectl-nodes-${suffix}.err"; then
    run_kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{range .status.conditions[?(@.type=="DiskPressure")]}{.status}{"\t"}{.message}{end}{"\n"}{end}' \
      >"$evidence_dir/kubectl-diskpressure-${suffix}.txt" 2>"$evidence_dir/kubectl-diskpressure-${suffix}.err" || true
  fi
}

inventory_file="$evidence_dir/qwen-materialized-model-inventory.tsv"
delete_list="$evidence_dir/delete-list.txt"
delete_log="$evidence_dir/delete.log"

is_safe_delete_path() {
  local path="$1"
  local path_real
  local root
  local root_real

  path_real="$(realpath -m "$path" 2>/dev/null || true)"
  [[ -n "$path_real" ]] || return 1
  case "$path_real" in
    */slm-optimizer-*|*/slm-optimizer-*/*)
      ;;
    *)
      return 1
      ;;
  esac

  for root in $roots; do
    [[ -d "$root" ]] || continue
    root_real="$(realpath -m "$root" 2>/dev/null || true)"
    [[ -n "$root_real" ]] || continue
    case "$path_real" in
      "$root_real"|"$root_real"/*)
        return 0
        ;;
    esac
  done
  return 1
}

write_disk_evidence before

: >"$delete_list"
raw_delete_list="$evidence_dir/delete-list.raw"
: >"$raw_delete_list"
for root in $roots; do
  [[ -d "$root" ]] || continue
  find "$root" \
    -path '*/slm-optimizer-*' \
    -type f \
    \( -name '*.safetensors' -o -name 'pytorch_model*.bin' \) \
    -printf '%h\n' >>"$raw_delete_list" 2>/dev/null || true
done
sort -u "$raw_delete_list" >"$delete_list"

{
  printf 'bytes\tpath\n'
  while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    bytes="$(du -sb "$path" 2>/dev/null | awk '{print $1}')"
    printf '%s\t%s\n' "${bytes:-0}" "$path"
  done <"$delete_list"
} >"$inventory_file"

total_bytes="$(awk 'NR > 1 { total += $1 } END { printf "%.0f", total }' "$inventory_file")"
total_gib="$((total_bytes / 1024 / 1024 / 1024))"
candidate_count="$(($(wc -l <"$delete_list") + 0))"

{
  echo "Evidence directory: $evidence_dir"
  echo "Candidate directories: $candidate_count"
  echo "Reclaimable bytes: $total_bytes"
  echo "Reclaimable GiB: $total_gib"
  echo "Mode: $([[ "$delete" == true ]] && echo delete || echo dry-run)"
} | tee "$evidence_dir/summary.txt"

if [[ "$delete" == true ]]; then
  : >"$delete_log"
  while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    if is_safe_delete_path "$path"; then
      echo "Deleting $path" | tee -a "$delete_log"
      rm -rf -- "$path"
    else
      echo "Skipping unsafe path outside configured slm-optimizer cleanup roots: $path" | tee -a "$delete_log"
    fi
  done <"$delete_list"
else
  echo "Dry-run only. Re-run with --delete to remove the listed directories." | tee -a "$evidence_dir/summary.txt"
fi

write_disk_evidence after

echo "Cleanup evidence written to $evidence_dir"
