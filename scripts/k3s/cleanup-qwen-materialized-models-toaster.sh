#!/usr/bin/env bash
set -euo pipefail

delete=false
roots="${SLM_QWEN_CLEANUP_ROOTS:-/tmp /var/lib/slm-optimizer ${HOME}/.cache/huggingface}"
cleanup_matchers="${SLM_QWEN_CLEANUP_PATH_MATCHERS:-slm-optimizer-* qwen-*}"
use_sudo="${SLM_QWEN_CLEANUP_USE_SUDO:-0}"
evidence_dir="${SLM_QWEN_CLEANUP_EVIDENCE_DIR:-/tmp/slm-optimizer-issue-163-cleanup-$(date -u +%Y%m%dT%H%M%SZ)}"
ssh_target="${SLM_QWEN_CLEANUP_SSH_TARGET:-streamedge@localhost}"

usage() {
  cat <<'USAGE'
Usage: scripts/k3s/cleanup-qwen-materialized-models-toaster.sh [--delete]

Inventory and optionally delete materialized Qwen model artifacts from previous
toaster optimization tests. The default mode is dry-run.

Environment:
  SLM_QWEN_CLEANUP_ROOTS        Space-separated roots to scan. Default: /tmp /var/lib/slm-optimizer ${HOME}/.cache/huggingface
  SLM_QWEN_CLEANUP_PATH_MATCHERS Space-separated path matchers under roots. Default: 'slm-optimizer-* qwen-*'
  SLM_QWEN_CLEANUP_USE_SUDO      Set to 1 to use sudo rm for directories that fail normal deletion.
  SLM_QWEN_CLEANUP_EVIDENCE_DIR Evidence output directory under /tmp by default
  SLM_QWEN_CLEANUP_SSH_TARGET   SSH target for kubectl fallback. Default: streamedge@localhost

The script only considers paths under temporary output roots and candidate
directories containing safetensors or pytorch model files matching the configured
path matchers. It writes inventory and before/after evidence before removing
anything.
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
safe_delete_list="$evidence_dir/delete-list.safe.txt"
delete_log="$evidence_dir/delete.log"
skip_list="$evidence_dir/delete-list.skip.txt"

bytes_to_gigabytes() {
  local bytes="$1"
  awk -v b="$bytes" 'BEGIN { printf "%.2f", b / 1000 / 1000 / 1000 }'
}

is_safe_delete_path() {
  local path="$1"
  local path_real
  local matcher
  local root
  local root_real
  local matched=false

  path_real="$(realpath -m "$path" 2>/dev/null || true)"
  [[ -n "$path_real" ]] || return 1

  for matcher in $cleanup_matchers; do
    case "$path_real" in
      */$matcher|*/$matcher/*)
        matched=true
        break
        ;;
      *)
        continue
    esac
  done
  [[ "$matched" == true ]] || return 1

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

: >"$delete_list"
: >"$safe_delete_list"
: >"$skip_list"
raw_delete_list="$evidence_dir/delete-list.raw"
: >"$raw_delete_list"
for root in $roots; do
  [[ -d "$root" ]] || continue
  find "$root" \
    -type f \
    \( -name '*.safetensors' -o -name 'pytorch_model*.bin' \) \
    -printf '%h\n' >>"$raw_delete_list" 2>/dev/null || true
done
sort -u "$raw_delete_list" >"$delete_list"

while IFS= read -r path; do
  [[ -n "$path" ]] || continue
  if is_safe_delete_path "$path"; then
    echo "$path" >>"$safe_delete_list"
  else
    echo "$path" >>"$skip_list"
  fi
done <"$delete_list"

{
  printf 'bytes\tpath\n'
  while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    bytes="$(du -sb "$path" 2>/dev/null | awk '{print $1}')"
    printf '%s\t%s\n' "${bytes:-0}" "$path"
  done <"$safe_delete_list"
} >"$inventory_file"

total_bytes="$(awk 'NR > 1 { total += $1 } END { printf "%.0f", total }' "$inventory_file")"
total_gb="$(bytes_to_gigabytes "$total_bytes")"
candidate_count="$(($(wc -l <"$safe_delete_list") + 0))"

write_disk_evidence before
root_df_before="$(awk 'NR==2 {print $2, $3, $4, $5, $6}' "$evidence_dir/df-before.txt" 2>/dev/null || true)"
if [[ -z "$root_df_before" ]]; then
  root_df_before="/ unavailable"
fi

if [[ "$delete" == true ]]; then
  : >"$delete_log"
  while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    echo "Deleting $path" | tee -a "$delete_log"
    if ! rm -rf -- "$path" >>"$delete_log" 2>&1; then
      if [[ "$use_sudo" == "1" ]]; then
        if sudo -n rm -rf -- "$path" >>"$delete_log" 2>&1; then
          echo "  Deleted with sudo: $path" | tee -a "$delete_log"
        else
          echo "  ERROR: failed to delete $path (permission or lock). Re-run with elevated permissions if this should be removed." | tee -a "$delete_log"
        fi
      else
        echo "  ERROR: failed to delete $path (permission or lock). Re-run with elevated permissions if this should be removed." | tee -a "$delete_log"
      fi
    else
      echo "  Deleted: $path" | tee -a "$delete_log"
    fi
  done <"$safe_delete_list"
else
  :
fi

write_disk_evidence after
root_df_after="$(awk 'NR==2 {print $2, $3, $4, $5, $6}' "$evidence_dir/df-after.txt" 2>/dev/null || true)"
if [[ -z "$root_df_after" ]]; then
  root_df_after="/ unavailable"
fi

{
  echo "Evidence directory: $evidence_dir"
  echo "Candidate directories: $candidate_count"
  echo "Total discovered paths under scan roots: $(( $(wc -l <"$delete_list") + 0 ))"
  echo "Reclaimable (GB): $total_gb"
  echo "Mode: $([[ "$delete" == true ]] && echo delete || echo dry-run)"
  if [[ "$delete" == false ]]; then
    echo "Dry-run only. Re-run with --delete to remove the listed directories."
  fi
  echo "Root filesystem before: $root_df_before"
  echo "Root filesystem after:  $root_df_after"
} | tee "$evidence_dir/summary.txt"

echo "Candidate directories (safe for deletion):"
if [[ -s "$safe_delete_list" ]]; then
  sort -t$'\t' -k1,1nr "$inventory_file" | while IFS=$'\t' read -r bytes path; do
    [[ "$bytes" == "bytes" ]] && continue
    [[ -n "$path" ]] || continue
    printf '  %s (%s GB)\n' "$path" "$(bytes_to_gigabytes "$bytes")"
  done
else
  echo "  (none)"
fi

echo "Cleanup evidence written to $evidence_dir"
