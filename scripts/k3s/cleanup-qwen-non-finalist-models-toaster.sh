#!/usr/bin/env bash
set -euo pipefail

delete=false
run_root="${SLM_QWEN_NON_FINALIST_CLEANUP_ROOT:-/var/lib/slm-optimizer/qwen-multi-objective}"
report_path="${SLM_QWEN_NON_FINALIST_CLEANUP_REPORT:-}"
evidence_dir="${SLM_QWEN_NON_FINALIST_CLEANUP_EVIDENCE_DIR:-/tmp/slm-optimizer-nonfinalist-cleanup-$(date -u +%Y%m%dT%H%M%SZ)}"
use_sudo="${SLM_QWEN_NON_FINALIST_CLEANUP_USE_SUDO:-0}"
include_non_model_artifacts="${SLM_QWEN_NON_FINALIST_INCLUDE_NONMODEL_ARTIFACTS:-0}"
cleanup_target="${SLM_QWEN_NON_FINALIST_CLEANUP_TARGET:-non-finalists}"

usage() {
  cat <<'USAGE'
Usage: scripts/k3s/cleanup-qwen-non-finalist-models-toaster.sh [options]

Remove model artifacts from a Qwen multi-objective run using
the run report as the retention source of truth.

Options:
  --run-root <path>      Run output root containing trial-* directories.
                         Default: /var/lib/slm-optimizer/qwen-multi-objective
  --report <path>        Path to qwen-multi-objective-report.json.
                         Default: <run-root>/qwen-multi-objective-report.json
  --target <finalists|non-finalists|both>
                         Select which trials to target.
                         Default: non-finalists

  --delete               Delete paths. Omit for dry-run (default).
  --evidence-dir <path>  Evidence output directory.
                         Default: /tmp/slm-optimizer-nonfinalist-cleanup-<timestamp>
  --include-benchmark-artifacts
                         Also remove non-model artifact directories (tinybenchmarks/benchmark trees).
                         Default: off (model-only directories).
  -h, --help             Show this help.

Environment:
  SLM_QWEN_NON_FINALIST_CLEANUP_ROOT        Run output root
  SLM_QWEN_NON_FINALIST_CLEANUP_REPORT       Report path (or via --report)
  SLM_QWEN_NON_FINALIST_CLEANUP_EVIDENCE_DIR  Evidence directory path
  SLM_QWEN_NON_FINALIST_CLEANUP_USE_SUDO     Set to 1 to use sudo for deletion
  SLM_QWEN_NON_FINALIST_INCLUDE_NONMODEL_ARTIFACTS
                                             Set to 1 to include non-model artifacts.
  SLM_QWEN_NON_FINALIST_CLEANUP_TARGET      Set to finalists, non-finalists, or both.
                                           Default: non-finalists
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root)
      run_root="$2"
      shift 2
      ;;
    --report)
      report_path="$2"
      shift 2
      ;;
    --evidence-dir)
      evidence_dir="$2"
      shift 2
      ;;
    --include-benchmark-artifacts)
      include_non_model_artifacts="1"
      shift
      ;;
    --target)
      cleanup_target="$2"
      case "$cleanup_target" in
        finalists|non-finalists|both)
          ;;
        *)
          echo "Invalid --target value: $cleanup_target" >&2
          echo "Valid values: finalists, non-finalists, both" >&2
          exit 2
          ;;
      esac
      shift 2
      ;;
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

if [[ -z "$report_path" ]]; then
  report_path="$run_root/qwen-multi-objective-report.json"
fi

if [[ ! -f "$report_path" ]]; then
  echo "report not found: $report_path" >&2
  echo "pass --report with the correct qwen-multi-objective-report.json" >&2
  exit 1
fi

if ! command -v jq >/dev/null 2>&1; then
  echo "jq is required but not installed" >&2
  exit 1
fi

if [[ ! -d "$run_root" ]]; then
  echo "run root not found: $run_root" >&2
  exit 1
fi

mkdir -p "$evidence_dir"

write_disk_evidence() {
  local suffix="$1"
  df -h / /tmp /home >"$evidence_dir/df-${suffix}.txt" 2>&1 || true
}

bytes_to_gigabytes() {
  local bytes="$1"
  awk -v b="$bytes" 'BEGIN { printf "%.2f", b / 1000 / 1000 / 1000 }'
}

is_model_artifact_dir() {
  local path="$1"
  find "$path" -type f \( -name '*.safetensors' -o -name 'pytorch_model*.bin' \) | grep -q .
}

normalize_trial_number() {
  local trial_number="$1"
  if [[ -z "$trial_number" ]]; then
    echo ""
    return
  fi

  # Strip non-digits while keeping zero-padded and non-padded ids compatible.
  trial_number="${trial_number//[^0-9]/}"

  if [[ "$trial_number" =~ ^[0-9]+$ ]]; then
    printf "%04d" "$((10#$trial_number))"
    return
  fi

  echo "$trial_number"
}

add_if_present() {
  local path="$1"
  if [[ -d "$path" ]]; then
    if is_model_artifact_dir "$path" || [[ "$include_non_model_artifacts" == "1" ]]; then
      echo "$path" >> "$delete_list"
    fi
  fi
}

delete_list="$evidence_dir/delete-list.txt"
skip_list="$evidence_dir/delete-list.skip.txt"
inventory_file="$evidence_dir/qwen-nonfinalist-model-inventory.tsv"
delete_log="$evidence_dir/delete.log"

: >"$delete_list"
: >"$skip_list"

finalist_lookup="$evidence_dir/finalist-trials.txt"
jq -r '.trials[] | select(.finalist_candidate == true) | .trial_number' "$report_path" | sort -u >"$finalist_lookup"
if [[ ! -s "$finalist_lookup" ]]; then
  echo "No finalist trials found in report. If this is unexpected, verify schema / run path." | tee "$evidence_dir/notes.txt"
fi

declare -A finalist
while IFS= read -r trial; do
  [[ -z "$trial" ]] && continue
  normalized_trial="$(normalize_trial_number "$trial")"
  if [[ -n "$normalized_trial" ]]; then
    finalist["$normalized_trial"]=1
  fi
  # Keep the report value as-is in case upstream formats are inconsistent.
  finalist["$trial"]=1
done <"$finalist_lookup"

shopt -s nullglob
for trial_dir in "$run_root"/trial-*; do
  trial_name="$(basename "$trial_dir")"
  trial_number="${trial_name#trial-}"
  if [[ ! -d "$trial_dir" || ! "$trial_number" =~ ^[0-9]{4}$ ]]; then
    echo "$trial_dir" >> "$skip_list"
    continue
  fi
  normalized_trial_number="$(normalize_trial_number "$trial_number")"
  is_finalist=false
  if [[ -n "${finalist["$trial_number"]+x}" ]] || [[ -n "${finalist["$normalized_trial_number"]+x}" ]]; then
    is_finalist=true
  fi

  case "$cleanup_target" in
    finalists)
      [[ "$is_finalist" == true ]] || continue
      ;;
    non-finalists)
      [[ "$is_finalist" == false ]] || continue
      ;;
    both)
      ;;
    *)
      echo "Unsupported cleanup target: $cleanup_target" >&2
      exit 2
      ;;
  esac

  add_if_present "$trial_dir/calibration-materialization"
  add_if_present "$trial_dir/finalist-materialization"
  add_if_present "$trial_dir/materialization"
  add_if_present "$trial_dir/calibration-tinybenchmarks"
  add_if_present "$trial_dir/finalist-tinybenchmarks"
  add_if_present "$trial_dir/tinybenchmarks"
  add_if_present "$trial_dir/calibration-benchmark"
  add_if_present "$trial_dir/finalist-benchmark"
  add_if_present "$trial_dir/benchmark"
  for checkpoint_dir in "$trial_dir"/checkpoint-*-materialization "$trial_dir"/checkpoint-*-tinybenchmarks "$trial_dir"/checkpoint-*-benchmark; do
    add_if_present "$checkpoint_dir"
  done
done
shopt -u nullglob

sort -u "$delete_list" > "$delete_list".sorted
mv "$delete_list".sorted "$delete_list"
safe_delete_count="$(wc -l < "$delete_list")"

{
  printf 'bytes\tpath\n'
  while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    bytes="$(du -sb "$path" 2>/dev/null | awk '{print $1}')"
    printf '%s\t%s\n' "${bytes:-0}" "$path"
  done <"$delete_list"
} >"$inventory_file"

total_bytes="$(awk 'NR > 1 { total += $1 } END { printf "%.0f", total }' "$inventory_file")"
total_gb="$(bytes_to_gigabytes "$total_bytes")"

write_disk_evidence before

{
  echo "Evidence directory: $evidence_dir"
  echo "Run root: $run_root"
  echo "Run report: $report_path"
  echo "Cleanup target: $cleanup_target"
  echo "Candidate directories: $safe_delete_count"
  echo "Reclaimable (GB): $total_gb"
  echo "Mode: $([[ "$delete" == true ]] && echo delete || echo dry-run)"
  if [[ "$delete" == false ]]; then
    echo "Dry-run only. Re-run with --delete to remove the listed directories."
  fi
} | tee "$evidence_dir/summary.txt"

echo "Candidate directories:"
if [[ "$safe_delete_count" -gt 0 ]]; then
  sort -t$'\t' -k1,1nr "$inventory_file" | while IFS=$'\t' read -r bytes path; do
    [[ "$bytes" == "bytes" ]] && continue
    printf '  %s (%s GB)\n' "$path" "$(bytes_to_gigabytes "$bytes")"
  done
else
  echo "  (none)"
fi

if [[ "$delete" == true ]]; then
  : >"$delete_log"
  while IFS= read -r path; do
    [[ -n "$path" ]] || continue
    echo "Deleting $path" | tee -a "$delete_log"
    if rm -rf -- "$path" >>"$delete_log" 2>&1; then
      echo "  Deleted: $path" | tee -a "$delete_log"
    elif [[ "$use_sudo" == "1" ]]; then
      if sudo -n rm -rf -- "$path" >>"$delete_log" 2>&1; then
        echo "  Deleted with sudo: $path" | tee -a "$delete_log"
      else
        echo "  ERROR: failed to delete $path" | tee -a "$delete_log"
      fi
    else
      echo "  ERROR: failed to delete $path (permission or lock)." | tee -a "$delete_log"
    fi
  done <"$delete_list"
fi

write_disk_evidence after

echo "Cleanup evidence written to $evidence_dir"
