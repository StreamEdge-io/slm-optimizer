#!/usr/bin/env bash
set -euo pipefail

candidate_dir="${1:-${SLM_QWEN_CANDIDATE_DIR:-}}"
output_path="${2:-${SLM_TRITON_COMPATIBILITY_REPORT:-}}"

usage() {
  cat <<'USAGE'
Usage:
  scripts/k3s/validate-triton-qwen-candidate-compatibility.sh <candidate-dir> [output-json]

Environment alternatives:
  SLM_QWEN_CANDIDATE_DIR              Candidate directory to inspect.
  SLM_TRITON_COMPATIBILITY_REPORT     Optional output JSON path.

The script inspects a materialized Qwen candidate artifact and reports whether it is
directly loadable by Triton, or whether it needs TensorRT-LLM, ONNX/TensorRT, or
Python-backend packaging first.
USAGE
}

if [[ -z "$candidate_dir" ]]; then
  usage >&2
  exit 2
fi

if [[ ! -d "$candidate_dir" ]]; then
  echo "Candidate directory not found: $candidate_dir" >&2
  exit 2
fi

if [[ -z "$output_path" ]]; then
  output_path="$candidate_dir/triton-compatibility-report.json"
fi

python3 - "$candidate_dir" "$output_path" <<'PY'
import json
import sys
from pathlib import Path

candidate_dir = Path(sys.argv[1]).resolve()
output_path = Path(sys.argv[2]).resolve()

files = {path.name for path in candidate_dir.iterdir() if path.is_file()}
required_hf = ("config.json", "tokenizer.json")
weight_suffixes = (".safetensors", ".bin")
has_hf_config = all(name in files for name in required_hf)
has_hf_weights = any(path.suffix in weight_suffixes for path in candidate_dir.iterdir() if path.is_file())
has_manifest = "manifest.json" in files
has_pruning_metadata = "pruning_metadata.json" in files
has_triton_config = "config.pbtxt" in files
has_onnx = any(path.suffix == ".onnx" for path in candidate_dir.iterdir() if path.is_file())
has_plan = any(path.suffix == ".plan" for path in candidate_dir.iterdir() if path.is_file())
has_python_backend = "model.py" in files and has_triton_config

direct_triton_supported = bool(has_triton_config and (has_onnx or has_plan or has_python_backend))
packaging_options = []
if has_hf_config and has_hf_weights:
    packaging_options.extend(
        [
            "TensorRT-LLM engine export plus Triton model repository config",
            "ONNX/TensorRT export plus Triton model repository config",
            "Triton Python backend wrapper that loads the Hugging Face artifact",
        ]
    )

payload = {
    "schema_version": "qwen-triton-compatibility-v1",
    "candidate_dir": str(candidate_dir),
    "artifact_shape": {
        "huggingface_config_present": has_hf_config,
        "huggingface_weights_present": has_hf_weights,
        "manifest_present": has_manifest,
        "pruning_metadata_present": has_pruning_metadata,
        "triton_config_present": has_triton_config,
        "onnx_present": has_onnx,
        "tensorrt_plan_present": has_plan,
        "python_backend_present": has_python_backend,
    },
    "direct_triton_supported": direct_triton_supported,
    "compatibility_status": "direct_triton_model_repository" if direct_triton_supported else "requires_packaging",
    "packaging_options": packaging_options,
    "comparison_summary": {
        "ray_vllm": "Preferred for current Hugging Face-style Qwen candidate artifacts.",
        "triton": "Supported production option after packaging, conversion, or Python backend wrapping.",
    },
}

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
print(json.dumps(payload, sort_keys=True))
PY
