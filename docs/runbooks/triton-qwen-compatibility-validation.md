# Triton Qwen Compatibility Validation

Issue #236 validates Triton as the NVIDIA-standard comparison and compatibility path for optimized Qwen/SLM candidates. ADR 0001 keeps Ray Serve with vLLM as the primary SLM-native path and keeps Triton as a supported production option for TensorRT-LLM, mixed model serving, model repository governance, mature Prometheus metrics, and NVIDIA-standard deployments.

## Artifact Compatibility

Current Qwen materialization writes Hugging Face-style candidate directories:

- `config.json`
- `tokenizer.json` and tokenizer config files
- `model.safetensors` or equivalent Hugging Face weight shards
- `manifest.json`
- `pruning_metadata.json`
- `README.md`

Those artifacts are directly aligned with Transformers and vLLM. They are not, by themselves, a complete Triton model repository because Triton expects a backend-specific model layout and `config.pbtxt`.

| Candidate artifact shape | Triton status | Notes |
| --- | --- | --- |
| Hugging Face Qwen directory from `qwen_candidate_materialization` | Requires packaging | Best near-term path remains Ray/vLLM. Triton needs a wrapper or conversion step. |
| TensorRT-LLM engine with Triton model repository config | Supported production target | Preferred Triton path for optimized autoregressive LLM serving when TensorRT-LLM packaging is available. |
| ONNX or TensorRT plan with `config.pbtxt` | Supported for compatible exported graphs | Useful for non-LLM or graph-exportable models; Qwen generation may require extra runtime logic. |
| Triton Python backend wrapper around Transformers | Compatibility option | Useful for API and metrics validation, but it is not a performance-equivalent substitute for TensorRT-LLM or vLLM. |

## Compatibility Script

Inspect a materialized candidate directory:

```bash
scripts/k3s/validate-triton-qwen-candidate-compatibility.sh \
  /tmp/slm-optimizer-qwen-multi-objective/trial-0002/finalist-materialization/trial-0002-abcdef0 \
  /tmp/triton-compatibility-report.json
```

The script writes a JSON report with:

- detected Hugging Face, Triton, ONNX, TensorRT plan, and Python backend files
- `direct_triton_supported`
- `compatibility_status`
- packaging options for Triton
- short Ray/vLLM versus Triton comparison summary

For current Hugging Face-style Qwen candidates, the expected result is `compatibility_status=requires_packaging` unless the candidate directory has already been converted into a Triton model repository.

## Toaster-Compatible Validation

Use this path for Epic 9 toaster evidence before building a full Triton deployment:

1. Materialize or locate an optimized Qwen finalist candidate.
2. Run `scripts/k3s/validate-triton-qwen-candidate-compatibility.sh` against the candidate directory.
3. Record the candidate directory path, generated report path, and report JSON.
4. If a Triton model repository is available, validate the repository shape:

   ```bash
   find /tmp/triton-model-repository -maxdepth 3 -type f | sort
   ```

5. If a Triton server is deployed, capture server status and metrics endpoint evidence:

   ```bash
   kubectl -n slm-serving get pods,svc
   kubectl -n slm-serving logs deploy/triton-server --tail=100
   kubectl -n slm-serving port-forward svc/triton-server 8000:8000 8002:8002
   curl -fsS http://127.0.0.1:8000/v2/health/ready
   curl -fsS http://127.0.0.1:8002/metrics | head
   ```

Use the server checks only when a packaged Triton model repository exists. Do not treat a raw Hugging Face Qwen directory as a complete Triton deployment.

## Ray/vLLM Comparison

Ray Serve with vLLM is the primary path for current optimized Qwen candidates because it can load Hugging Face-style causal LM artifacts directly and provides LLM-native batching, generation, and routing behavior.

Triton remains valuable when the deployment needs:

- TensorRT-LLM acceleration and NVIDIA-standard serving patterns
- a strict model repository layout and model version governance
- mature Triton metrics and operational conventions
- mixed model types beyond autoregressive SLMs
- compatibility comparison against Ray/vLLM under the same resource isolation

## Evidence Template

Capture this evidence in issue and PR validation:

```text
Candidate artifact:
Compatibility report:
direct_triton_supported:
compatibility_status:
Packaging path selected or blocker:
Triton model repository files:
Triton server status:
Endpoint output or blocker:
Metrics endpoint evidence:
Ray/vLLM comparison notes:
```

## References

- ADR: `docs/arch/ADR/0001-slm-swarm-serving-architecture.md`
- Candidate materialization: `docs/runbooks/qwen-candidate-materialization.md`
- Qwen multi-objective runs: `docs/runbooks/qwen-multi-objective-tinybenchmarks.md`
