# ADR 0002: Triton Qwen Candidate Compatibility

## Status

Accepted

## Date

2026-05-25

## Context

ADR 0001 selects Ray Serve with vLLM as the primary SLM-native serving path for Qwen-style optimized candidates, while retaining NVIDIA Triton Inference Server as a supported production architecture option.

Current Qwen candidate materialization produces Hugging Face-style model directories with model config, tokenizer assets, weights, manifests, pruning metadata, and a model card. This artifact shape is directly useful for Transformers and vLLM. It is not, by itself, a complete Triton model repository because Triton requires a backend-specific repository layout and model configuration such as `config.pbtxt`.

Issue 9.5 needs to document the Triton compatibility position without changing current scripts or operating procedures.

## Decision

Do not add Triton validation scripts or runbook-driven operational changes in this issue.

Document Triton compatibility as an architecture decision:

- Raw Hugging Face-style Qwen candidate directories require packaging before they are directly usable as Triton deployments.
- Ray Serve with vLLM remains the default near-term serving path for current optimized Qwen candidates.
- Triton remains a supported production option after packaging, conversion, or backend wrapping.
- Triton compatibility work should be implemented in later issues only when the platform chooses a concrete packaging path.

The acceptable Triton packaging paths are:

- TensorRT-LLM engine export plus a Triton model repository.
- ONNX or TensorRT plan export plus `config.pbtxt`, where the model architecture and generation behavior support that export path.
- Triton Python backend wrapper around the Hugging Face artifact for compatibility validation, not as a performance-equivalent substitute for TensorRT-LLM or vLLM.

## Consequences

This issue produces documentation only. It does not change k3s scripts, validation jobs, launcher behavior, current runbooks, or current serving operations.

Future Triton implementation issues must explicitly choose a packaging path before adding scripts, runbooks, or live toaster validation. A raw Qwen candidate directory should not be described as a Triton-ready artifact unless it has been converted into a Triton-compatible model repository.

Benchmark and serving reports must clearly separate:

- Hugging Face/vLLM-ready candidate artifacts.
- Triton-compatible packaged artifacts.
- Triton comparison results, if a packaged model repository exists.

## References

- Epic 9: https://github.com/StreamEdge-io/slm-optimizer/issues/151
- Issue 9.5: https://github.com/StreamEdge-io/slm-optimizer/issues/236
- ADR 0001: `docs/arch/ADR/0001-slm-swarm-serving-architecture.md`
- NVIDIA Triton Inference Server documentation: https://docs.nvidia.com/deeplearning/triton-inference-server/
- TensorRT-LLM documentation: https://nvidia.github.io/TensorRT-LLM/
