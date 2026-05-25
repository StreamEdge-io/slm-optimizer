# SLM Serving Topologies

Issue #237 documents the Epic 9 serving topology options from ADR 0001 and separates toaster-demonstrated behavior from production-only MIG validation.

## Decision Summary

ADR 0001 selects a hybrid serving architecture:

- Ray Serve with vLLM is the primary SLM-native path for Qwen-like autoregressive candidates.
- Triton remains a supported production option for NVIDIA-standard deployments, TensorRT-LLM, mixed model serving, model repository governance, and comparison benchmarks.
- Full-GPU serving is preferred when maximizing throughput or producing final latency claims on toaster-class hardware.
- MIG-backed serving is a production isolation option on supported NVIDIA datacenter GPUs.
- Model-aware scheduling should choose a backend and GPU shape based on model, tenant, latency, throughput, and GPU pressure.

## Toaster Versus Production

Toaster can validate:

- k3s deployment mechanics for serving runtimes
- Ray Serve with vLLM control-plane behavior
- Hugging Face-style optimized Qwen candidate loading
- full-GPU serving on the available validation GPUs
- selected Triton compatibility checks or deployments when a candidate is packaged into a Triton model repository
- Prometheus/Grafana evidence for pod health, request behavior, GPU utilization, and serving errors where practical

Toaster cannot validate:

- MIG isolation, because TITAN RTX does not support MIG
- production datacenter GPU scheduling behavior
- final latency claims for a MIG slice
- multi-tenant hardware isolation guarantees

Physical GPU `0` on toaster is reserved for the local display. Serving validation should use physical GPUs `1` and `2` only.

## Ray Serve With vLLM

Ray Serve with vLLM is the default Epic 9 serving path for optimized Qwen/SLM candidates.

Use this topology when:

- the candidate artifact is a Hugging Face-style causal LM directory
- the workload needs LLM-native batching and generation behavior
- the platform needs swarm-style routing across multiple SLM candidates
- the goal is toaster-demonstrable serving without extra conversion or TensorRT-LLM packaging

Expected validation:

- Ray cluster or Ray Serve deployment is healthy on k3s.
- vLLM workers load the selected candidate artifact.
- Requests route to the expected candidate.
- Serving pods are pinned away from physical GPU `0`.
- Metrics and logs identify model errors, request health, and GPU utilization where available.

## Triton

Triton is a supported production-serving option, not the default path for raw Qwen materialization artifacts.

Use this topology when:

- the candidate has been converted to a TensorRT-LLM engine and Triton model repository
- the model is exported to ONNX or TensorRT plan format with a valid `config.pbtxt`
- a Python backend wrapper is acceptable for compatibility validation
- strict model repository governance or mature Triton operational conventions are required
- mixed model types need one NVIDIA-standard serving control plane

For current Hugging Face-style Qwen candidates, Triton generally requires packaging before serving. Ray/vLLM remains the direct-loading path.

Expected validation:

- model repository layout is captured
- `config.pbtxt` and backend-specific files are present
- Triton server health endpoint is ready
- inference endpoint output or blocker details are captured
- metrics endpoint evidence is captured where a server is running

## Full-GPU Serving

Full-GPU serving assigns a serving runtime or worker to an entire physical GPU.

Use this topology when:

- validating toaster runtime behavior on TITAN RTX hardware
- producing the cleanest toaster latency measurements
- maximizing single-model throughput
- avoiding shared non-MIG GPU contention in benchmark evidence

Final latency claims on toaster should be measured on an otherwise idle validation GPU. If multiple serving workers share a non-MIG GPU, report those results as shared-load measurements, not isolated candidate latency.

## MIG-Backed Serving

MIG-backed serving partitions supported datacenter GPUs into isolated GPU instances.

Use this topology when:

- production hardware supports MIG
- tenant or workload isolation matters
- predictable resource allocation matters more than exposing a whole GPU
- multiple SLMs can fit within appropriately sized MIG slices

Do not claim MIG validation from toaster. A MIG-backed validation plan needs MIG-capable hardware such as supported A100, A30, H100, H200, or newer datacenter GPUs.

Production MIG evidence should include:

- GPU model and MIG support
- MIG profile and slice allocation
- Kubernetes device plugin visibility for MIG resources
- pod resource requests and placement
- benchmark isolation notes
- latency and throughput results per slice

## Hybrid Serving

The production architecture should support multiple serving shapes at once:

| Workload need | Preferred shape |
| --- | --- |
| Direct Hugging Face Qwen serving | Ray Serve with vLLM |
| TensorRT-LLM optimized deployment | Triton |
| Clean final latency benchmark | idle full GPU or isolated MIG slice |
| Tenant isolation | MIG-backed serving where supported |
| Mixed model repository governance | Triton |
| Swarm routing across SLM candidates | Ray Serve with vLLM, with model-aware routing |

Hybrid serving should make routing and placement decisions from explicit inputs:

- model ID and candidate ID
- artifact format and serving compatibility
- model size and memory footprint
- expected context length and generation settings
- latency target and throughput target
- tenant or isolation requirement
- backend capability: Ray/vLLM, Triton, TensorRT-LLM, Python backend
- GPU pressure and available memory
- hardware shape: full GPU, shared non-MIG GPU, or MIG slice
- benchmark intent: smoke, shared-load throughput, or final isolated latency claim

## Benchmark Reporting Rules

Every Epic 9 benchmark report should state:

- serving backend
- candidate artifact path or model repository path
- hardware identity and GPU allocation
- whether the run used full GPU, shared non-MIG GPU, or MIG slice
- whether the measurement is eligible for final latency claims
- concurrent request and model count
- p50/p95 latency, throughput, errors, and GPU utilization

Use these labels consistently:

- `isolated_full_gpu`: one latency-sensitive serving workload on an otherwise idle full GPU
- `shared_non_mig_gpu`: multiple workers or models sharing one physical GPU without MIG isolation
- `isolated_mig_slice`: one latency-sensitive serving workload on one MIG slice
- `compatibility_only`: endpoint or packaging validation that is not latency evidence

## Validation Runbooks

Related architecture and validation references:

- ADR 0001: `docs/arch/ADR/0001-slm-swarm-serving-architecture.md`
- Qwen candidate materialization: `docs/runbooks/qwen-candidate-materialization.md`
- Qwen candidate benchmark: `docs/runbooks/qwen-candidate-benchmark.md`
- Qwen multi-objective candidate generation: `docs/runbooks/qwen-multi-objective-tinybenchmarks.md`
- k3s toaster baseline: `docs/runbooks/k3s-toaster.md`
- GPU operator toaster validation: `docs/runbooks/gpu-operator-toaster-validation.md`
- KubeRay toaster deployment: `docs/runbooks/kuberay-toaster.md`
