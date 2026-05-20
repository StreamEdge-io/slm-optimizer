# ADR 0001: SLM Swarm Serving Architecture

## Status

Accepted

## Date

2026-05-20

## Context

Epic 8 produces deployable Qwen optimization candidates. The next architecture question is how to serve a swarm of SLM candidates in a way that can be demonstrated on the toaster k3s cluster and later mapped to production GPU infrastructure.

The toaster validation host has Ubuntu 22.04, k3s, 2x NVIDIA TITAN RTX GPUs available for workload validation, and 128 GB RAM. Physical GPU `0` is reserved for the local display and must not be used for validation workloads. Serving and benchmark workloads on toaster should use physical GPUs `1` and `2` only.

Toaster can demonstrate a shared serving architecture with runtimes such as NVIDIA Triton Inference Server or vLLM. It cannot demonstrate Multi-Instance GPU (MIG), because TITAN RTX does not support MIG. MIG remains relevant for production deployment on supported NVIDIA datacenter GPUs when isolation, predictable resource allocation, or multi-tenant scheduling is required.

Latency benchmarking must remain true to the deployment shape. Running multiple latency-sensitive trials or serving workers on one non-MIG GPU can improve utilization, but it can also contaminate p95 latency measurements. Final latency claims should be measured on an otherwise idle full GPU or on an isolated MIG slice in production-class hardware.

## Decision

Create a separate Epic 9 for SLM swarm serving architecture and validation.

Use toaster to demonstrate the shared serving architecture:

- Deploy a serving runtime such as Triton or vLLM on k3s.
- Pin serving workloads to physical GPUs `1` and `2`; never use physical GPU `0`.
- Serve multiple optimized SLM candidates from a model repository.
- Measure single-model latency, swarm-style concurrent serving behavior, aggregate throughput, GPU utilization, model errors, and serving health.
- Export serving metrics into Prometheus/Grafana where practical.

Use a hybrid production architecture:

- Use full-GPU serving when maximizing throughput or producing final latency benchmark claims.
- Use MIG-backed serving on supported datacenter GPUs when isolation, predictable scheduling, or tenant separation matters.
- Use model-aware scheduling to route requests based on model size, latency target, tenant, GPU pressure, and backend capability.
- Treat MIG as an isolation primitive, not as the entire serving architecture.

## Options Considered

### Option 1: One Serving Worker Per Full GPU

Run one serving runtime or worker per physical GPU.

This is the best toaster baseline because it preserves clean latency measurements, is easy to reason about, and maps directly to the available TITAN RTX hardware. It does not provide hardware-enforced isolation between multiple models on the same GPU.

### Option 2: MIG-Backed SLM Swarm

Partition supported NVIDIA datacenter GPUs into MIG slices and schedule SLMs or tenant groups onto isolated GPU instances.

This is a valid production shape for a swarm of SLMs when isolation and predictable allocation matter. It is not demonstrable on toaster because TITAN RTX does not support MIG. Final production validation for this shape requires MIG-capable hardware such as supported A100, A30, H100, H200, or newer datacenter GPUs.

### Option 3: Triton or vLLM Shared Serving

Run a shared serving runtime that can host multiple model candidates and exercise concurrent model execution, batching, routing, and model repository management.

This is demonstrable on toaster and is the right near-term validation path. It can show whether swarm-style serving improves aggregate throughput or harms p95 latency under load. It should be paired with isolated final latency benchmarks.

### Option 4: Hybrid Serving Architecture

Combine full-GPU serving, MIG-backed isolation where available, and model-aware scheduling.

This is the selected production direction. It lets the platform use the right serving shape for each workload instead of treating every SLM candidate as if it has the same latency, throughput, isolation, and cost requirements.

## Consequences

Epic 9 should own SLM swarm serving work and stay separate from Epic 8 optimization work.

Toaster validation should prove the serving control plane, model repository layout, runtime deployment, GPU pinning, metrics, and benchmark harness. It should not claim MIG validation.

Production design should keep MIG as a first-class supported deployment shape for compatible hardware. It should also support full-GPU serving where that is better for throughput or benchmark integrity.

Benchmark reports must describe the resource isolation used for each measurement. A latency result measured under concurrent non-MIG GPU load should not be presented as an isolated candidate latency result.

## Validation Expectations

Future Epic 9 child issues should validate:

- Serving runtime deployment on toaster k3s.
- Runtime pods pinned to physical GPUs `1` and `2`.
- Model repository layout for optimized SLM candidates.
- Single-model and swarm-style benchmark results.
- Prometheus/Grafana visibility for serving latency, throughput, GPU utilization, and model errors.
- Clear documentation separating toaster-demonstrated behavior from production MIG-capable deployment behavior.

## References

- Epic 9: https://github.com/StreamEdge-io/slm-optimizer/issues/151
- Epic 8: https://github.com/StreamEdge-io/slm-optimizer/issues/135
- NVIDIA Multi-Instance GPU overview: https://www.nvidia.com/en-us/technologies/multi-instance-gpu/
- NVIDIA MIG user guide supported GPUs: https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-gpus.html
- NVIDIA Triton Inference Server documentation: https://docs.nvidia.com/deeplearning/triton-inference-server/
