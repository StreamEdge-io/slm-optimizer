# SLM Optimization Platform — Master Development & Production Plan (v5)
> **This document supersedes all previous versions (v1–v4).** It integrates three independent deep research areas (118 sources for NAS/multi-objective search, 208 sources for distillation techniques, and the Kubernetes/MLOps stack report) with the full conversation thread context. Every architectural decision is sourced and reasoned — not assumed.

***
## Executive Summary
This platform performs closed-loop, parallelized architecture search over small language model (SLM) variants — applying structural modifications (depth and width pruning), recovering quality via knowledge distillation, and evaluating each candidate against a dual objective of benchmark quality and inference latency. The correct engineering pattern is **multi-objective Neural Architecture Search (NAS)**, not a generic MLOps retraining pipeline.
### Critical corrections from v4
Five blocking issues were identified through deep research that invalidate v4 assumptions:

| # | Issue | v4 Assumption | v5 Fix |
|---|---|---|---|
| 1 | NSGA-II absent from Katib v0.18 NAS module | Assumed native support | **Switch to Optuna with `NSGAIISampler`** as primary multi-objective search engine; retain Katib for single-objective HPO only |
| 2 | KFP v2 + Katib pipeline-as-trial gap (#1914) frozen since 2022 | Assumed KFP pipeline = Katib trial | Use Katib push-based metrics (KEP-2340)[^1][^2]; or bypass entirely with Optuna + KFP |
| 3 | RayService + Kueue gang scheduling hard-blocked (KubeRay #3841) | Listed as caveat | **LeaderWorkerSet (LWS) promoted to primary vLLM serving path** on EKS[^3][^4] |
| 4 | Compound loss α=0.3–0.8 is wrong for width-only <25% pruning | Applied universally | Regime-specific loss configurations per pruning type[^5] |
| 5 | DCGM ServiceMonitor label must exactly match Prometheus operator selector | Not specified | Add label verification to Phase 1 success gate[^6][^1] |
### Architecture decision summary
- **Development (k3s, Titan RTX):** Kubeflow Pipelines + **Optuna** (NSGA-II multi-objective) + Kubeflow Training Operator + Kueue. Katib retained for single-objective sub-experiments only.
- **Production (AWS EKS, Phase 5+):** Add KubeRay + vLLM served via **LeaderWorkerSet**, upgrade to LaMOO-wrapped NSGA-II for >200-trial experiments.[^7][^8][^9]
- **Observability:** Prometheus + Grafana + DCGM Exporter + Grafana Loki from Phase 1 on k3s; migrates to Amazon Managed Prometheus + Managed Grafana + CloudWatch on EKS with zero dashboard changes.[^10][^6][^11]
- **Benchmarking:** tinyBenchmarks (IRT-corrected) for inner-loop trial scoring; full lm-eval for Pareto-frontier candidate promotion. Gate calibration added to prevent IRT misspecification on heavily degraded models.[^1][^12]

***
## 1. Why Optuna Replaces Katib for Multi-Objective Search
### 1.1 Katib v0.18 Algorithm Reality
Katib's built-in suggestion algorithms as of v0.18 are: Random Search, Grid Search, Bayesian Optimization, TPE/Multivariate TPE, CMA-ES, HyperBand, and PBT. **NSGA-II is not in this list.** It exists in Katib's NAS module (ENAS and DARTS only), not in the HP suggestion service. To use NSGA-II in Katib, a custom gRPC suggestion sidecar wrapping `pymoo` must be built and maintained with no upstream support path.[^13]

Additionally, KFP v2 pipeline-as-Katib-trial integration (issue #1914) has carried `lifecycle/frozen` since 2022 — the maintainers have deprioritized it indefinitely. The v4 plan's entire trial orchestration model assumed this worked.

Katib v0.18 does ship two genuinely useful features:
- **KEP-2340:** Push-based metrics collection — avoids sidecar race conditions by calling `katib.report_metrics()` directly from training code[^1][^2]
- **KEP-2339:** LLM fine-tuning HPO integration — useful for post-Pareto LoRA specialization in Phase 6[^2]
### 1.2 Optuna as the Multi-Objective Search Engine
Optuna provides `NSGAIISampler` natively — no wrapper, no custom gRPC service, no operational overhead. Key properties for this platform:[^14]

- **`NSGAIISampler`**: population-based NSGA-II with `directions=["maximize", "minimize"]` for Pareto-front optimization across `benchmark_score` (maximize) and `latency_p95` (minimize)[^15][^14]
- **`NSGAIIwITSampler`** (optunahub, Jan 2026): extends base NSGA-II to seed initial population from prior trials — eliminates cold-start in resumed experiments[^16]
- **Distributed on Kubernetes via PostgreSQL backend**: Multiple Optuna worker pods connect to a shared PostgreSQL study database, each picking up trials independently — the same PostgreSQL instance already in the stack[^17][^18][^19]
- **Any callable as trial function**: The KFP pipeline is invoked as a Python callable — no Katib CRD binding required, no frozen integration gap[^17]

The migration from Katib CRD to Optuna is **additive** — Katib's Training Operator, Model Registry, and Pipelines remain. Only the suggestion/search layer changes.
### 1.3 LaMOO at EKS Scale (Phase 5+)
For >200 trials at EKS scale, LaMOO (JMLR 2024) provides 200–500% sample efficiency gain over NSGA-II via MCTS-based space partitioning. LaMOO is a meta-algorithm that wraps any inner optimizer (including NSGA-II) and learns a partitioning model from observed samples to focus search on promising Pareto regions. The upgrade from NSGA-II to LaMOO at Phase 5 is explicit in the roadmap below.[^7][^8][^9]
### 1.4 Decision Matrix
| Requirement | Katib v0.18 | Optuna on K8s | Ray Tune on K8s |
|---|---|---|---|
| Native NSGA-II | ❌ | ✅ | ✅ (via Optuna) |
| Full pipeline as trial | ❌ (frozen) | ✅ (any callable) | ✅ (any callable) |
| Multi-objective Pareto | ❌ native | ✅ | ✅ |
| Kubernetes-native | ✅ | ✅ (with PostgreSQL) | ✅ (KubeRay) |
| LLM fine-tuning HPO | ✅ (KEP-2339) | ✅ | ✅ |
| Distributed workers | ✅ | ✅ (PostgreSQL RDB) | ✅ |
| Maintenance velocity | Low (frozen issues) | High | High |

***
## 2. Hardware Profile and Constraints
| Spec | Value | Planning implication |
|---|---|---|
| CPU | 20 vCores x86 | Adequate for Kubeflow control plane + pruning + eval jobs simultaneously |
| RAM | 128 GB | ~12 GB platform overhead; ~116 GB free for model loading and training |
| GPU | 2× NVIDIA Titan RTX 24 GB GDDR6 | 48 GB VRAM total via NVLink 2.0 bridge (100 GB/s) |
| GPU architecture | Turing (2018) | **FP8 not supported** — BF16/FP16 only on dev hardware |
| VRAM limit | 48 GB combined via NVLink | Supports SLMs up to ~40 GB FP16 (teacher + student simultaneously) |
| Tensor Cores | 2nd gen (FP16, INT8, INT4) | Full DDP distillation at FP16; no FP8 until EKS p5 migration |

**FP8 hardware support matrix — confirmed:**

| GPU | FP8 Mode | Notes |
|---|---|---|
| H100 (Hopper) | W8A8 full | Native; vLLM 0.8.2+ |
| Ada Lovelace (L4, RTX 4090) | W8A8 full | Native FP8 |
| A100 (Ampere) | W8A16 Marlin | Weight-only; no activation FP8 |
| **Titan RTX (Turing)** | **Not supported** | **BF16/FP16 only — dev hardware confirmed** |

**FP8 deferral policy:** Explicitly exclude `quantization_dtype: fp8` from the search space in all development phases. A100 on p4d gets W8A16 Marlin (not full W8A8). Phase 6 full FP8 targets p5/H100 exclusively.

**NVLink verification (run before any multi-GPU workload):**
```bash
nvidia-smi topo -m
# Must show NV1 or NV2 for GPU-to-GPU bandwidth; PIX = PCIe only (significant penalty)
```
### SLM Sizing on Titan RTX
| Model | FP16 VRAM | Fits dev node | Notes |
|---|---|---|---|
| Gemma-3-270M | 0.5 GB | ✅ 1 GPU | Book's chapter 2 reference model — ideal for early iteration |
| Qwen-2.5-1.5B | 3 GB | ✅ 1 GPU | Fast distillation cycles |
| Qwen-2.5-7B | 14 GB | ✅ 1 GPU | Good search complexity |
| Llama-3.2-3B | 6 GB | ✅ 1 GPU | Well-documented pruning patterns |
| Gemma-3-12B | 24 GB | ✅ both GPUs | NVLink required for KV cache overhead |
| Llama-3.1-8B | 16 GB | ✅ both GPUs | Teacher GPU 0 + pruned student GPU 1 |
| Qwen-2.5-14B | 28 GB | ✅ both GPUs | Requires NVLink; largest feasible dev-node model |

***
## 3. Full Stack Architecture
### 3.1 Development Stack (k3s, Titan RTX Node)
```
┌──────────────────────────── k3s Single Node ───────────────────────────────┐
│                                                                             │
│  EXPERIMENT GOVERNANCE                                                      │
│  Kubeflow Pipelines v2  │  Kubeflow Model Registry                         │
│  Optuna (NSGAIISampler, PostgreSQL backend) — multi-objective search        │
│  MLflow — experiment tracking + run comparison UI                           │
│  Katib — single-objective sub-experiments only (KEP-2340 push metrics)     │
│                                                                             │
│  TRAINING                                                                   │
│  Kubeflow Training Operator (PyTorchJob / TrainJob)                         │
│  DDP distillation across 2 GPUs; gang-scheduled via Kueue                  │
│                                                                             │
│  EVALUATION                                                                 │
│  lm-eval-harness Jobs (tinyBenchmarks: ARC, HellaSwag, Winogrande, LAMBADA)│
│  vLLM ephemeral Deployment (tp=2 NVLink, GuideLLM benchmark client)        │
│                                                                             │
│  OBSERVABILITY                                                              │
│  Prometheus (metrics collection + alerting)                                 │
│  Grafana (dashboards + visualization)                                       │
│  DCGM Exporter → Prometheus (GPU hardware telemetry, port 9400)            │
│  Grafana Loki (pod + job log aggregation)                                   │
│                                                                             │
│  INFRA                                                                      │
│  NVIDIA GPU Operator │ Kueue │ MinIO │ PostgreSQL                          │
│                                                                             │
│  HW: 20-core x86 │ 2× Titan RTX 24 GB NVLink │ 128 GB RAM │ BF16/FP16    │
└─────────────────────────────────────────────────────────────────────────────┘
```
### 3.2 Production Stack (AWS EKS — Phase 5+)
```
┌──────────────────────────── AWS EKS ───────────────────────────────────────┐
│                                                                             │
│  EXPERIMENT GOVERNANCE  [unchanged from dev]                                │
│  Kubeflow Pipelines v2 │ Model Registry │ MLflow + S3                     │
│  Optuna + LaMOO (>200 trials) │ PostgreSQL → Amazon RDS                   │
│                                                                             │
│  TRAINING  [upgraded at Phase 5]                                            │
│  KubeRay Operator → RayJob → Ray Train (DDP + ASHA early stopping)         │
│  Kueue gang scheduling: RayJob ClusterQueue GPU quota                       │
│                                                                             │
│  EVALUATION  [upgraded at Phase 5]                                          │
│  lm-eval-harness Jobs (full eval for Pareto candidates)                     │
│  vLLM via LeaderWorkerSet (LWS) — primary multi-node serving path          │
│  AWS DLC vLLM containers (CUDA 12.4, EFA, Ray 2.x, vLLM 0.6.x+)          │
│  GuideLLM v0.3.1 benchmark client → TTFT/ITL/TPS metrics                  │
│                                                                             │
│  OBSERVABILITY  [migrated to managed services]                              │
│  Amazon Managed Service for Prometheus (same PromQL, same metric names)     │
│  Amazon Managed Grafana (same dashboard JSON; import from dev)              │
│  DCGM Exporter → AMP (identical metric names, zero dashboard changes)      │
│  AWS CloudWatch (pod/job logs, replacing Grafana Loki)                      │
│                                                                             │
│  INFRA                                                                      │
│  NVIDIA GPU Operator │ Kueue │ S3 │ RDS PostgreSQL │ FSx for Lustre        │
│  Karpenter NodePools (Spot+OD) │ IRSA │ ALB Controller │ LWS Controller   │
│                                                                             │
│  GPU: g5 / p4d / p5 │ FP8 on p5 (H100) │ EFA multi-node networking       │
└─────────────────────────────────────────────────────────────────────────────┘
```

***
## 4. Observability Stack
### 4.1 How Prometheus and Grafana Work Together
Prometheus and Grafana are complementary — not alternatives — and both are required.[^20][^10][^21]

- **Prometheus** is the metrics collection and time-series database. It runs a pull-based scraper that periodically polls `/metrics` HTTP endpoints on every component in the cluster — pods, nodes, kube-state-metrics, vLLM, and DCGM Exporter. It stores all data locally and evaluates alert rules via Alertmanager. Without Prometheus there is no metric data.[^21][^22]
- **Grafana** is the visualization and alerting UI. It queries Prometheus using PromQL and renders dashboards, trend charts, and alert panels. It collects nothing independently — it is a display layer.[^10][^20]

They are deployed together as the `kube-prometheus-stack` Helm chart, which bundles Prometheus Operator, Alertmanager, node-exporter, kube-state-metrics, and default Kubernetes dashboards in a single install.[^22]
### 4.2 Three Observability Signal Types
| Signal type | Tool (dev k3s) | Tool (prod EKS) | What it covers |
|---|---|---|---|
| **Metrics** | Prometheus + Grafana | Amazon Managed Prometheus + Managed Grafana | CPU, RAM, GPU utilization, VRAM, TTFT/ITL/TPS, queue depth, Optuna trial throughput[^10][^23] |
| **GPU hardware telemetry** | DCGM Exporter → Prometheus | DCGM Exporter → AMP | SM clock, VRAM used, GPU temp, tensor core utilization, NVLink throughput — per pod[^6][^23][^24] |
| **Logs** | Grafana Loki | AWS CloudWatch Logs | Pod stdout/stderr, training job logs, eval job outputs[^25][^22] |

DCGM Exporter runs as a DaemonSet automatically deployed by the NVIDIA GPU Operator, exposing GPU telemetry on port `9400/metrics`.[^6][^23]

**Critical configuration detail:** The `release: prometheus-stack` label on the DCGM `ServiceMonitor` must **exactly match** the Prometheus operator's `serviceMonitorSelector`. Silent failure (no GPU metrics, no error) is the most common k3s installation issue. On k3s specifically, set `toolkit.enabled=false` in the GPU Operator Helm values. Use **Grafana dashboard ID 24989** for pod-level GPU tracking.[^26][^6]
### 4.3 Platform-Specific Grafana Dashboards
**1. GPU Resource Dashboard** — per-trial GPU utilization (%), VRAM used vs. available, SM clock, temperature, NVLink throughput. Diagnostic purpose: identify GPU idle gaps between distillation teardown and vLLM benchmark startup.[^23][^27]

**2. Optuna Experiment Dashboard** — Pareto frontier scatter (benchmark_score vs. latency_p95), trial status distribution (succeeded/failed/running/queued), trial throughput over time, early-stop gate hit rate. Replaces the Katib Experiment Dashboard from v4.[^14]

**3. Training Job Dashboard** — PyTorchJob/RayJob loss curves (via MLflow data source), DDP gradient sync time, batch throughput (samples/sec), per-worker GPU utilization. Diagnostic purpose: distinguish bad KD hyperparameter configs from healthy trials worth completing.[^23]

**4. Inference Benchmark Dashboard** — vLLM Prometheus metrics from the `/metrics` endpoint: TTFT p50/p95, ITL p50/p95, TPOT, tokens/sec, KV cache utilization, request queue depth. The `latency_p95` Pareto objective value is derived from this dashboard's raw data.[^28][^29]

**5. Kueue Queue Dashboard** — ClusterQueue admitted vs. pending workloads, GPU quota utilization per queue, workload wait time distribution. Diagnostic purpose: detect queue starvation and tune quota boundaries.[^30][^31]
### 4.4 EKS Migration: Zero Dashboard Changes
Amazon Managed Prometheus uses identical PromQL query language and metric names as self-hosted Prometheus. DCGM Exporter exports the same metric names (`DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, etc.) to AMP as to self-hosted Prometheus. Migration: export all dashboard JSON from dev Grafana → import into Amazon Managed Grafana → update datasource endpoint to AMP. No queries or panels require modification.[^6][^11]

***
## 5. Benchmarking Strategy
### 5.1 tinyBenchmarks vs. Random lm-eval Subsets
These are not equivalent. A random 100-example lm-eval subset has a 95% confidence interval of ±9 percentage points for a model with true accuracy 0.70 — two models at 67% and 73% cannot be reliably distinguished from a single draw.[^12]

tinyBenchmarks uses Item Response Theory (IRT) to select 100 items that maximally discriminate across the model ability spectrum, then applies an IRT-based estimator to correct the raw score toward the full-benchmark estimate. Published results from ICML 2024:[^32][^33][^34][^12]

| Benchmark | Full examples | tinyBenchmarks MAE | Random 100 error |
|---|---|---|---|
| MMLU | 14,000 | **< 1.6%** (held-out models) | ~9% |
| ARC | ~1,172 | **~2.2% (IRT)** | ~4–5% |
| HellaSwag | ~10,042 | **~2.2% (IRT)** | ~3–4% |
| Winogrande | ~1,267 | **~2.2% (IRT)** | ~3–4% |

With ±2% MAE, genuine quality differences between architecture configurations produce distinguishable score separations — important because `benchmark_score` is one of two Pareto objectives that Optuna's NSGA-II sampler uses to evolve the population.[^14][^12]
### 5.2 IRT Misspecification Gate Calibration
**New in v5:** For pruned models scoring below ~50% accuracy, IRT misspecification error exceeds 4%, pushing above the 2% MAE threshold. The early-stop gate mitigates this, but the gate threshold must be explicitly calibrated. In Phase 2 validation, run 10 paired evaluations (tinyBenchmarks + full lm-eval) on models across the degradation spectrum to establish the floor accuracy at which IRT error stays below 2%. Set the gate threshold at or above this floor. Typical practical gate: `pre_kd_score > 0.48` on the composite tinyBenchmarks score.[^1][^12]
### 5.3 Two-Tier Evaluation Policy
| Loop | Benchmark tool | Rationale |
|---|---|---|
| Inner: all Optuna trials | tinyBenchmarks (100-item IRT-corrected) | ~100× faster than full eval; ±2% MAE sufficient for Pareto ranking[^12] |
| Outer: Pareto-frontier candidates only | Full lm-eval (14,000+ examples) | Authoritative score before model registration; eliminates IRT estimation error from final records[^33] |

***
## 6. Experiment Search Space
### 6.1 Optuna Multi-Objective Study Configuration
```python
import optuna
import os
from optuna.samplers import NSGAIISampler

study = optuna.create_study(
    study_name="slm-pareto-search",
    directions=["maximize", "minimize"],  # benchmark_score, latency_p95
    sampler=NSGAIISampler(population_size=25, seed=42),
    storage=os.environ["OPTUNA_STORAGE_URL"],
    load_if_exists=True,
)
```

For Phase 5 EKS scale (>200 trials), replace `NSGAIISampler` with LaMOO-wrapped NSGA-II for 200–500% sample efficiency improvement.[^7][^8][^9]
### 6.2 Search Variables
**Structural modification:**
- `depth_pruning_count`: int 1–6 (layers removed; second-half layers preferred per NeurIPS 2025 depth efficiency finding)[^35]
- `layer_selection_strategy`: categorical — `activation_norm`, `loss_sensitivity`, `cosine_similarity`
- `width_pruning_ratio`: float 0.0–0.35
- `width_pruning_target`: categorical — `ffn_only`, `attention_only`, `joint`
- `calibration_dataset`: categorical — `pile`, `c4`, `wikitext2` (Pile outperforms C4 for importance scoring per EMNLP 2024)

**Knowledge distillation:**
- `kd_loss_config`: categorical — `logit_only`, `compound_kd`, `lrc`, `da_kd` (see Section 7.3 for regime mapping)
- `kd_temperature` (T): float 2.0–8.0
- `kd_alpha` (α): float 0.0–0.5 (regime-constrained; see Section 7.3)
- `kd_beta` (β): float 0.0–1.0
- `skew_kld_alpha`: float 0.1–0.3 (for joint pruning trials; AMiD ICLR 2026)[^36][^37][^38]
- `kd_dataset_fraction`: float 0.2–1.0
- `kd_epochs`: int 2–8
- `kd_learning_rate`: log-uniform 1e-5–1e-3
- `layer_alignment_method`: categorical — `original_indices`, `uniform` (original_indices is default; CoMe NeurIPS 2025)

**Runtime (benchmark conditions):**
- `quantization_dtype`: categorical — `none`, `bf16` during dev; add `fp8` at EKS Phase 6 on p5 only
### 6.3 Distillation Loss
Combined soft-target and hard-label loss:

\[
\mathcal{L}_{KD} = \alpha \cdot T^2 \cdot \text{KL}\!\left(\sigma\!\left(\frac{z_T}{T}\right),\, \sigma\!\left(\frac{z_S}{T}\right)\right) + (1-\alpha) \cdot \text{CE}(z_S,\, y)
\]

For joint width+depth pruning with mismatched hidden dimensions, Flex-KD eliminates the projection matrix by selecting the top-\(d_S\) gradient-important teacher dimensions:[^39]

\[
\mathcal{L}_{Flex} = \left\| h^T_{\text{top-}d_S} - h^S \right\|_2^2
\]

For joint pruning with large capacity gaps, the full compound loss with Skew KLD:[^36][^37][^38]

\[
\mathcal{L}_{total} = \mathcal{L}_{KD} + \gamma \cdot \mathcal{L}_{Flex} + \lambda \cdot D_{SKL(\alpha=0.1)}(p_T \| p_S)
\]

***
## 7. Advanced Distillation Techniques
### 7.1 Regime-Specific Loss Configurations
Research synthesis across Minitron, AMiD, DistiLLM, CoMe, and Flex-KD determines correct configurations per pruning regime:[^39][^5][^36]

| Pruning Regime | α | β | γ | T | Alignment | Notes |
|---|---|---|---|---|---|---|
| Width only, <25% | 0 | 1 | 0 | 1–2 | None | Logit-only; Minitron-validated[^5] |
| Depth 20–40% | 0.1–0.3 | 0.5–0.7 | 0.2–0.4 | 2–4 | Original-indices | Standard compound KD |
| Joint (width+depth) | 0.1 | 0.5 | 0.4 | 4 | Flex-KD (no projector) | Skew KLD + FDD for dim mismatch[^39][^36] |
| Low-data (<5K samples) | N/A | N/A | N/A | N/A | N/A | Use LRC or self-data distillation[^40][^41] |

**v4 correction:** v4's α=0.3–0.8 range was applied universally. For width-only <25% pruning, α must be 0 (logit-only). The range is now regime-gated in the Optuna trial objective function.
### 7.2 LRC: 1000× Token Efficiency for Data-Scarce Scenarios
Low-Rank Activation Cloning (LRC, NeurIPS 2025) simultaneously performs soft pruning via low-rank projection matrices and aligns student intermediate activations with the teacher. An LRC-1.7B model matches state-of-the-art models using only 20B tokens vs. trillions — over 1000× training efficiency. For dev-node trials with limited calibration data, add `kd_loss_config: lrc` as a categorical option alongside standard compound KD. LRC is particularly effective when the base calibration set is small (Phase 3 initial experiments on Gemma-3-270M).[^40][^41]
### 7.3 Flex-KD: Dimension Mismatch Without Projectors
Flex-KD (2025) is parameter-free — it uses gradient-based importance scores to identify the most task-relevant \(d_S\) dimensions of the teacher's hidden states and distills only that subspace into the student. This eliminates the projection matrix used in v4's `β·MSE(W_l·h^S_l, h^T_l)` formulation, removing extra parameters and projector-induced distortion. For all `width_pruning_target: joint` trials, Flex-KD replaces the projection-based alignment term.[^39]
### 7.4 AMiD Skew KLD (ICLR 2026)
AMiD proposes α-mixture assistant distribution as a generalized family for LLM distillation. For large capacity gaps (joint depth+width pruning), optimal `skew_kld_alpha ∈ [0.1, 0.3]` — not fixed at 0.1. Add as Optuna search variable for joint pruning trials. The book's Skew KLD framing (90% teacher / 10% student) corresponds to AMiD's optimal α=0.1 configuration.[^36][^37][^38]
### 7.5 Self-Data Distillation
When the calibration dataset is small (<5K samples), the teacher model generates its own calibration data — no external dataset required. MLSys 2025 results: 91.24% of dense accuracy at 6-block Llama-3.1-8B pruning; SLERP weight merging pushes this to 93.30%. Add as an alternative `kd_loss_config` option for data-scarce scenarios.[^40]
### 7.6 Layer Alignment: Original-Indices as Default
CoMe (NeurIPS 2025) confirms original-index layer correspondence is superior to uniform mapping for depth-pruned models, recovering 82.98% dense accuracy at 30% sparsity on LLaMA-2-7B. Set `layer_alignment_method: original_indices` as the default in the trial template. Uniform mapping is a fallback only for depth-only pruning where the pruned layer distribution is non-contiguous.[^42]

***
## 8. Trial Lifecycle
Each Optuna trial executes the following KFP pipeline DAG. Optuna's `study.optimize()` calls the pipeline as a Python callable; metrics are returned as objective values directly — no KFP-Katib binding required.

```
[Optuna suggests: {pruning_config, kd_config}]
       │
       ▼
Step 1: Structural Modification  (CPU pod)
  depth pruning by activation norm (second-half layers prioritized)
  width pruning by magnitude; calibration dataset: Pile or C4 per config
  Output: pruned_model URI → MinIO/S3
       │
       ▼
Step 2: tinyBenchmarks Gate  (0–1 GPU, time-sliced)
  ARC/HellaSwag/Winogrande/LAMBADA via tinyBenchmarks IRT-corrected
  EARLY STOP → if pre_kd_score < 0.48: skip KD, log as pruning-only baseline
  (Gate threshold calibrated in Phase 2 to keep IRT error < 2%)
       │ (passes gate)
       ▼
Step 3: Knowledge Distillation  (PyTorchJob 2-GPU, Kueue gang-scheduled)
  Loss config selected by pruning regime (see Section 7.1)
  Flex-KD for joint trials; LRC for low-data scenarios
  Metrics pushed to Optuna via report_metrics() and to MLflow
  Output: recovered_student URI → MinIO/S3
       │
       ▼
Step 4: Inference Benchmark  (vLLM ephemeral pod, tp=2 NVLink)
  GuideLLM v0.3.1 at 5/10/20 concurrent users
  Collects: TTFT p95, ITL p95, tokens/sec → Prometheus
  Grafana Inference Benchmark Dashboard receives live metrics
  Pod torn down immediately; GPUs returned to Kueue pool
       │
       ▼
Step 5: Quality Benchmark
  tinyBenchmarks for non-finalist trials (fast, IRT-corrected)
  Full lm-eval for Pareto-frontier candidates (authoritative)
       │
       ▼
[Optuna records: (benchmark_score, latency_p95) → Pareto updated]
[Kubeflow Model Registry: artifact + params + both objectives]
[MLflow: training loss curves, per-step metrics]
[Grafana Optuna Dashboard: Pareto scatter updated]
```

**EKS Phase 5 upgrades:** Step 3 → `RayJob` (Ray Train TorchTrainer + ASHA). Step 4 → vLLM via **LeaderWorkerSet** (LWS), not standalone Deployment or RayService. Optuna workers scale to parallelTrialCount per RDB backend — no CRD changes.

***
## 9. Namespace and Resource Quota Layout
```
namespaces:
  kubeflow/           # Pipelines, Training Operator, Model Registry
  monitoring/         # Prometheus, Grafana, Loki, DCGM ServiceMonitor
  slm-experiments/    # Optuna workers, KFP PipelineRuns
  slm-training/       # PyTorchJob (dev) / RayJob (EKS)
  slm-eval/           # vLLM pods + lm-eval Jobs
  slm-registry/       # MLflow tracking server, Kubeflow Model Registry
  kueue-system/       # Kueue admission + ClusterQueues
  optuna/             # Optuna Dashboard service
```

| Kueue ClusterQueue | GPU quota (dev) | GPU quota (EKS) | Scheduling |
|---|---|---|---|
| `slm-training` | 2 (both Titan RTXs) | 8–32 (p4d/p5) | Gang, On-Demand |
| `slm-eval-gpu` | 1 (time-sliced) | 4–8 (g5 Spot) | Individual, Spot-eligible |
| `slm-eval-cpu` | 0 | 0 | CPU-only |

***
## 10. AWS EKS Production Infrastructure
### 10.1 Provisioning
Kubeflow on AWS Terraform IaC deploys EKS cluster, VPC, RDS, S3 buckets, and Kubeflow in a single `make deploy`. Post-bootstrap additions:[^43][^44][^45]

```bash
# KubeRay
helm install kuberay-operator kuberay/kuberay-operator

# LeaderWorkerSet controller (LWS)
kubectl apply --server-side -f https://github.com/kubernetes-sigs/lws/releases/latest/download/manifests.yaml
```
### 10.2 Kueue EKS Workaround — Confirmed
`ProvisioningRequest` gang scheduling is GKE-only (confirmed issue #5133, April 2025). EKS workaround:[^46][^47]

```yaml
waitForPodsReady:
  timeout: 10m
  recoveryTimeout: 3m
  blockAdmission: true
```

Use Karpenter NodePool with `topologySpreadConstraints` and explicit instance types for gang-equivalent behavior.
### 10.3 vLLM Multi-Node via LeaderWorkerSet
LeaderWorkerSet (LWS) is the Kubernetes SIG-governed API for multi-host AI/ML inference. vLLM's official documentation lists LWS as the primary multi-node Kubernetes deployment path. RayService + Kueue gang scheduling remains explicitly unsupported (KubeRay #3841) with no merge timeline — LWS is the production standard, not a fallback.[^3][^4][^48]

AWS DLC vLLM containers (launched August 2025) include CUDA 12.4, EFA drivers, Ray 2.x, and vLLM 0.6.x pre-configured. Key constraint: `tensorParallelSize` must exactly equal `requestGPU` in pod specs or Ray placement groups fail silently.
### 10.4 Karpenter NodePools
Three NodePools: `gpu-training` (On-Demand, A100/H100), `gpu-inference-spot` (Spot, A10G/L4), `cpu-eval` (Spot, no GPU). On-Demand required for training — interruption during multi-hour distillation is unacceptable.
### 10.5 Storage
- **S3:** Primary artifact store. MinIO API-compatible; swap endpoint URL only.
- **FSx for Lustre (S3-linked):** High-performance model weight cache for parallel pod access during concurrent trials.[^49][^50]
- **IRSA:** All pods authenticate to AWS services via IAM Roles for Service Accounts.[^51]
- **Amazon RDS PostgreSQL:** Shared Optuna study storage — replaces MinIO-hosted PostgreSQL with managed, multi-AZ instance.
### 10.6 GPU Instance Selection
| Instance | GPUs | VRAM | Architecture | Platform role |
|---|---|---|---|---|
| `g5.xlarge` | 1× A10G 24 GB | 24 GB | Ampere | Light eval, small model trials |
| `g5.12xlarge` | 4× A10G 24 GB | 96 GB | Ampere | Parallel distillation workers |
| `p4d.24xlarge` | 8× A100 80 GB | 640 GB | Ampere | Multi-trial batch distillation, W8A16 FP8 |
| `p5.48xlarge` | 8× H100 80 GB | 640 GB HBM3 | Hopper | Full W8A8 FP8 — Phase 6 only |

***
## 11. Phased Implementation Plan
### Phase 1 — Infrastructure Bootstrap (Weeks 1–2)
**Goal:** k3s running, both GPUs accessible, full observability stack live from day one, DCGM label verification confirmed.

- [ ] Install Ubuntu 22.04 LTS, NVIDIA drivers 550+, NVIDIA Container Toolkit
- [ ] Install k3s: `INSTALL_K3S_EXEC="--default-runtime nvidia"`
- [ ] Verify NVLink: `nvidia-smi topo -m` → confirm `NV1`/`NV2` not `PIX`
- [ ] Install NVIDIA GPU Operator (Helm): `toolkit.enabled=false` for k3s[^6]
- [ ] **Install `kube-prometheus-stack` (Helm)** — Prometheus Operator, Grafana, Alertmanager, node-exporter, kube-state-metrics[^22]
- [ ] **Install Grafana Loki** (Helm) — pod log aggregation[^25]
- [ ] **Verify DCGM Exporter ServiceMonitor label matches Prometheus operator `serviceMonitorSelector`** — this is the most common silent failure on k3s[^1][^6]
  ```bash
  kubectl get servicemonitor -n gpu-operator dcgm-exporter -o yaml | grep "release:"
  # Must match: kubectl get prometheus -n monitoring -o yaml | grep serviceMonitorSelector
  ```
- [ ] Import **Grafana dashboard ID 24989** for pod-level GPU tracking[^6]
- [ ] **Create GPU Resource Dashboard** (GPU util %, VRAM, temp, NVLink throughput)
- [ ] Install Kueue; define ClusterQueues: `slm-training` (2 GPU, gang), `slm-eval-gpu` (1 GPU time-sliced)[^30][^31]
- [ ] Install Kubeflow Pipelines v2 + Training Operator + Model Registry[^52][^53]
- [ ] Deploy PostgreSQL, MinIO, MLflow, **Optuna Dashboard**
- [ ] **Create Kueue Queue Dashboard** in Grafana
- [ ] Validate: submit test `PyTorchJob` (2 workers, 1 GPU each); confirm gang admission; verify GPU metrics in Grafana during run

**Success gate:** 2-GPU PyTorchJob completes; GPU utilization visible in Grafana; DCGM metrics present; `benchmark_score` and `latency_p95` writable to Optuna PostgreSQL study.

***
### Phase 2 — Trial Primitives + Gate Calibration (Weeks 3–5)
**Goal:** All five pipeline steps containerized; tinyBenchmarks gate threshold calibrated against IRT error floor.

- [ ] Container 1: Structural modification (activation-norm depth pruning, magnitude width pruning; Pile as default calibration dataset)
- [ ] Container 2: tinyBenchmarks gate (lm-eval-harness `--tasks tinyBenchmarks`)[^54][^12]
  - **Run 10 paired evaluations** (tinyBenchmarks + full lm-eval) across degradation spectrum: 0%, 10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90% depth pruning on Gemma-3-270M
  - Plot tinyBenchmarks MAE vs. accuracy level; identify floor where IRT error exceeds 2%
  - Set gate threshold at or above that floor (typically ~0.48 composite score)
- [ ] Container 3: KD `PyTorchJob` (BF16, 2 workers, regime-mapped loss config)
  - Push metrics to Optuna via `study.tell()`; log to MLflow
  - Verify **KEP-2340 push-based metrics** path works as alternative route[^1][^2]
- [ ] Container 4: vLLM ephemeral benchmark pod (tp=2 NVLink, GuideLLM v0.3.1)
  - Verify vLLM `/metrics` Prometheus scraping; TTFT/ITL/TPS in Grafana
  - **Create Inference Benchmark Dashboard**
  - If multi-GPU placement group deadlock occurs on Titan RTX: set `NCCL_P2P_DISABLE=1`
- [ ] Container 5: Full lm-eval quality benchmark (ARC-Easy, ARC-Challenge, HellaSwag, Winogrande, LAMBADA)
- [ ] Register all as KFP `@dsl.component` functions
- [ ] Validate Gemma-3-270M through all five steps independently; gate calibration complete

**Success gate:** Gate threshold documented; IRT calibration curve saved to MLflow; all containers produce correct outputs; TTFT/ITL visible in Grafana.

***
### Phase 3 — Single-Trial KFP + Optuna Pipeline (Weeks 6–7)
**Goal:** End-to-end trial runs; Optuna study records first Pareto point.

- [ ] Compose five containers into `@dsl.pipeline` DAG with early-stop gate
- [ ] Write Optuna trial callable wrapping the KFP pipeline submission
  ```python
  def trial_objective(trial):
      depth_count = trial.suggest_int("depth_pruning_count", 1, 6)
      kd_temp = trial.suggest_float("kd_temperature", 2.0, 8.0)
      # ... submit KFP PipelineRun, wait for completion, read metrics
      return benchmark_score, latency_p95
  ```
- [ ] **Create Training Job Dashboard** in Grafana (loss curves via MLflow data source)[^23]
- [ ] **Create Optuna Experiment Dashboard** (Pareto scatter, trial status, gate hit rate)
- [ ] Run 5 manual single-objective trials (varying `depth_pruning_count` ∈ {1,2,3,4,5}) on Gemma-3-270M
- [ ] Validate Pareto logging in Optuna Dashboard and Kubeflow Model Registry

**Success gate:** 5 trials visible in Kubeflow Model Registry with both objective scores; all 5 Grafana dashboards populated.

***
### Phase 4 — Parallel Multi-Objective Katib Search (Weeks 8–11)
**Goal:** Automated NSGA-II architecture search across the full search space.

- [ ] Launch Optuna study with `NSGAIISampler(population_size=25)`; `parallelTrialCount=2`[^14]
- [ ] Deploy 2 Optuna worker pods sharing PostgreSQL study storage[^17][^18]
- [ ] Initial search space: `depth_pruning_count`, `kd_temperature`, `kd_alpha` (regime-gated)
- [ ] Run first experiment on Gemma-3-270M; validate Pareto frontier convergence
- [ ] Second experiment: add `width_pruning_ratio`, `width_pruning_target`, `calibration_dataset`, `skew_kld_alpha`[^36]
- [ ] Third experiment: add `layer_alignment_method`, `kd_loss_config` (including `lrc` for small-dataset trials)[^40][^41]
- [ ] Extract top-3 Pareto candidates; run full lm-eval for authoritative promotion scores[^33]
- [ ] Register finalists in Kubeflow Model Registry

**Success gate:** Pareto frontier with ≥5 non-dominated candidates; best candidate shows ≥5% latency improvement with ≤5% benchmark regression.

***
### Phase 5 — AWS EKS Pilot + KubeRay + LWS Migration (Weeks 12–16)
**Goal:** Identical experiments on EKS with KubeRay + vLLM via LWS; LaMOO upgrade at 200+ trials.

- [ ] Provision EKS using Kubeflow on AWS Terraform IaC[^43][^44]
- [ ] Replace MinIO → S3; PostgreSQL → Amazon RDS; configure IRSA[^51]
- [ ] **Migrate observability (zero dashboard changes):**
  - Export all 5 Grafana dashboard JSON from dev
  - Configure Amazon Managed Prometheus + Amazon Managed Grafana
  - Import dashboard JSON; update datasource endpoint to AMP
  - Verify DCGM metrics scraping to AMP[^11]
  - Replace Grafana Loki → AWS CloudWatch Logs
- [ ] Deploy FSx for Lustre (S3-linked) + FSx CSI driver[^49][^50]
- [ ] Define Karpenter NodePools: `gpu-training` (OD), `gpu-inference-spot` (Spot)[^55][^46]
- [ ] Apply EKS Kueue `waitForPodsReady` workaround YAML (confirmed GKE-only ProvisioningRequest)[^46][^47]
- [ ] **Install KubeRay Operator** (Helm)[^45]
- [ ] **Install LWS Controller** (kubectl apply)[^3]
- [ ] Port distillation container: `PyTorchJob` → `RayJob` (Ray Train TorchTrainer + ASHA early stopping on validation loss)[^56]
- [ ] Port vLLM benchmark: standalone pod → **LeaderWorkerSet deployment** using AWS DLC (CUDA 12.4, EFA)[^4][^48][^3]
  - Verify `tensorParallelSize` exactly equals `requestGPU` in pod spec
- [ ] Update Kueue ClusterQueue to admit RayJob workloads[^57][^58]
- [ ] **Upgrade to LaMOO** once trial count exceeds 200: replace `NSGAIISampler` with LaMOO-wrapped NSGA-II[^7][^8][^9]
- [ ] Re-run Phase 4 experiment on EKS; validate ≥5× trial throughput vs. dev node

**Success gate:** Same Pareto frontier converges on EKS at higher parallel trial count; all Grafana dashboards functional on AMP; LWS vLLM benchmarking confirmed with TTFT metrics in AMP.

***
### Phase 6 — Production Scale + FP8 + Extended Search Space (Weeks 17+)
**Goal:** Full-scale search on H100, FP8, larger model families, post-Pareto specialization.

- [ ] Add `quantization_dtype: fp8` to search space (p5 H100 instances; W8A8 full)[^59][^60]
- [ ] Expand base models: Llama-3.1-8B, Qwen-2.5-14B, Gemma-3-12B
- [ ] Enable EFA multi-node training on p4d.24xlarge
- [ ] Add **attention module bypass count** to search space (Chapter 8 scope)
- [ ] Add **LoRA/QDoRA post-Pareto specialization** step (Chapter 7 scope): use Katib KEP-2339 (LLM fine-tuning HPO) for this single-objective step — this is where Katib's HPO capability is correctly applied[^2]
- [ ] Add **joules/token** from DCGM energy counters as optional third objective (multi-objective extension)
- [ ] **Deferred scope (pending Chapter 11 release):** Evaluate Pareto-optimal SLMs as speculative decoding draft models — measure acceptance rate and end-to-end throughput when paired with a larger verifier model[^61][^62]
- [ ] Automate Pareto promotion pipeline: Optuna finish → full lm-eval → Model Registry → LWS vLLM deploy
- [ ] Add Grafana alerts: GPU utilization < 60% for > 5 min, trial failure rate > 20%, queue depth > 10

***
## 12. Key Constraints and Risks
| Risk | Impact | Mitigation |
|---|---|---|
| NSGA-II not in Katib v0.18 NAS module | Central to multi-objective Pareto search | **Resolved:** Optuna `NSGAIISampler` used directly — no custom gRPC wrapper[^14] |
| KFP v2 + Katib pipeline-as-trial frozen (#1914) | Cannot use KFP pipeline as Katib trial | **Resolved:** Optuna trial callable wraps KFP PipelineRun; KEP-2340 push metrics available if Katib HPO used for sub-experiments[^1][^2] |
| RayService + Kueue hard-blocked (#3841) | Gang scheduling for inference not available | **Resolved:** LWS promoted to primary vLLM serving path — not fallback[^3][^4] |
| FP8 unavailable on Titan RTX (Turing) | Dev and prod benchmarks not comparable on quantization axis | Label all dev results as BF16/FP16; FP8 Phase 6 on p5 only |
| EKS Kueue ProvisioningRequest GKE-only | Static quotas may underutilize Karpenter | `waitForPodsReady` workaround YAML + Karpenter NodePool consolidation[^47] |
| DCGM ServiceMonitor label mismatch | Silent failure — no GPU metrics | Explicit label verification step in Phase 1 success gate[^6][^1] |
| tinyBenchmarks IRT error >2% below 50% accuracy | Noisy Pareto objectives for heavily degraded models | Gate threshold calibrated in Phase 2; full lm-eval at Pareto promotion[^12][^1] |
| Single-node parallelism limited (2 GPU jobs max) | Dev search convergence slow | `parallelTrialCount=2`; prioritize pipeline efficiency; early-stop gate reduces wasted GPU time |
| Teacher + student VRAM on dev node | 14B+ teacher + pruned student may exceed 48 GB | Restrict dev base models to ≤7B; larger models to EKS Phase 5 |
| EKS p4d.24xlarge cost (~$32/hr On-Demand) | High training cost at scale | Spot for eval nodes; OD for training only; Karpenter `WhenEmpty` consolidation |

---

## References

1. [How to Configure Metrics Collector](https://www.kubeflow.org/docs/components/katib/user-guides/metrics-collector/) - Push-based: users push the metrics directly to Katib DB in the training scripts. ... collect the met...

2. [Releases · kubeflow/katib](https://github.com/kubeflow/katib/releases) - KEP-2340: Support for push-based metrics collection. KEP-2374: Advanced parameter distribution, such...

3. [LWS - vLLM](https://docs.vllm.ai/en/stable/deployment/frameworks/lws/) - vLLM can be deployed with LWS on Kubernetes for distributed model serving. Prerequisites¶. At least ...

4. [Multi-Node LLM Serving Using sig LWS and vLLM](https://www.cecg.io/blog/multinode-llm-serving) - This guide covers the challenges of multi-node inference, the architecture of LeaderWorkerSet, and p...

5. [LLM Model Pruning and Knowledge Distillation with ...](https://developer.nvidia.com/blog/llm-model-pruning-and-knowledge-distillation-with-nvidia-nemo-framework/) - In this post, we provide a walk-through tutorial of the pruning and distillation pipeline in the NVI...

6. [NVIDIA/dcgm-exporter: NVIDIA GPU metrics exporter for ...](https://github.com/NVIDIA/dcgm-exporter) - This repository contains the DCGM-Exporter project. It exposes GPU metrics exporter for Prometheus l...

7. [Multi-Objective Neural Architecture Search by ...](https://www.jmlr.org/papers/volume25/23-1013/23-1013.pdf) - This study is the first to apply learning space partition in multi-objective NAS tasks. ... the part...

8. [Multi-Objective Neural Architecture Search by Learning ...](https://arxiv.org/abs/2406.00291) - In this work, we implement a novel multi-objectives optimizer based on a recently proposed meta-algo...

9. [Multi-objective Optimization by Learning Space Partition](https://iclr.cc/virtual/2022/poster/5994) - In this paper, we propose LaMOO, a novel multi-objective optimizer that learns a model from observed...

10. [Best Kubernetes Monitoring Tools in 2026 - Let's Talk DevOps](https://devopstales.com/kubernetes/best-kubernetes-monitoring-tools-2026/) - Pair Prometheus with Grafana for visualization, and you have a monitoring stack that rivals commerci...

11. [Monitoring GPU workloads on Amazon EKS using AWS ...](https://aws.amazon.com/blogs/mt/monitoring-gpu-workloads-on-amazon-eks-using-aws-managed-open-source-services/) - The NVIDIA GPU Operator which installs DCGM Exporter uses Go bindings to collect GPU telemetry data ...

12. [tinyBenchmarks: evaluating LLMs with fewer examples](https://arxiv.org/html/2402.14992v2) - In this paper, we investigate strategies to reduce the number of evaluations needed to assess the pe...

13. [An overview for Katib](https://www.kubeflow.org/docs/components/katib/overview/) - Katib is a Kubernetes-native project for automated machine learning (AutoML). Katib supports hyperpa...

14. [optuna.samplers.NSGAIISampler - Read the Docs](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.NSGAIISampler.html) - Multi-objective sampler using the NSGA-II algorithm. NSGA-II stands for “Nondominated Sorting Geneti...

15. [NSGAII Search](https://hub.optuna.org/samplers/nsgaii/) - See the documentation for more details. Package: samplers/nsgaii; Author: Optuna team; License: MIT ...

16. [NSGAII sampler with Initial Trials](https://hub.optuna.org/samplers/nsgaii_with_initial_trials/) - ## Abstract

If Optuna’s built-in NSGAII has a study obtained from another sampler, but continues wi...

17. [optuna-examples/kubernetes/README.md at main](https://github.com/optuna/optuna-examples/blob/main/kubernetes/README.md) - This folder contains two kinds of examples with Kubernetes: one is based on sklearn_simple.py and th...

18. [4. Easy Parallelization — Optuna 3.0.1 documentation](https://optuna.readthedocs.io/en/v3.0.1/tutorial/10_key_features/004_distributed.html) - Of course, you can use Kubernetes as in the kubernetes examples. To just see how parallel optimizati...

19. [Iron Deficiency Anemia](https://www.malacards.org/card/iron_deficiency_anemia) - Integrated disease information for Iron Deficiency Anemia including associated genes, mutations, phe...

20. [Choosing the right Kubernetes monitoring stack in 2026](https://www.spectrocloud.com/blog/choosing-the-right-kubernetes-monitoring-stack) - Build the right Kubernetes monitoring stack from Prometheus, Grafana, OTel, and eBPF to managed back...

21. [Observability in Production: Monitoring, Metrics, Prometheus ...](https://www.glukhov.org/observability/) - Observability in Production: Monitoring, Metrics, Prometheus & Grafana Guide (2026) ... Prometheus +...

22. [Implementing Open-Source Monitoring and Observability ...](https://dev.to/thenjdevopsguy/implementing-open-source-monitoring-and-observability-in-kubernetes-1bgn) - The homegrown route will consist of various open-source tools that make monitoring and observability...

23. [Monitoring GPUs in Kubernetes with DCGM](https://developer.nvidia.com/blog/monitoring-gpus-in-kubernetes-with-dcgm/) - dcgm-exporter uses the Go bindings to collect GPU telemetry data from DCGM and then exposes the metr...

24. [Helm charts for GPU metrics | dcgm-exporter](https://nvidia.github.io/dcgm-exporter/) - To collect and visualize NVIDIA GPU metrics in a Kubernetes cluster, use the provided Helm chart to ...

25. [7 Best Kubernetes Observability Tools in 2026 (Tested ...](https://metoro.io/blog/best-kubernetes-observability-tools) - Grafana Cloud is a managed observability stack built around open-source tools: Mimir (metrics), Loki...

26. [GPU autoscaling with DCGM exporter](https://www.vcluster.com/docs/vcluster/integrations/gpu-hpa-dcgm) - The metrics pipeline uses NVIDIA DCGM Exporter, Prometheus, and Prometheus Adapter to expose real GP...

27. [Monitoring NVIDIA GPU Usage in Kubernetes with ...](https://www.apptio.com/blog/nvidia-gpu-usage/) - This article will explore the use of GPUs in Kubernetes, outline the key metrics you should be track...

28. [Deploy vLLM on Kubernetes for High-Throughput Large ...](https://oneuptime.com/blog/post/2026-02-09-vllm-kubernetes-llm-inference/view) - This guide shows you how to deploy vLLM on Kubernetes for production LLM serving. Understanding vLLM...

29. [How to deploy and benchmark vLLM with GuideLLM on ...](https://developers.redhat.com/articles/2025/12/24/how-deploy-and-benchmark-vllm-guidellm-kubernetes) - Learn how to deploy and test the inference capabilities of vLLM on OpenShift using GuideLLM, a speci...

30. [Improve GPU utilization with Kueue in OpenShift AI](https://developers.redhat.com/articles/2025/05/22/improve-gpu-utilization-kueue-openshift-ai) - Kueue is a Kubernetes-native job queueing system, purpose-built for ML and batch workloads. It doesn...

31. [Kueue](https://kueue.sigs.k8s.io) - Kueue is a cloud-native job queueing system for batch, HPC, AI/ML, and similar applications in a Kub...

32. [evaluating LLMs with fewer examples](https://www.themoonlight.io/en/review/tinybenchmarks-evaluating-llms-with-fewer-examples) - This paper introduces "tinyBenchmarks," a set of tools and curated datasets designed to efficiently ...

33. [tinyBenchmarks: evaluating LLMs with fewer examples](https://proceedings.mlr.press/v235/maia-polo24a.html) - In this paper, we investigate strategies to reduce the number of evaluations needed to assess the pe...

34. [EVALUATING LLMS WITH FEWER EXAMPLES](https://openreview.net/pdf/25ac9459dd5b345badfd3d9a2c5e56b32fd89b07.pdf) - The best-performing strategies achieve estimation error within 2% on all benchmarks with 100 example...

35. [Do Language Models Use Their Depth Efficiently?](https://neurips.cc/virtual/2025/poster/118586) - Modern LLMs are increasingly deep, and depth correlates with performance, albeit with diminishing re...

36. [AMiD: Knowledge Distillation for LLMs with α-mixture ...](https://github.com/aailab-kaist/AMiD) - This repository contains an official implementation for the paper AMiD: Knowledge Distillation for L...

37. [Knowledge Distillation for LLMs with $α$-mixture Assistant ...](https://arxiv.org/abs/2510.15982) - Previous studies have proposed various discrepancy metrics, but the capacity gap and training instab...

38. [AMiD: Knowledge Distillation for LLMs with $α$-mixture ...](https://arxiv.org/pdf/2510.15982.pdf) - Published as a conference paper at ICLR 2026. In this paper, we propose a ... In KD, a significant c...

39. [Flexible Feature Distillation for Large Language Models](https://openreview.net/forum?id=aiMINHhIiQ) - Flex-KD is a parameter-free approach that dynamically selects and distills important subspaces of th...

40. [Efficient Knowledge Distillation through Low-Rank Clone](https://arxiv.org/html/2505.12781v4) - We conduct an ablation study to assess the contributions of LRC's two core components: Low-Rank Proj...

41. [Efficient Knowledge Distillation through Low-Rank Clone](https://huggingface.co/papers/2505.12781) - Low-Rank Clone (LRC) is an efficient pre-training method that enhances Small Language Models (SLMs) ...

42. [Advances in Neural Information Processing Systems 38](https://proceedings.neurips.cc/paper_files/paper/2025) - ... Main Conference Track. Multiclass Loss Geometry Matters for Generalization of Gradient Descent i...

43. [Enabling hybrid ML workflows on Amazon EKS and ...](https://aws.amazon.com/blogs/machine-learning/enabling-hybrid-ml-workflows-on-amazon-eks-and-amazon-sagemaker-with-one-click-kubeflow-on-aws-deployment/) - In this post, we discuss new Kubeflow on AWS v1.6.1 features and highlight three important integrati...

44. [How to Deploy AWS EKS with Terraform](https://oneuptime.com/blog/post/2026-01-25-terraform-aws-eks-deployment/view) - A complete guide to deploying Amazon EKS clusters with Terraform, including VPC setup, node groups, ...

45. [Installation - KubeRay Docs](https://ray-project.github.io/kuberay/deploy/installation/) - Make sure your Kubernetes cluster and Kubectl are both at version at least 1.23. Nightly version¶. e...

46. [Compute and Autoscaling - Amazon EKS](https://docs.aws.amazon.com/eks/latest/best-practices/aiml-compute.html) - For a real-time online inference workload on Spot Instances, you can configure a Karpenter NodePool ...

47. [Enable Gang Scheduling on AWS EKS · Issue #2508](https://github.com/kubernetes-sigs/kueue/issues/2508) - Documentation on how to enable Kueue gang scheduling on common managed k8's provider (GKE, EKS, AKS)...

48. [Deploying with LWS - vLLM](https://docs.vllm.ai/en/v0.6.1/serving/deploying_with_lws.html) - vLLM can be deployed with LWS on Kubernetes for distributed model serving. Please see this guide for...

49. [Storage - Amazon EKS - AWS Documentation](https://docs.aws.amazon.com/eks/latest/best-practices/aiml-storage.html) - ML workloads often rely on model files (weights), which can be large and require shared access to da...

50. [README.md - aws-samples/sample-vllm-on-eks-with-dlc - GitHub](https://github.com/aws-samples/sample-vllm-on-eks-with-dlc/blob/main/README.md) - Deploy Large Language Models on Amazon EKS using vLLM Deep Learning Containers ... FSx for Lustre: H...

51. [How to Set Up IAM Roles for EKS Service Accounts (IRSA)](https://oneuptime.com/blog/post/2026-02-12-set-up-iam-roles-for-eks-service-accounts-irsa/view) - Step 1: Create an OIDC Provider · Step 2: Create an IAM Role · Step 3: Create or Annotate the Servic...

52. [Architecture](https://www.kubeflow.org/docs/started/architecture/) - This guide introduces Kubeflow projects and how they fit in each stage of the AI lifecycle. Read the...

53. [Overview](https://www.kubeflow.org/docs/components/pipelines/overview/) - With KFP you can author components and pipelines using the KFP Python SDK, compile pipelines to an i...

54. [EleutherAI/lm-evaluation-harness - tinyBenchmarks](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/tinyBenchmarks/README.md) - In this paper, we investigate strategies to reduce the number of evaluations needed to assess the pe...

55. [[AWS] Managing GPU Nodes with Karpenter: AI/ML Workload ...](https://www.youngju.dev/blog/aws/karpenter_gpu_advanced.en) - Advanced guide for AI/ML workloads covering GPU node provisioning with Karpenter, Spot GPU strategie...

56. [How to Deploy Ray Clusters on Kubernetes for Distributed ...](https://oneuptime.com/blog/post/2026-02-09-ray-clusters-ml-training-kubernetes/view) - This guide shows you how to deploy production-ready Ray clusters on Kubernetes. Installing the KubeR...

57. [Using KubeRay and Kueue to orchestrate Ray applications ...](https://cloud.google.com/blog/products/containers-kubernetes/using-kuberay-and-kueue-to-orchestrate-ray-applications-in-gke) - Learn how KubeRay and Kueue can orchestrate Ray applications running on GKE using either priority or...

58. [Run A RayJob - Kueue](https://kueue.sigs.k8s.io/docs/tasks/run/rayjobs/) - Run a RayJob with Kueue. This page shows how to leverage Kueue's scheduling and resource management ...

59. [vLLM brings FP8 inference to the open source community](https://developers.redhat.com/articles/2024/07/15/vllm-brings-fp8-inference-open-source-community) - There is also support for dynamic FP8 quantization for existing FP16/BF16 models within vLLM by spec...

60. [Quantized Inference — torchao 0.17 documentation](https://docs.pytorch.org/ao/stable/workflows/inference.html) - For inference, we support dynamic and weight-only quantization of torch.nn.funtional.linear across v...

61. [Rearchitecting LLMs — pruning, distillation, and smaller domain ...](https://www.reddit.com/r/LLMDevs/comments/1r3kgpn/rearchitecting_llms_pruning_distillation_and/) - A quick note on availability: the book is currently in MEAP (Manning Early Access Program). That mea...

62. [[2402.01528] Decoding Speculative Decoding](https://arxiv.org/abs/2402.01528) - Speculative Decoding is a widely used technique to speed up inference for Large Language Models (LLM...
