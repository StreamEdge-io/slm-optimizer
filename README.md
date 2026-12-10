# slm-optimizer
SLM Platform: Optimizer — Closed-loop, parallelized architecture search and optimization service for SLMs supporting the StreamEdge Application Pipeline. Implements pruning, knowledge distillation, RAG-driven adaptation, and multi-objective Pareto search for rapid-cadence, task-optimized SLM delivery.

## License and attribution

The project's original code is available under the [PolyForm Noncommercial License 1.0.0](LICENSE), and its required attribution is in [NOTICE](NOTICE). The license permits noncommercial use, subject to its terms. When passing along copies or modifications, include a copy of the license (or its URL) and retain the required notice. It does not require public credit for private use. Commercial use generally requires separate permission from the licensor, subject to the license's terms.

The software is provided “as is,” without warranties or conditions, and liability is limited as far as applicable law allows; see the license's [No Liability](LICENSE#no-liability) section. Third-party code, data, model artifacts, and dependencies are not relicensed by this notice and may have separate terms.

## Documentation

- [SLM Optimization Platform — Master Development & Production Plan (v5)](doc/plans/SLM%20Optimization%20Platform%20%E2%80%94%20Master%20Development%20%26%20Production%20Plan%20%28v5%29.md)

## GitHub

- [Project page](https://github.com/StreamEdge-io/slm-optimizer)
- [Issues](https://github.com/StreamEdge-io/slm-optimizer/issues)

## Runbooks

- [k3s toaster installation](docs/runbooks/k3s-toaster.md)
- [k3s toaster acceptance evidence](docs/runbooks/k3s-toaster-acceptance.md)
- [Structured pruning](docs/runbooks/structured-pruning.md)
- [Knowledge distillation](docs/runbooks/knowledge-distillation.md)
- [Optuna multi-objective NAS](docs/runbooks/optuna-nas.md)
- [LoRA fine-tuning adapters](docs/runbooks/lora-adapters.md)
- [Optimized model export](docs/runbooks/optimized-model-export.md)
- [End-to-end optimization trial](docs/runbooks/e2e-optimization-trial.md)
- [Qwen quality search](docs/runbooks/qwen-quality-search.md)
- [Qwen candidate materialization](docs/runbooks/qwen-candidate-materialization.md)
- [Qwen candidate benchmark](docs/runbooks/qwen-candidate-benchmark.md)
- [Qwen soak MLflow tracking](docs/runbooks/qwen-soak-mlflow-tracking.md)
- [Qwen optimization dashboard](docs/runbooks/qwen-optimization-dashboard.md)
- [Qwen optimization soak](docs/runbooks/qwen-optimization-soak.md)
- [Qwen multi-objective tinyBenchmarks optimization](docs/runbooks/qwen-multi-objective-tinybenchmarks.md)
- [Pipeline DAG](docs/runbooks/pipeline-dag.md)
- [Optimized model export](docs/runbooks/optimized-model-export.md)
- [Pod startup latency dashboard](docs/runbooks/pod-startup-latency-dashboard.md)
- [Kubeflow Pipelines toaster](docs/runbooks/kfp-toaster.md)
- [Kubeflow Pipelines toaster validation](docs/runbooks/kfp-toaster-validation.md)
- [KFP optimization trigger](docs/runbooks/kfp-trigger.md)
- [KubeRay toaster](docs/runbooks/kuberay-toaster.md)
- [Kueue toaster queues](docs/runbooks/kueue-toaster.md)
- [Loki toaster log aggregation](docs/runbooks/loki-toaster.md)
- [Node exporter dashboard toaster validation](docs/runbooks/node-exporter-dashboard-toaster.md)
- [kube-prometheus-stack toaster deployment](docs/runbooks/kube-prometheus-stack-toaster.md)
- [GPU Operator toaster validation](docs/runbooks/gpu-operator-toaster.md)
- [DCGM Exporter ServiceMonitor toaster validation](docs/runbooks/dcgm-servicemonitor-toaster.md)
- [MLflow stack toaster](docs/runbooks/mlflow-stack-toaster.md)
