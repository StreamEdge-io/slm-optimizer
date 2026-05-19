"""GPU-resident Qwen quality search primitives for Epic 8."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_QWEN_MODEL_ID = "Qwen/Qwen2-1.5B"
DEFAULT_HELDOUT_PROMPTS = (
    "Structured pruning removes redundant transformer capacity while preserving task quality.",
    "Knowledge distillation transfers behavior from a larger teacher into a smaller student model.",
    "A deployment candidate must balance next-token loss, latency, throughput, and GPU memory.",
)


@dataclass(frozen=True)
class QwenPruningMaskSpec:
    """One fast-search pruning candidate represented by runtime masks."""

    candidate_id: str
    depth_layers: tuple[int, ...] = ()
    width_keep_ratio: float = 1.0
    width_targets: tuple[str, ...] = ("self_attn", "mlp")

    def validate(self) -> None:
        if not self.candidate_id.strip():
            raise ValueError("candidate_id cannot be empty")
        if not 0.0 < self.width_keep_ratio <= 1.0:
            raise ValueError("width_keep_ratio must be in (0.0, 1.0]")
        if any(index < 0 for index in self.depth_layers):
            raise ValueError("depth_layers must be non-negative")
        if not self.width_targets:
            raise ValueError("width_targets cannot be empty")


@dataclass(frozen=True)
class QwenQualitySearchConfig:
    """Configuration for the GPU-resident two-phase quality search."""

    run_id: str = "qwen-quality-search"
    output_dir: Path = Path("/tmp/slm-optimizer-qwen-quality-search")
    model_id: str = DEFAULT_QWEN_MODEL_ID
    local_files_only: bool = True
    device: str = "cuda"
    max_loss_regression: float = 0.05
    heldout_prompts: tuple[str, ...] = DEFAULT_HELDOUT_PROMPTS
    candidates: tuple[QwenPruningMaskSpec, ...] = (
        QwenPruningMaskSpec(candidate_id="depth0-width995", depth_layers=(), width_keep_ratio=0.995),
        QwenPruningMaskSpec(candidate_id="depth0-width99", depth_layers=(), width_keep_ratio=0.99),
    )
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "qwen-quality-search"
    artifact_root: str = "s3://mlflow/artifacts/slm-optimizer"

    @property
    def max_candidate_loss(self) -> float:
        return 1.0 + self.max_loss_regression


@dataclass(frozen=True)
class QwenCandidateQualityResult:
    candidate_id: str
    accepted: bool
    heldout_loss: float
    perplexity: float
    loss_regression: float
    depth_layers: tuple[int, ...]
    width_keep_ratio: float
    width_targets: tuple[str, ...]
    masks_applied: int
    masks_restored: bool
    mlflow: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "accepted": self.accepted,
            "heldout_loss": self.heldout_loss,
            "perplexity": self.perplexity,
            "loss_regression": self.loss_regression,
            "depth_layers": list(self.depth_layers),
            "width_keep_ratio": self.width_keep_ratio,
            "width_targets": list(self.width_targets),
            "masks_applied": self.masks_applied,
            "masks_restored": self.masks_restored,
            "mlflow": dict(self.mlflow),
        }


@dataclass(frozen=True)
class QwenQualitySearchReport:
    run_id: str
    model_id: str
    device: str
    local_files_only: bool
    base_heldout_loss: float
    base_perplexity: float
    max_loss_regression: float
    accepted_count: int
    rejected_count: int
    wall_clock_seconds: float
    candidates: tuple[QwenCandidateQualityResult, ...]
    failure_modes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "device": self.device,
            "local_files_only": self.local_files_only,
            "base_heldout_loss": self.base_heldout_loss,
            "base_perplexity": self.base_perplexity,
            "max_loss_regression": self.max_loss_regression,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "wall_clock_seconds": self.wall_clock_seconds,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "failure_modes": list(self.failure_modes),
        }


class AppliedQwenMasks:
    """Removable runtime mask handles for one Qwen candidate."""

    def __init__(self, handles: Sequence[Any]):
        self._handles = tuple(handles)
        self.restored = False

    @property
    def count(self) -> int:
        return len(self._handles)

    def restore(self) -> None:
        for handle in self._handles:
            handle.remove()
        self.restored = True

    def __enter__(self) -> "AppliedQwenMasks":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.restore()


def run_qwen_quality_search(config: QwenQualitySearchConfig | None = None) -> QwenQualitySearchReport:
    """Load Qwen once, run masked candidates, and log accepted candidates."""

    search_config = config or QwenQualitySearchConfig()
    start = time.monotonic()
    search_config.output_dir.mkdir(parents=True, exist_ok=True)
    for candidate in search_config.candidates:
        candidate.validate()

    torch, tokenizer_cls, model_cls = _require_hf_runtime()
    device = _resolve_device(torch, search_config.device)
    if device == "cuda" and not torch.cuda.is_available():
        return _failure_report(search_config, start, device, ("cuda_unavailable",))

    try:
        tokenizer = tokenizer_cls.from_pretrained(
            search_config.model_id,
            local_files_only=search_config.local_files_only,
            trust_remote_code=True,
        )
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = model_cls.from_pretrained(
            search_config.model_id,
            local_files_only=search_config.local_files_only,
            trust_remote_code=True,
            dtype=dtype,
        )
    except Exception as exc:  # pragma: no cover - live dependency/environment surface
        return _failure_report(search_config, start, device, (f"qwen_load_failed: {exc}",))

    model.to(device)
    model.eval()
    base_loss = _heldout_next_token_loss(torch, model, tokenizer, search_config.heldout_prompts, device)
    base_perplexity = _perplexity(base_loss)
    max_loss = base_loss * search_config.max_candidate_loss
    results: list[QwenCandidateQualityResult] = []

    for candidate in search_config.candidates:
        with apply_qwen_pruning_masks(torch, model, candidate, device=device) as masks:
            candidate_loss = _heldout_next_token_loss(torch, model, tokenizer, search_config.heldout_prompts, device)
            candidate_perplexity = _perplexity(candidate_loss)
            loss_regression = (candidate_loss - base_loss) / base_loss if base_loss else math.inf
            accepted = candidate_loss <= max_loss
            mlflow_payload: Mapping[str, object] = {}
            if accepted:
                mlflow_payload = _log_candidate_to_mlflow(
                    search_config,
                    candidate,
                    base_loss=base_loss,
                    candidate_loss=candidate_loss,
                    candidate_perplexity=candidate_perplexity,
                    loss_regression=loss_regression,
                    masks_applied=masks.count,
                )
        results.append(
            QwenCandidateQualityResult(
                candidate_id=candidate.candidate_id,
                accepted=accepted,
                heldout_loss=round(candidate_loss, 6),
                perplexity=round(candidate_perplexity, 6),
                loss_regression=round(loss_regression, 6),
                depth_layers=candidate.depth_layers,
                width_keep_ratio=candidate.width_keep_ratio,
                width_targets=candidate.width_targets,
                masks_applied=masks.count,
                masks_restored=masks.restored,
                mlflow=mlflow_payload,
            )
        )

    report = QwenQualitySearchReport(
        run_id=search_config.run_id,
        model_id=search_config.model_id,
        device=device,
        local_files_only=search_config.local_files_only,
        base_heldout_loss=round(base_loss, 6),
        base_perplexity=round(base_perplexity, 6),
        max_loss_regression=search_config.max_loss_regression,
        accepted_count=sum(1 for result in results if result.accepted),
        rejected_count=sum(1 for result in results if not result.accepted),
        wall_clock_seconds=round(time.monotonic() - start, 6),
        candidates=tuple(results),
    )
    _write_report(search_config.output_dir, report)
    return report


def apply_qwen_pruning_masks(torch: Any, model: Any, spec: QwenPruningMaskSpec, *, device: str) -> AppliedQwenMasks:
    """Apply temporary depth and width masks without reloading the model."""

    spec.validate()
    handles: list[Any] = []
    layer_pattern = re.compile(r"(?:^|\.)layers\.(\d+)$")
    depth_layers = set(spec.depth_layers)

    for name, module in model.named_modules():
        layer_match = layer_pattern.search(name)
        if layer_match and int(layer_match.group(1)) in depth_layers:
            handles.append(module.register_forward_hook(_skip_layer_hook))
            continue

        if spec.width_keep_ratio < 1.0 and _is_width_target(name, spec.width_targets):
            out_features = int(getattr(module, "out_features", 0) or 0)
            if out_features > 0:
                mask = _channel_mask(torch, out_features, spec.width_keep_ratio, device)
                handles.append(module.register_forward_hook(_width_mask_hook(mask)))

    return AppliedQwenMasks(handles)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run GPU-resident Qwen quality search")
    parser.add_argument("--run-id", default="qwen-quality-search")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/slm-optimizer-qwen-quality-search"))
    parser.add_argument("--model-id", default=DEFAULT_QWEN_MODEL_ID)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--allow-downloads", action="store_true")
    parser.add_argument("--max-loss-regression", type=float, default=0.05)
    parser.add_argument("--mlflow-tracking-uri")
    parser.add_argument("--mlflow-experiment-name", default="qwen-quality-search")
    args = parser.parse_args(argv)
    report = run_qwen_quality_search(
        QwenQualitySearchConfig(
            run_id=args.run_id,
            output_dir=args.output_dir,
            model_id=args.model_id,
            device=args.device,
            local_files_only=not args.allow_downloads,
            max_loss_regression=args.max_loss_regression,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
            mlflow_experiment_name=args.mlflow_experiment_name,
        )
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if not report.failure_modes else 1


def _heldout_next_token_loss(torch: Any, model: Any, tokenizer: Any, prompts: Sequence[str], device: str) -> float:
    batch = tokenizer(tuple(prompts), return_tensors="pt", padding=True)
    batch = {key: value.to(device) for key, value in batch.items()}
    labels = batch["input_ids"].clone()
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is not None:
        labels[labels == pad_token_id] = -100
    with torch.no_grad():
        outputs = model(**batch, labels=labels)
    return float(outputs.loss.detach().cpu().item())


def _log_candidate_to_mlflow(
    config: QwenQualitySearchConfig,
    candidate: QwenPruningMaskSpec,
    *,
    base_loss: float,
    candidate_loss: float,
    candidate_perplexity: float,
    loss_regression: float,
    masks_applied: int,
) -> Mapping[str, object]:
    artifact_uri = (
        f"{config.artifact_root.rstrip('/')}/{config.mlflow_experiment_name}/{config.run_id}/"
        f"quality-search/{candidate.candidate_id}"
    )
    if not config.mlflow_tracking_uri:
        return {
            "tracking_enabled": False,
            "planned_experiment": config.mlflow_experiment_name,
            "artifact_uri": artifact_uri,
        }

    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - optional dependency surface
        raise RuntimeError("install the tracking optional dependencies to log Qwen candidates") from exc

    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"{config.run_id}-{candidate.candidate_id}") as run:
        mlflow.log_params(
            {
                "schema.version": "qwen-quality-search-v1",
                "candidate_id": candidate.candidate_id,
                "base_model_id": config.model_id,
                "local_files_only": str(config.local_files_only).lower(),
                "depth_layers": ",".join(str(index) for index in candidate.depth_layers),
                "width_keep_ratio": str(candidate.width_keep_ratio),
                "width_targets": ",".join(candidate.width_targets),
                "artifact_uri": artifact_uri,
            }
        )
        mlflow.log_metrics(
            {
                "quality.base_heldout_loss": float(base_loss),
                "quality.heldout_loss": float(candidate_loss),
                "quality.perplexity": float(candidate_perplexity),
                "quality.loss_regression": float(loss_regression),
                "quality.max_loss_regression": float(config.max_loss_regression),
                "quality.accepted": 1.0,
                "pruning.masks_applied": float(masks_applied),
            }
        )
        mlflow.set_tags(
            {
                "slm.schema.version": "qwen-quality-search-v1",
                "slm.base_model": config.model_id,
                "slm.candidate_id": candidate.candidate_id,
                "slm.stage": "quality_search",
                "slm.artifact.candidate": artifact_uri,
            }
        )
        return {
            "tracking_enabled": True,
            "tracking_uri": config.mlflow_tracking_uri,
            "experiment_name": config.mlflow_experiment_name,
            "run_id": run.info.run_id,
            "artifact_uri": artifact_uri,
        }


def _resolve_device(torch: Any, requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _require_hf_runtime() -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(str(exc)) from exc
    return torch, AutoTokenizer, AutoModelForCausalLM


def _is_width_target(module_name: str, targets: Sequence[str]) -> bool:
    if not any(target in module_name for target in targets):
        return False
    return any(suffix in module_name for suffix in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))


def _skip_layer_hook(module: Any, inputs: tuple[Any, ...], output: Any) -> Any:
    if not inputs:
        return output
    hidden_states = inputs[0]
    if isinstance(output, tuple):
        return (hidden_states, *output[1:])
    return hidden_states


def _width_mask_hook(mask: Any):
    def hook(module: Any, inputs: tuple[Any, ...], output: Any) -> Any:
        return output * mask.to(device=output.device, dtype=output.dtype)

    return hook


def _channel_mask(torch: Any, out_features: int, keep_ratio: float, device: str) -> Any:
    keep_count = max(1, min(out_features, int(round(out_features * keep_ratio))))
    mask = torch.zeros(out_features, device=device)
    mask[:keep_count] = 1.0
    return mask


def _perplexity(loss: float) -> float:
    return math.exp(min(loss, 20.0))


def _failure_report(
    config: QwenQualitySearchConfig,
    start: float,
    device: str,
    failure_modes: tuple[str, ...],
) -> QwenQualitySearchReport:
    report = QwenQualitySearchReport(
        run_id=config.run_id,
        model_id=config.model_id,
        device=device,
        local_files_only=config.local_files_only,
        base_heldout_loss=0.0,
        base_perplexity=0.0,
        max_loss_regression=config.max_loss_regression,
        accepted_count=0,
        rejected_count=0,
        wall_clock_seconds=round(time.monotonic() - start, 6),
        candidates=(),
        failure_modes=failure_modes,
    )
    _write_report(config.output_dir, report)
    return report


def _write_report(output_dir: Path, report: QwenQualitySearchReport) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qwen-quality-search-report.json").write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
