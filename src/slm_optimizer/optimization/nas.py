"""Optuna NAS primitives for the Epic 2 optimization loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Mapping, Protocol, Sequence


class TrialState(str, Enum):
    COMPLETE = "COMPLETE"
    FAIL = "FAIL"


@dataclass(frozen=True)
class NASConfig:
    """Configuration for the v5 Optuna multi-objective NAS study."""

    study_name: str = "slm-optimizer-nas"
    storage_url: str = "postgresql://$(OPTUNA_POSTGRES_USER):$(OPTUNA_POSTGRES_PASSWORD)@postgresql.slm-training.svc.cluster.local:5432/optuna"
    population_size: int = 8
    seed: int = 1347
    directions: tuple[str, str] = ("maximize", "minimize")
    artifact_root: str = "s3://mlflow/artifacts/slm-optimizer"
    experiment_name: str = "slm-optimizer"
    run_id: str = "local"


@dataclass(frozen=True)
class SearchSpaceConfig:
    """Allowed development search space for pruning, KD, and runtime knobs."""

    width_pruning_ratio: tuple[float, float] = (0.0, 0.35)
    depth_pruning_count: tuple[int, int] = (0, 2)
    kd_temperature: tuple[float, float] = (2.0, 6.0)
    kd_alpha: tuple[float, float] = (0.0, 1.0)
    kd_loss_configs: tuple[str, ...] = ("logit_only", "compound_kd", "flex_kd", "lrc")
    calibration_datasets: tuple[str, ...] = ("pile", "c4", "wikitext2")
    layer_alignment: tuple[str, ...] = ("same_index", "teacher_ranked", "flex_subspace")
    runtime_batch_size: tuple[int, int] = (1, 8)
    quantization: tuple[str, ...] = ("none", "int8", "int4")
    precision: tuple[str, ...] = ("bf16", "fp16")


@dataclass(frozen=True)
class NASTrial:
    number: int
    params: Mapping[str, object]
    benchmark_score: float
    latency_p95: float
    state: TrialState = TrialState.COMPLETE
    error: str | None = None


@dataclass(frozen=True)
class ParetoPoint:
    trial_number: int
    benchmark_score: float
    latency_p95: float
    params: Mapping[str, object]


@dataclass(frozen=True)
class NASStudyResult:
    study_name: str
    directions: tuple[str, str]
    storage_url: str
    sampler: str
    population_size: int
    seed: int
    trials: tuple[NASTrial, ...]
    pareto_front: tuple[ParetoPoint, ...]
    dashboard_records: tuple[Mapping[str, object], ...]
    fp8_deferred_phase: str = "Phase 6 p5/H100"

    @property
    def completed_trials(self) -> tuple[NASTrial, ...]:
        return tuple(trial for trial in self.trials if trial.state == TrialState.COMPLETE)

    @property
    def failed_trials(self) -> tuple[NASTrial, ...]:
        return tuple(trial for trial in self.trials if trial.state == TrialState.FAIL)

    def mlflow_metrics(self) -> dict[str, float]:
        completed = self.completed_trials
        return {
            "nas_completed_trials": float(len(completed)),
            "nas_failed_trials": float(len(self.failed_trials)),
            "nas_pareto_points": float(len(self.pareto_front)),
            "nas_best_benchmark_score": max((trial.benchmark_score for trial in completed), default=0.0),
            "nas_best_latency_p95": min((trial.latency_p95 for trial in completed), default=0.0),
        }


class SuggestingTrial(Protocol):
    def suggest_float(self, name: str, low: float, high: float) -> float:
        ...

    def suggest_int(self, name: str, low: int, high: int) -> int:
        ...

    def suggest_categorical(self, name: str, choices: Sequence[object]) -> object:
        ...


@dataclass
class DeterministicTrial:
    """Small Optuna-like trial used for repeatable smoke tests."""

    number: int
    params: dict[str, object] = field(default_factory=dict)

    def suggest_float(self, name: str, low: float, high: float) -> float:
        fraction = ((self.number % 5) + 1) / 6
        value = low + (high - low) * fraction
        self.params[name] = round(value, 6)
        return float(self.params[name])

    def suggest_int(self, name: str, low: int, high: int) -> int:
        value = low + (self.number % (high - low + 1))
        self.params[name] = value
        return value

    def suggest_categorical(self, name: str, choices: Sequence[object]) -> object:
        value = choices[self.number % len(choices)]
        self.params[name] = value
        return value


def create_optuna_study(config: NASConfig):
    """Create the real Optuna study with NSGA-II and PostgreSQL storage."""

    _validate_config(config)
    try:
        import optuna
    except ModuleNotFoundError as exc:
        raise RuntimeError("install optuna to create the real NAS study") from exc

    sampler = optuna.samplers.NSGAIISampler(population_size=config.population_size, seed=config.seed)
    storage = optuna.storages.RDBStorage(url=config.storage_url)
    return optuna.create_study(
        study_name=config.study_name,
        directions=list(config.directions),
        sampler=sampler,
        storage=storage,
        load_if_exists=True,
    )


def sample_search_space(trial: SuggestingTrial, search_space: SearchSpaceConfig | None = None) -> dict[str, object]:
    """Sample pruning, KD, calibration, alignment, runtime, and quantization knobs."""

    space = search_space or SearchSpaceConfig()
    _validate_search_space(space)
    return {
        "width_pruning_ratio": trial.suggest_float("width_pruning_ratio", *space.width_pruning_ratio),
        "depth_pruning_count": trial.suggest_int("depth_pruning_count", *space.depth_pruning_count),
        "kd_temperature": trial.suggest_float("kd_temperature", *space.kd_temperature),
        "kd_alpha": trial.suggest_float("kd_alpha", *space.kd_alpha),
        "kd_loss_config": trial.suggest_categorical("kd_loss_config", space.kd_loss_configs),
        "calibration_dataset": trial.suggest_categorical("calibration_dataset", space.calibration_datasets),
        "layer_alignment": trial.suggest_categorical("layer_alignment", space.layer_alignment),
        "runtime_batch_size": trial.suggest_int("runtime_batch_size", *space.runtime_batch_size),
        "quantization": trial.suggest_categorical("quantization", space.quantization),
        "precision": trial.suggest_categorical("precision", space.precision),
    }


def run_nas_smoke(
    config: NASConfig | None = None,
    *,
    search_space: SearchSpaceConfig | None = None,
    completed_trials: int = 3,
    include_failed_trial: bool = True,
    objective: Callable[[Mapping[str, object], int], tuple[float, float]] | None = None,
) -> NASStudyResult:
    """Run a deterministic local smoke study and emit Pareto/dashboard records."""

    study_config = config or NASConfig()
    _validate_config(study_config)
    objective_fn = objective or _default_objective
    total_trials = completed_trials + (1 if include_failed_trial else 0)
    trials: list[NASTrial] = []

    for index in range(total_trials):
        trial = DeterministicTrial(index)
        params = sample_search_space(trial, search_space)
        if include_failed_trial and index == total_trials - 1:
            trials.append(
                NASTrial(
                    number=index,
                    params=dict(params),
                    benchmark_score=0.0,
                    latency_p95=0.0,
                    state=TrialState.FAIL,
                    error="simulated worker failure",
                )
            )
            continue
        benchmark_score, latency_p95 = objective_fn(params, index)
        trials.append(
            NASTrial(
                number=index,
                params=dict(params),
                benchmark_score=round(benchmark_score, 6),
                latency_p95=round(latency_p95, 6),
            )
        )

    pareto_front = compute_pareto_front(trials)
    return NASStudyResult(
        study_name=study_config.study_name,
        directions=study_config.directions,
        storage_url=study_config.storage_url,
        sampler="NSGAIISampler",
        population_size=study_config.population_size,
        seed=study_config.seed,
        trials=tuple(trials),
        pareto_front=pareto_front,
        dashboard_records=export_pareto_dashboard_records(pareto_front, study_config),
    )


def compute_pareto_front(trials: Sequence[NASTrial]) -> tuple[ParetoPoint, ...]:
    """Return non-dominated points for max benchmark score and min p95 latency."""

    completed = [trial for trial in trials if trial.state == TrialState.COMPLETE]
    front: list[ParetoPoint] = []
    for candidate in completed:
        dominated = False
        for challenger in completed:
            if challenger.number == candidate.number:
                continue
            better_or_equal = (
                challenger.benchmark_score >= candidate.benchmark_score
                and challenger.latency_p95 <= candidate.latency_p95
            )
            strictly_better = (
                challenger.benchmark_score > candidate.benchmark_score
                or challenger.latency_p95 < candidate.latency_p95
            )
            if better_or_equal and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(
                ParetoPoint(
                    trial_number=candidate.number,
                    benchmark_score=candidate.benchmark_score,
                    latency_p95=candidate.latency_p95,
                    params=dict(candidate.params),
                )
            )
    return tuple(sorted(front, key=lambda point: (-point.benchmark_score, point.latency_p95)))


def export_pareto_dashboard_records(
    pareto_front: Sequence[ParetoPoint],
    config: NASConfig | None = None,
) -> tuple[Mapping[str, object], ...]:
    """Shape Pareto data for Optuna Experiment Dashboard or artifact export."""

    study_config = config or NASConfig()
    return tuple(
        {
            "study_name": study_config.study_name,
            "trial_number": point.trial_number,
            "benchmark_score": point.benchmark_score,
            "latency_p95": point.latency_p95,
            "artifact_uri": _artifact_uri(study_config, f"pareto/trial-{point.trial_number}.json"),
            "params": dict(point.params),
        }
        for point in pareto_front
    )


def optuna_objective(
    trial: SuggestingTrial,
    objective: Callable[[Mapping[str, object]], tuple[float, float]],
    search_space: SearchSpaceConfig | None = None,
) -> tuple[float, float]:
    """Optuna objective wrapper returning benchmark score and p95 latency."""

    params = sample_search_space(trial, search_space)
    benchmark_score, latency_p95 = objective(params)
    return float(benchmark_score), float(latency_p95)


def _validate_config(config: NASConfig) -> None:
    if config.directions != ("maximize", "minimize"):
        raise ValueError('NAS directions must be ("maximize", "minimize")')
    if config.population_size <= 0:
        raise ValueError("population_size must be positive")
    if not config.storage_url.startswith("postgresql://"):
        raise ValueError("Optuna storage_url must use PostgreSQL")


def _validate_search_space(search_space: SearchSpaceConfig) -> None:
    if "fp8" in {value.lower() for value in search_space.quantization}:
        raise ValueError("FP8 is deferred to Phase 6 p5/H100 and is excluded from development search")
    if search_space.width_pruning_ratio[1] > 0.35:
        raise ValueError("development width pruning cannot exceed 35%")
    if search_space.runtime_batch_size[0] <= 0:
        raise ValueError("runtime_batch_size lower bound must be positive")


def _default_objective(params: Mapping[str, object], index: int) -> tuple[float, float]:
    width_ratio = float(params["width_pruning_ratio"])
    depth_count = int(params["depth_pruning_count"])
    batch_size = int(params["runtime_batch_size"])
    quantization = str(params["quantization"])
    compression_bonus = width_ratio * 0.18 + depth_count * 0.015
    quantization_latency_bonus = {"none": 0.0, "int8": 6.0, "int4": 10.0}[quantization]
    benchmark_score = 0.91 - width_ratio * 0.12 - depth_count * 0.018 + index * 0.01
    latency_p95 = 140.0 - compression_bonus * 100.0 - quantization_latency_bonus + batch_size * 1.5
    return benchmark_score, latency_p95


def _artifact_uri(config: NASConfig, name: str) -> str:
    return "/".join(
        part.strip("/")
        for part in (
            config.artifact_root,
            config.experiment_name,
            config.run_id,
            "nas",
            name,
        )
        if part
    )
