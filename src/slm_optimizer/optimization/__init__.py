"""Optimization primitives for the SLM Optimizer."""

from .pruning import (
    ArtifactConvention,
    CalibrationDataset,
    LayerSpec,
    PrecisionPolicy,
    PruningConfig,
    PruningMetadata,
    PruningPlan,
    SparsityScheduler,
    apply_pruning,
    build_artifact_uri,
)
from .kd import (
    DistillationExample,
    FrozenTeacher,
    KDConfig,
    KDLossConfig,
    KDMetadata,
    KDTrainingResult,
    LinearStudent,
    build_pytorchjob_manifest,
    run_distillation,
    select_loss_config,
)

__all__ = [
    "ArtifactConvention",
    "CalibrationDataset",
    "DistillationExample",
    "FrozenTeacher",
    "KDConfig",
    "KDLossConfig",
    "KDMetadata",
    "KDTrainingResult",
    "LayerSpec",
    "LinearStudent",
    "PrecisionPolicy",
    "PruningConfig",
    "PruningMetadata",
    "PruningPlan",
    "SparsityScheduler",
    "apply_pruning",
    "build_artifact_uri",
    "build_pytorchjob_manifest",
    "run_distillation",
    "select_loss_config",
]
