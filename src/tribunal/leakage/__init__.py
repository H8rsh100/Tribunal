"""Leakage detectors L1 through L8, white-box contract, injectors, and benchmark."""

from tribunal.leakage.contract import (
    DeterminismCheckResult,
    WhiteBoxPipeline,
    array_max_diff,
    build_validated_features,
    check_pipeline_determinism,
    frames_close,
    validate_pipeline_inputs,
)
from tribunal.leakage.models import (
    LeakageOutcome,
    LeakClass,
    LeakStatus,
    PipelineSpec,
    UndetectableReason,
)

__all__: list[str] = [
    "DeterminismCheckResult",
    "LeakClass",
    "LeakStatus",
    "LeakageOutcome",
    "PipelineSpec",
    "UndetectableReason",
    "WhiteBoxPipeline",
    "array_max_diff",
    "build_validated_features",
    "check_pipeline_determinism",
    "frames_close",
    "validate_pipeline_inputs",
]
