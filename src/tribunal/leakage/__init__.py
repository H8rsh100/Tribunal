"""Leakage detectors L1 through L8, white-box contract, injectors, and benchmark."""

from tribunal.leakage.artifact import (
    FoldLike,
    ReferenceConstituentHistory,
    SelectionLog,
    SelectionTrial,
    UniverseMembership,
    detect_cross_split_duplicates,
    detect_overlapping_label_windows,
    detect_shuffled_cv_dependence,
    detect_survivorship_universe,
    detect_test_set_selection,
    wilson_interval,
)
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
from tribunal.leakage.whitebox import (
    detect_full_data_preprocessing,
    detect_lookahead,
)

__all__: list[str] = [
    "DeterminismCheckResult",
    "FoldLike",
    "LeakClass",
    "LeakStatus",
    "LeakageOutcome",
    "PipelineSpec",
    "ReferenceConstituentHistory",
    "SelectionLog",
    "SelectionTrial",
    "UndetectableReason",
    "UniverseMembership",
    "WhiteBoxPipeline",
    "array_max_diff",
    "build_validated_features",
    "check_pipeline_determinism",
    "detect_cross_split_duplicates",
    "detect_full_data_preprocessing",
    "detect_lookahead",
    "detect_overlapping_label_windows",
    "detect_shuffled_cv_dependence",
    "detect_survivorship_universe",
    "detect_test_set_selection",
    "frames_close",
    "validate_pipeline_inputs",
    "wilson_interval",
]
