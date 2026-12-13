"""Verdict decision engine and immutable result records."""

from tribunal.verdict.engine import (
    BaselineEvaluation,
    DeflationBlock,
    DetectorOutcome,
    DetectorStatus,
    FoldInput,
    VerdictReasonCode,
    VerdictRecord,
    VerdictStatus,
    evaluate_claim,
    write_verdict_record,
)

__all__: list[str] = [
    "BaselineEvaluation",
    "DeflationBlock",
    "DetectorOutcome",
    "DetectorStatus",
    "FoldInput",
    "VerdictReasonCode",
    "VerdictRecord",
    "VerdictStatus",
    "evaluate_claim",
    "write_verdict_record",
]
