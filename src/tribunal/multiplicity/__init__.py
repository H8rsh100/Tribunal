"""Trial logging, multiplicity correction, DSR, and PBO."""

from tribunal.multiplicity.dsr import (
    EULER_MASCHERONI,
    DeflationSensitivityRow,
    DsrResult,
    MultiplicityComputationError,
    TrialVarianceUnavailableError,
    deflated_sharpe_from_series,
    deflated_sharpe_ratio,
    expected_max_sharpe_benchmark,
    family_trial_summary,
    probabilistic_sharpe_ratio,
)
from tribunal.multiplicity.pbo import PboResult, compute_pbo
from tribunal.multiplicity.trial_log import (
    GENESIS_PREV_HASH,
    ReturnSummaryStats,
    TrialLogTamperError,
    TrialRecord,
    append_trial,
    compute_return_summary_stats,
    count_distinct,
    list_family,
    load_series,
    verify_chain,
)

__all__: list[str] = [
    "EULER_MASCHERONI",
    "GENESIS_PREV_HASH",
    "DeflationSensitivityRow",
    "DsrResult",
    "MultiplicityComputationError",
    "PboResult",
    "ReturnSummaryStats",
    "TrialLogTamperError",
    "TrialRecord",
    "TrialVarianceUnavailableError",
    "append_trial",
    "compute_pbo",
    "compute_return_summary_stats",
    "count_distinct",
    "deflated_sharpe_from_series",
    "deflated_sharpe_ratio",
    "expected_max_sharpe_benchmark",
    "family_trial_summary",
    "list_family",
    "load_series",
    "probabilistic_sharpe_ratio",
    "verify_chain",
]
