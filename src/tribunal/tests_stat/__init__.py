"""Primary statistical tests and power analysis."""

from tribunal.tests_stat.core import (
    StatTestResult,
    benjamini_hochberg,
    compute_loss_differential,
    diebold_mariano_test,
    exact_binomial_test,
    hac_default_lag,
    hac_t_test,
    holm_bonferroni,
    mcnemar_exact_test,
    newey_west_lrv,
)

__all__: list[str] = [
    "StatTestResult",
    "benjamini_hochberg",
    "compute_loss_differential",
    "diebold_mariano_test",
    "exact_binomial_test",
    "hac_default_lag",
    "hac_t_test",
    "holm_bonferroni",
    "mcnemar_exact_test",
    "newey_west_lrv",
]
