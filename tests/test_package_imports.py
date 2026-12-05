"""Smoke tests verifying the Tribunal package interfaces."""

from __future__ import annotations

import importlib

import tribunal

SUBPACKAGES: tuple[str, ...] = (
    "spec",
    "snapshots",
    "splits",
    "baselines",
    "tests_stat",
    "verdict",
    "multiplicity",
    "leakage",
    "ledger",
    "corpus",
    "cli",
)


def test_package_imports_cleanly() -> None:
    """Every declared Tribunal subpackage imports with a typed __all__ list."""
    assert isinstance(tribunal.__version__, str)
    assert tribunal.__name__ == "tribunal"
    for name in SUBPACKAGES:
        module = importlib.import_module(f"tribunal.{name}")
        assert isinstance(module.__all__, list)
