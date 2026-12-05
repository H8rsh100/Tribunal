"""Tests for scripts/check_style.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def _load_check_style() -> ModuleType:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "check_style.py"
    spec = importlib.util.spec_from_file_location("check_style", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_clean_file_passes(tmp_path: Path) -> None:
    """Files with standard ASCII hyphens and punctuation report zero violations."""
    check_style = _load_check_style()
    target = tmp_path / "clean.md"
    target.write_text(
        "Standard ASCII text, commas: colons, and hyphen-compounds.\n",
        encoding="utf-8",
    )

    assert check_style.check_file(target) == []
    assert check_style.main([str(target)]) == 0


def test_detects_em_and_en_dashes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Files containing U+2014 or U+2013 report exact locations and return exit code 1."""
    check_style = _load_check_style()
    target = tmp_path / "bad.md"
    target.write_text(
        "line one clean\nline two has \u2014 em dash\nline three has \u2013 en dash\n",
        encoding="utf-8",
    )

    exit_code = check_style.main([str(target)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert f"{target}:2:14:" in captured.err
    assert "U+2014" in captured.err
    assert f"{target}:3:16:" in captured.err
    assert "U+2013" in captured.err


def test_skips_binary_files(tmp_path: Path) -> None:
    """Binary payloads containing null bytes are skipped without error."""
    check_style = _load_check_style()
    target = tmp_path / "blob.bin"
    target.write_bytes(b"\x00\xff\xfe\xe2\x80\x94")

    assert check_style.check_file(target) == []
    assert check_style.main([str(target)]) == 0
