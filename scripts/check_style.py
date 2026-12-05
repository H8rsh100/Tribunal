"""Check tracked text files for forbidden Unicode em-dash and en-dash characters."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

FORBIDDEN_CODEPOINTS: dict[str, str] = {
    "\u2014": "U+2014 (em dash)",
    "\u2013": "U+2013 (en dash)",
}


@dataclass(frozen=True, slots=True)
class StyleViolation:
    """Single forbidden-character occurrence in a text file."""

    path: Path
    line: int
    column: int
    character: str
    description: str


def git_tracked_files(repo_root: Path) -> list[Path]:
    """Return tracked file paths relative to ``repo_root`` via git ls-files."""
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repo_root,
        capture_output=True,
        check=True,
    )
    raw_entries = result.stdout.split(b"\x00")
    paths: list[Path] = []
    for entry in raw_entries:
        if not entry:
            continue
        candidate = repo_root / entry.decode("utf-8")
        if candidate.is_file():
            paths.append(candidate)
    return paths


def check_file(path: Path) -> list[StyleViolation]:
    """Return all style violations found in ``path``; skip binary files."""
    raw = path.read_bytes()
    if b"\x00" in raw:
        return []
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return []

    violations: list[StyleViolation] = []
    for line_no, line_text in enumerate(text.splitlines(), start=1):
        for col_no, ch in enumerate(line_text, start=1):
            description = FORBIDDEN_CODEPOINTS.get(ch)
            if description is not None:
                violations.append(
                    StyleViolation(
                        path=path,
                        line=line_no,
                        column=col_no,
                        character=ch,
                        description=description,
                    )
                )
    return violations


def check_paths(paths: Sequence[Path]) -> list[StyleViolation]:
    """Check every file in ``paths`` and return all violations in order."""
    all_violations: list[StyleViolation] = []
    for path in paths:
        if path.is_file():
            all_violations.extend(check_file(path))
    return all_violations


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint checking provided files or all git-tracked files."""
    parser = argparse.ArgumentParser(
        description="Fail if any tracked text file contains U+2014 or U+2013.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Optional explicit paths to check. Defaults to all git-tracked files.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    targets: Sequence[Path] = args.paths if args.paths else git_tracked_files(Path.cwd())

    violations = check_paths(targets)
    for violation in violations:
        print(
            f"{violation.path}:{violation.line}:{violation.column}: "
            f"forbidden character {violation.description}",
            file=sys.stderr,
        )
    if violations:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
