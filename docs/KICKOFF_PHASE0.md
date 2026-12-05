# Kickoff prompt (paste this to the coding agent)

Read AGENTS.md, then every file in docs/. These are binding contracts.
Execute Phase 0 only.

1. Verify the git remote and perform a test push.
2. Create the repository structure with empty typed package interfaces (no
   placeholder logic), pyproject.toml (uv, Python 3.12), Makefile (setup,
   lint, test, bench, reproduce), pre-commit config (ruff, mypy, secret scan,
   style check), and a GitHub Actions workflow running lint, mypy, tests,
   and the style check on every push.
3. Add scripts/check_style.py that fails on U+2014 and U+2013 in any tracked
   text file. Confirm that every file currently in the repo passes it. If any
   supplied document contains those characters, report the file and line and
   fix the text with commas, colons, or separate sentences, without changing
   meaning.
4. Add docs/DEVIATIONS.md with a short template for recording deviations.
5. Write a README stub containing only the project statement and the
   three-command setup.
6. Commit and push after each step following the Git protocol in AGENTS.md.
   Tag gate-0 when CI is green on a clean clone and push the tag.
7. Do not begin Phase 1.

Report: commands run, CI status, and any assumption or ambiguity found in the
contract documents. If any contract is ambiguous or contradicts another, stop
and ask rather than guess.
