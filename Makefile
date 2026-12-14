.PHONY: setup lint test test-slow test-all bench reproduce

UV ?= uv

setup:
	$(UV) sync --locked
	$(UV) run pre-commit install

lint:
	$(UV) run ruff check src tests scripts
	$(UV) run ruff format --check src tests scripts
	$(UV) run mypy --strict src tests scripts
	$(UV) run python scripts/check_style.py

test:
	$(UV) run pytest -m "not slow" --cov=tribunal --cov-report=term-missing

test-slow:
	$(UV) run pytest -m slow -v

test-all:
	$(UV) run pytest --cov=tribunal --cov-report=term-missing

bench:
	@printf "Benchmark runner is not available in this milestone.\n" >&2
	@exit 1

reproduce:
	@printf "Reproduction pipeline is not available in this milestone.\n" >&2
	@exit 1
