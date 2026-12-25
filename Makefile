.PHONY: setup lint test test-slow test-all bench-dev bench reproduce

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

bench-dev:
	$(UV) run --no-sync python scripts/run_bench.py --partition dev --thresholds bench/thresholds.json --output-dir bench/results/dev --write-thresholds

bench:
	$(UV) run --no-sync python scripts/run_bench.py --partition held_out --thresholds bench/thresholds.json --output-dir bench/results

reproduce:
	@printf "Reproduction pipeline is not available in this milestone.\n" >&2
	@exit 1
