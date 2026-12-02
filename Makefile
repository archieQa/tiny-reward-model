# One entry point for humans and CI. `make check` is exactly what CI runs.
.PHONY: install fmt lint typecheck test check quick reproduce report clean

install:            ## dev environment + git hooks
	uv sync
	uv run pre-commit install || true

fmt:                ## rewrite files to the house style
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff format --check .
	uv run ruff check .

typecheck:
	uv run mypy src tests

test:               ## full suite with the 85% coverage gate (no model download, ~5 s)
	uv run pytest

check: lint typecheck test

quick:              ## the whole pipeline on 2,000 training pairs (~30 min)
	QUICK=1 ./scripts/run.sh

reproduce:          ## every number in the README (~2 h on an M2 Pro, $0)
	./scripts/run.sh

report:             ## charts, results/summary.json and the README numbers from results/*.json
	uv run trm report --readme README.md

clean:
	rm -rf .coverage coverage.xml htmlcov .mypy_cache .ruff_cache .pytest_cache
