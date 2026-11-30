.PHONY: install lint test check validate monza sensitivities benchmark

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests scripts && ruff format --check src tests scripts && mypy src

test:
	pytest -m "not network"

check: lint test

validate:
	lapopt validate --out docs/results/validation

monza:
	lapopt compare Monza --year 2024 --event "Italian Grand Prix" --driver NOR --lap 11 \
		--out docs/results

sensitivities:
	lapopt sensitivities Monza --out docs/results

benchmark:
	python scripts/benchmark.py --out docs/results
