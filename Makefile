.PHONY: reproduce-198694 layouts accuracy repair benchmark gate test lint

PYTHON ?= uv run python

reproduce-198694:
	$(PYTHON) experiments/reproduce_198694.py

layouts:
	$(PYTHON) experiments/generate_cases.py

accuracy: layouts
	$(PYTHON) experiments/run_accuracy.py

repair: layouts
	$(PYTHON) experiments/run_repair.py

benchmark:
	$(PYTHON) experiments/run_benchmark.py

gate:
	$(PYTHON) experiments/reproduce_198694.py
	$(PYTHON) experiments/generate_cases.py
	$(PYTHON) experiments/run_accuracy.py
	$(PYTHON) experiments/run_repair.py
	$(PYTHON) experiments/run_benchmark.py
	$(PYTHON) experiments/check_gate.py

test:
	uv run pytest

lint:
	uv run ruff check .
