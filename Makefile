PYTHON ?= python

.PHONY: install test lint format-check format train-example evaluate-example

install:
	$(PYTHON) -m pip install -e .[dev]

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

format-check:
	$(PYTHON) -m ruff format --check src scripts tests

format:
	$(PYTHON) -m ruff format src scripts tests

train-example:
	$(PYTHON) scripts/train.py --config configs/example.yaml

evaluate-example:
	$(PYTHON) scripts/evaluate.py --config configs/example.yaml --model outputs/example/final_model.keras
