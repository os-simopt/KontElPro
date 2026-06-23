.PHONY: install test train-example evaluate-example

install:
	pip install -e .[dev]

test:
	pytest -q

train-example:
	python scripts/train.py --config configs/example.yaml

evaluate-example:
	python scripts/evaluate.py --config configs/example.yaml --model outputs/example/final_model.keras
