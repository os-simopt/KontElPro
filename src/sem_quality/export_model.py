"""Utilities for converting and checking trained Keras model files."""

from __future__ import annotations

import argparse
from pathlib import Path

from sem_quality.model import load_trained_model


def export_model(input_model: str | Path, output_model: str | Path) -> None:
    """Load a Keras model and save it to another path/format."""

    model = load_trained_model(input_model, compile=False)
    model.save(output_model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a trained Keras model file.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_model(args.input, args.output)


if __name__ == "__main__":
    main()
