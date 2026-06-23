# SEM Quality Regression

Public code draft for a multi-scale convolutional neural network (CNN) that predicts a continuous material quality score from scanning electron microscopy (SEM) images of dry mixed lithium-iron-phosphate (LFP) cathode granulate.

The repository is intended to accompany the manuscript:

> **Improving Continuous Dry Coating of Lithium-Iron-Phosphate Cathodes through Quality Assurance and Process Monitoring with AI**  
> Philipp Heugel, Frank Sehnke, Ingo Bardenhagen, Christian Girsule, Nico Klar, Florian Hoffmann, Benjamin Schumm, Franziska Klein, Jens Tübke.  
> Manuscript submitted to *Journal of The Electrochemical Society*.

The CNN replaces subjective expert-based quality assessment with an image-based regression model. The original study uses SEM images recorded at multiple magnifications and predicts a quality score in the range `[0, 1]`.

![Model architecture](results/architecture/rem_multiscale_quality_network_ieee_final.png)

## Repository status

This is a cleaned publication draft derived from the original research notebook. It contains:

- a reusable Python package under `src/sem_quality`,
- training, evaluation, and prediction entry points,
- a documented configuration system,
- synthetic example SEM-like images for smoke tests,
- the original notebook for traceability,
- environment files based on the original conda environment,
- results and architecture documentation.

The **trained final model weights are not included in this ZIP draft** because no `.h5` / `.keras` model file was provided in the uploaded material. Place the final model at `models/final_model.h5` or attach it as a GitHub Release asset before publication.

## Model summary

| Item | Value |
|---|---|
| Task | Continuous SEM image quality regression |
| Input | Multi-scale SEM patch stack |
| Scales | `0200x`, `0270x`, `0540x`, `0950x`, `2650x`, `5400x` |
| Default patch size | `512 × 512 px` |
| Default input tensor | `(6, 1, 512, 512, 1)` without batch dimension |
| Encoder | One scale-specific CNN encoder per magnification |
| Encoder blocks | `Conv2D(64, 3×3) → LeakyReLU(0.1) → MaxPooling2D(2×2)` repeated 6 times |
| Fusion | Channel-wise concatenation of six `8 × 8 × 64` feature maps |
| Regression head | `Conv2D(192) → Conv2D(96) → Conv2D(48) → Dense(1536) → Dense(192) → Dense(48) → Dense(1)` |
| Output | `sigmoid`, quality score in `[0, 1]` |
| Loss | Mean squared error (MSE) |
| Optimizer | Adam |
| Metric | RMSE |

## Installation

### Option A: conda

```bash
conda env create -f environment.yml
conda activate sem-quality-regression
pip install -e .
```

### Option B: pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

The original environment snapshot is stored in `environment/conda-list-original.txt`.

## Data layout

Expected SEM TIFF layout:

```text
data/
└── raw/
    ├── sem_001_anything_0200x_5kV.tiff
    ├── sem_001_anything_0270x_5kV.tiff
    ├── ...
    └── sem_001_anything_5400x_5kV.tiff
```

The parser expects that filenames contain:

- one numeric batch/sample ID, for example `001`,
- one scale token ending with `x`, for example `0950x`,
- one voltage token ending with `kV`, for example `5kV`.

Labels can be supplied as a CSV file:

```csv
batch_id,quality_score
001,0.1
002,0.5
003,1.0
```

A small synthetic example dataset is included under `data/example/`. It is only intended for code tests and demonstrations; it is not part of the scientific dataset.

## Quick smoke test with synthetic data

```bash
python scripts/train.py --config configs/example.yaml
python scripts/evaluate.py --config configs/example.yaml --model outputs/example/final_model.keras
```

The example configuration uses small synthetic images and a smaller patch size to keep the smoke test fast.

## Train on the publication-style configuration

```bash
python scripts/train.py --config configs/default.yaml
```

By default, outputs are written to:

```text
outputs/default/
├── best_model.keras
├── final_model.keras
├── history.csv
└── metrics.json
```

## Predict material quality for one SEM sample

```bash
python scripts/predict.py     --model models/final_model.h5     --images         path/to/sample_0200x_5kV.tiff         path/to/sample_0270x_5kV.tiff         path/to/sample_0540x_5kV.tiff         path/to/sample_0950x_5kV.tiff         path/to/sample_2650x_5kV.tiff         path/to/sample_5400x_5kV.tiff
```

The script extracts aligned patches from the six magnifications, predicts one quality score per patch stack, and reports the mean prediction.

## Results currently documented

| Source | Metric | Value |
|---|---:|---:|
| Original notebook | best validation RMSE | approximately `0.084` |
| Manuscript text | nRMSE for most significant single resolution, `950x` | `3.89 %` |
| Manuscript text | CNN ensemble nRMSE | `3.06 %` |

See `results/metrics.json` for the structured result summary.

## Citation

Use the metadata in `CITATION.cff`. A BibTeX placeholder is also provided below and should be updated with DOI, volume, issue, and pages after publication.

```bibtex
@article{heugel2026drycoatingai,
  title   = {Improving Continuous Dry Coating of Lithium-Iron-Phosphate Cathodes through Quality Assurance and Process Monitoring with AI},
  author  = {Heugel, Philipp and Sehnke, Frank and Bardenhagen, Ingo and Girsule, Christian and Klar, Nico and Hoffmann, Florian and Schumm, Benjamin and Klein, Franziska and Tübke, Jens},
  journal = {Journal of The Electrochemical Society},
  year    = {2026},
  note    = {Manuscript under review. Update bibliographic data before final release.}
}
```

## License

This repository draft follows the previous project convention and uses the **GNU Affero General Public License v3.0**. Check institutional requirements before making the repository public.
