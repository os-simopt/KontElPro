# SEM Quality Regression

Publication code for a multi-scale convolutional neural network (CNN) that predicts a continuous material quality score from scanning electron microscopy (SEM) images of dry mixed lithium-iron-phosphate (LFP) cathode granulate.

This repository accompanies the manuscript:

> **Improving Continuous Dry Coating of Lithium-Iron-Phosphate Cathodes through Quality Assurance and Process Monitoring with AI**  
> Philipp Heugel, Frank Sehnke, Ingo Bardenhagen, Christian Girsule, Nico Klar, Florian Hoffmann, Benjamin Schumm, Franziska Klein, Jens Tübke.  
> Manuscript submitted to *Journal of The Electrochemical Society*.

![Model architecture](results/architecture/rem_multiscale_quality_network_ieee_final.png)

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .[dev]

make test lint format-check
python scripts/train.py --config configs/example.yaml
python scripts/evaluate.py --config configs/example.yaml --model outputs/example/final_model.keras
```

The example config uses a small real SEM subset in `data/example/sem_tiff` and a reduced model size, so the smoke test runs quickly on CPU. The example data are for code validation only, not for scientific metric reporting.

## What Is Included

- reusable Python package in `src/sem_quality`
- CLI scripts for training, evaluation, prediction, and model export
- configuration files for a fast example run and the publication-style model
- small real SEM example subset with labels for smoke tests
- original research notebook in `notebooks/` for traceability
- model card, data notes, release checklist, and architecture figure

The final trained model weights are not included. Add them to `models/final_model.h5`, store them with Git LFS, or publish them as a GitHub Release asset.

## Model Summary

| Item | Value |
|---|---|
| Task | Continuous SEM image quality regression |
| Input | Multi-scale SEM patch stack |
| Scales | `0200x`, `0270x`, `0540x`, `0950x`, `2650x`, `5400x` |
| Publication patch size | `512 x 512 px` |
| Publication input tensor | `(6, 1, 512, 512, 1)` without batch dimension |
| Encoder | One CNN encoder per magnification |
| Encoder blocks | `Conv2D(64, 3x3) -> LeakyReLU(0.1) -> MaxPooling2D(2x2)`, repeated 6 times |
| Fusion | Channel-wise concatenation of six `8 x 8 x 64` feature maps |
| Regression head | `Conv2D(192) -> Conv2D(96) -> Conv2D(48) -> Dense(1536) -> Dense(192) -> Dense(48) -> Dense(1)` |
| Output | `sigmoid`, quality score in `[0, 1]` |
| Loss / metric | MSE / RMSE |

## Data Layout

Expected TIFF layout:

```text
data/raw/
├── CT_006_002_01_02_0002_0200x_5kV.tiff
├── CT_006_002_01_02_0003_0270x_5kV.tiff
├── ...
└── CT_006_002_01_02_0007_5400x_5kV.tiff
```

Filenames must contain:

- one numeric batch/sample ID, for example `006`
- one magnification token ending in `x`, for example `0950x`
- one voltage token ending in `kV`, for example `5kV`

Labels are supplied as CSV:

```csv
batch_id,quality_score
006,0.5
007,0.5
008,0.1
```

## Training

Fast example run:

```bash
python scripts/train.py --config configs/example.yaml
```

Publication-style run:

```bash
python scripts/train.py --config configs/default.yaml
```

Default outputs:

```text
outputs/default/
├── best_model.keras
├── final_model.keras
├── history.csv
└── metrics.json
```

## Prediction

```bash
python scripts/predict.py \
  --config configs/default.yaml \
  --model models/final_model.h5 \
  --images \
    path/to/sample_0200x_5kV.tiff \
    path/to/sample_0270x_5kV.tiff \
    path/to/sample_0540x_5kV.tiff \
    path/to/sample_0950x_5kV.tiff \
    path/to/sample_2650x_5kV.tiff \
    path/to/sample_5400x_5kV.tiff
```

The script extracts aligned patches from all six magnifications, predicts one score per patch stack, and reports summary statistics.

## Notebook Alignment

The package follows the original notebook logic:

- `cv2.resize(..., dsize=(2176, 2048))`
- crop to the upper `1024` rows
- extract overlapping square patches with stride `patch_size / 4`
- use the six SEM magnifications listed above
- split every third image into half train and half validation patches
- normalize image intensities by `255`

The cleaned code adds stable sorting, config files, CLI entry points, tests, and explicit shape checks.

## Authorship

Code authors:

- Nico Klar, Center for Solar Energy and Hydrogen Research Baden-Württemberg (ZSW)
- Frank Sehnke, Center for Solar Energy and Hydrogen Research Baden-Württemberg (ZSW)

Scientific contributors and responsible manuscript authors:

| Author | Institute / affiliation |
|---|---|
| Philipp Heugel | Fraunhofer Institute for Chemical Technology (ICT), Applied Electrochemistry |
| Frank Sehnke | Center for Solar Energy and Hydrogen Research Baden-Württemberg (ZSW) |
| Ingo Bardenhagen | Fraunhofer Institute for Manufacturing Technology and Advanced Materials (IFAM) |
| Christian Girsule | Fraunhofer Institute for Material and Beam Technology (IWS), Battery Technology |
| Nico Klar | Center for Solar Energy and Hydrogen Research Baden-Württemberg (ZSW) |
| Florian Hoffmann | Fraunhofer Institute for Material and Beam Technology (IWS) |
| Benjamin Schumm | Fraunhofer Institute for Material and Beam Technology (IWS) |
| Franziska Klein | Fraunhofer Institute for Chemical Technology (ICT) |
| Jens Tübke | Fraunhofer Institute for Chemical Technology (ICT) |

## Results Reference

| Source | Metric | Value |
|---|---:|---:|
| Original notebook | best validation RMSE | approximately `0.084` |
| Manuscript text | nRMSE for most significant single resolution, `950x` | `3.89 %` |
| Manuscript text | CNN ensemble nRMSE | `3.06 %` |

See `results/metrics.json` for the structured summary.

## Citation

Use `CITATION.cff`. Update DOI, volume, issue, and pages after publication.

## License

This repository uses the **GNU Affero General Public License v3.0 or later**. Confirm institutional approval before making the repository public.
