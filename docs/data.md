# Data documentation

## Original data

The original experiments used SEM images of dry mixed LFP granulate at several magnifications. The full dataset is not included in this draft repository.

## Filename requirements

The loader expects each TIFF filename to contain:

- a numeric batch ID, e.g. `001`,
- a magnification token, e.g. `0950x`,
- a voltage token, e.g. `5kV`.

Example:

```text
sem_001_lfp_0950x_5kV.tiff
```

## Labels

Labels must be provided as CSV:

```csv
batch_id,quality_score
001,0.1
002,0.5
003,1.0
```

## Example data

The files in `data/example/sem_tiff` are a small real SEM subset from the original `data-multi` directory. The subset contains three labeled samples with all six magnifications and is included only to test repository commands and CI behavior.

The example subset is not large enough for scientific performance claims.
