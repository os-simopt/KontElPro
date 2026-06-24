# Model card: SEM Quality Regression CNN

## Intended use

The model predicts a continuous material quality score from multi-scale SEM images of dry mixed LFP cathode granulate. It is intended for research use in AI-supported quality assurance and process monitoring for dry electrode manufacturing.

## Inputs

A sample consists of six aligned grayscale SEM patches from the magnifications `0200x`, `0270x`, `0540x`, `0950x`, `2650x`, and `5400x`. The publication-style model expects input tensors of shape `(6, 1, 512, 512, 1)` without the batch dimension.

## Output

The output is a single scalar `q_hat` in `[0, 1]`, interpreted as a predicted material quality score.

## Training target

The target labels are expert quality evaluations normalized to the range `[0, 1]`.

## Limitations

- The repository draft does not include the complete proprietary/raw scientific dataset.
- The ZIP draft does not include trained final weights because no model file was provided.
- The original notebook used a patch-level train/validation split and no independent test split.
- Example data in `data/example` are a small real SEM subset and must not be used for scientific conclusions.
- Model predictions are only meaningful for SEM images generated under comparable imaging and material conditions.

## Recommended publication steps

1. Add the final trained model to a GitHub Release or track it with Git LFS.
2. Confirm that the included SEM example subset is approved for public release.
3. Update `CITATION.cff` after DOI assignment.
4. Report whether the final metric is validation-only or based on an independent test set.
