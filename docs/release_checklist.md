# Release checklist before making the repository public

- [ ] Confirm institutional approval for public release.
- [ ] Confirm AGPL-3.0-or-later is the desired license.
- [ ] Add the final trained model file or publish it as a GitHub Release asset.
- [ ] Replace synthetic example data with approved representative SEM example images, if possible.
- [ ] Update `CITATION.cff` with DOI, volume, issue, and pages after publication.
- [ ] Check that no confidential raw data, reviewer-only manuscript files, credentials, or local paths are included.
- [ ] Run `pytest` in the conda environment.
- [ ] Run the example smoke test: `python scripts/train.py --config configs/example.yaml`.
- [ ] Create a GitHub release and archive it on Zenodo if a DOI is required.
