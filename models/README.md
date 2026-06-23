# Model weights

The trained final model is expected here as one of:

- `models/final_model.h5`
- `models/final_model.keras`

This ZIP draft does **not** contain the final trained model because no model weight file was provided with the source material.

Recommended publication options:

1. Add the final model with Git LFS, or
2. attach the final model as a GitHub Release asset, or
3. archive the model on Zenodo and link it from the README.

After adding the model, test inference with:

```bash
python scripts/predict.py --config configs/default.yaml --model models/final_model.h5 --images <six scale images>
```
