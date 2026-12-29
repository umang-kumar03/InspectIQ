# Verification record

## Real-IAD

The Hub API request failed at the network proxy with HTTP 403. No cached credentials or CUDA device were available. Downloaded archives 0, selected real views 0. Dataset revision, actual schema, specimen numbering, class counts and licensing files remain unverified. No real MLflow run IDs, export, winner, latency or test metrics exist.

| Blocks | Validation AP | Defect F1 | Recall | Threshold |
|---|---|---|---|---|
| 3 | Unrun | — | — | — |
| 4 | Unrun | — | — | — |
| 5 | Unrun | — | — | — |

After training inspect private/comparison.json and private/test.json. Both include overall and category metrics. Matrix order is [[TN, FP], [FN, TP]]. AP means average precision. ROC-AUC is undefined for a one-class category. CPU timings exclude decoding and use 5 warmups and 30 timed single-image forwards. Review test-pr.png and any errors.png privately.

## Engineering checks

- Python 3.12 CPU environment, pip check passed. Pytest output from the implementation run was `11 passed, 16 warnings in 14.46s`. Warnings came from dependencies.
- Six temporary synthetic views, one epoch per depth, local MLflow, validation selection, locked test cache, repeat run and bundle reload. These fixtures carry no evidence about classification quality.
- Chromium at 1440×950 and 390×844 inspected preview mode. Desktop automation exercised file upload, replacement, removal, inspection, ZIP, mixed-validity batch, Grad-CAM action, CSV and reset.
- Docker CPU build used a BuildKit mount of the host CA bundle for TLS verification. Corrected non-root file ownership. Health endpoint returned `ok`. Verified browser inference with a temporary read-only synthetic bundle. No demo weights are included.
- Colab GPU execution, gated data and hosted deployment were not run.
