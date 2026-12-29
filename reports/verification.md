# Verification record

## Real-IAD

The earlier unauthenticated download failed. Authorized browser access subsequently succeeded, and ten 256 × 256 category archives plus the official annotation archive were downloaded. The base annotation protocol has 151,050 view records across 30 categories. All 151,050 specimen and camera identifiers parsed; no duplicate camera keys were found within a specimen group. The ten downloaded categories contained 50,265 annotated views. Using the repository's data preparation and split routines, 42,334 decoded distinct eligible views remained after excluding 7,919 near duplicates and 12 mask conflicts.

| Split | Images | Normal | Defective | Specimen groups |
|---|---:|---:|---:|---:|
| Train | 27,979 | 17,360 | 10,619 | 6,573 |
| Validation | 6,029 | 3,735 | 2,294 | 1,417 |
| Test | 5,992 | 3,720 | 2,272 | 1,407 |
| Total | 40,000 | 24,815 | 15,185 | 9,397 |

All 40,000 selected views passed the grouped audit, including disjoint specimen IDs, paths and decoded image hashes. The manifest SHA-256 is `641fb447c6f16341be4593dbfa569cd573b6bf3eb935ba8c89459cc7582a97bd`. These are audited data preparation counts, not model evaluation results. The private image data and manifest are excluded from GitHub. The data-only routines were executed independently of the PyTorch model imports because the audit workspace has no GPU or training environment. The Colab notebook must reproduce its own audit before training. Google authentication remains pending. No real MLflow run IDs, export, winner, latency or test metrics exist.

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
- Colab GPU execution and hosted deployment have not run. The separate real-data acquisition and audit above succeeded.
