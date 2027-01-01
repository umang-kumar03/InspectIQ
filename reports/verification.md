# Verification record

## Real-IAD

Authenticated Hub access succeeded at dataset revision `6713deac4c5fb286c2139b2d674258a25af5ddde`. All ten category ZIPs and the official annotation ZIP matched their published sizes and SHA-256 hashes. The release README specifies research use only and the included license is CC BY-NC-SA 4.0. The base annotation protocol has 151,050 view records across 30 categories. All 151,050 specimen and camera identifiers parsed; no duplicate camera keys were found within a specimen group. The ten downloaded categories contained 50,265 annotated views. Using the repository's data preparation and split routines, 42,334 decoded distinct eligible views remained after excluding 7,919 near duplicates and 12 mask conflicts.

| Split | Images | Normal | Defective | Specimen groups |
|---|---:|---:|---:|---:|
| Train | 27,979 | 17,360 | 10,619 | 6,573 |
| Validation | 6,029 | 3,735 | 2,294 | 1,417 |
| Test | 5,992 | 3,720 | 2,272 | 1,407 |
| Total | 40,000 | 24,815 | 15,185 | 9,397 |

All 40,000 selected views passed the grouped audit, including disjoint specimen IDs, paths and decoded image hashes. The manifest SHA-256 is `641fb447c6f16341be4593dbfa569cd573b6bf3eb935ba8c89459cc7582a97bd`. These are audited data preparation counts, not model evaluation results. The private image data and manifest are excluded from GitHub.

## Independent reproduction

The repository pipeline at `f5c727c` reproduced the same manifest hash from the protected files. All selected views measured 256 × 256. The training loader returned an RGB tensor of shape (3, 256, 256). A private training contact sheet and class chart were generated. Local MLflow experiment `InspectIQ-data`, run `d0c9493074d044e3a45e37a6748021f9`, finished with aggregate audit counts and the manifest hash. No images were logged.

## Model evaluation

The supplied Colab run used CUDA with PyTorch 2.6.0+cu124 and seed 42. Its manifest matched the independent local audit byte for byte. The ZIP passed CRC checks. The checkpoint SHA-256 digests matched the comparison records and all three MLflow artifact copies. Each state dictionary loaded strictly into its corresponding architecture.

| Blocks | MLflow run | State | Validation F1 |
|---|---|---|---:|
| 3 | `431e2ba7ba4742d5b2798ff7d4fdf8f1` | FINISHED | 63.61% |
| 4 | `ad79d9b8b3804b74931d5b50b4acd6a3` | FINISHED | 75.16% |
| 5 | `70fa1c61966d46fcb812ace52e224d87` | FINISHED | 77.23% |

The bundle matches the selected 5-block checkpoint tensor for tensor. The decision threshold is 0.5455108880996704. Recomputing overall and per-category metrics from the saved 5,992 test scores confirmed the report and the error list. See the [results table](../README.md#verified-real-iad-results).

| Actual / predicted | Normal | Defective |
|---|---:|---:|
| Normal | 3,133 | 587 |
| Defective | 489 | 1,783 |

The model missed 21.52 of every 100 defective views and raised 15.78 false alarms per 100 normal views.

| Category | Test views | Defect F1 | Missed defects | False alarms |
|---|---:|---:|---:|---:|
| audiojack | 433 | 64.81% | 58 | 18 |
| bottle_cap | 654 | 60.00% | 94 | 70 |
| button_battery | 666 | 89.49% | 9 | 57 |
| end_cap | 685 | 81.87% | 19 | 105 |
| eraser | 704 | 59.28% | 97 | 50 |
| pcb | 602 | 86.64% | 30 | 48 |
| plastic_nut | 636 | 50.30% | 83 | 81 |
| switch | 348 | 76.35% | 22 | 61 |
| usb | 560 | 71.96% | 63 | 43 |
| zipper | 704 | 90.29% | 14 | 54 |

## Release checks

- Bundle SHA-256 `207105096343c36f301a96e0b1077da15c82d27a76d858be08feff2757493fad`.
- Chromium exercised real image uploads at 1440 and 390 pixels wide. Single inspection returned the expected score and a ZIP containing the result and a Grad-CAM PNG. Replacing and removing inputs cleared the previous result.
- A mixed batch returned one normal view, one defective view and one corrupt-file error. On-demand Grad-CAM, CSV export and reset passed.
- Docker ran as UID 10001 with the model directory mounted read-only. The health endpoint returned `ok`. Private files stay outside the image and Git.
