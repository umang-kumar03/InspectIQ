# InspectIQ robustness and review policy

**Decision:** Keep the five-block CNN, square stretch, raw sigmoid and validation cutoff 0.5455108880996704. Add review warnings to individual results, batch cards and exported CSVs. No change to Grad-CAM inputs. A warning asks the user to inspect the part and retake the photo. It never substitutes a new class. A clear screen cannot certify a part.

## Validation comparison

The original 5,992-view test benchmark stays locked at 82.04% accuracy and 0.8985 ROC-AUC. All figures below are separate diagnostics. Fractions run from 0 to 1, with defects positive. FPR counts false alarms among normal views.

| Case | n | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 800 | 0.8225 | 0.7500 | 0.8039 | 0.7760 | 0.9043 | 0.1660 |
| With warnings, all predictions | 800 | 0.8225 | 0.7500 | 0.8039 | 0.7760 | 0.9043 | 0.1660 |
| Unflagged subset only | 695 | 0.8662 | 0.7957 | 0.8605 | 0.8268 | 0.9253 | 0.1304 |
| Experimental Platt score at same numeric cutoff | 800 | 0.8187 | 0.8132 | 0.6830 | 0.7425 | 0.9043 | 0.0972 |

Warnings cover 105/800 images. Of these, 49 were errors and 56 were correct. Error rates were 46.7% with warnings and 13.4% without. Warnings missed 93 errors. The higher scores on 695 unflagged views describe selection at 86.9% coverage. No human corrections are assumed.

The input check flagged one validation view. The remaining 104 were within 0.10 of the threshold. This review band is a heuristic. The input check uses a 64-square RGB preview, checking upper and lower rows for unusual brightness or variation, plus image contrast, aspect ratio and resolution. The fit sample's top and bottom mean levels were 0–27 or 250.8–255. The checks can miss rotated, badly scaled or unrelated products on familiar backgrounds. They do not recognize object identity.

## Calibration

Using specimen SHA-256 parity and seed 138, sample 800 validation views for fitting and another 800 from different specimens for assessment. Both come from the historical validation pool used for CNN selection. This is a development comparison. Fit only a two-parameter sigmoid on frozen logits, sigmoid(0.72524 × logit − 0.43350). Brier loss improved from 0.1292 to 0.1237, log loss from 0.4212 to 0.3880 and ten-bin expected calibration error from 0.0763 to 0.0493. Applying the same numeric cutoff to transformed scores changes the effective decision boundary and lost 12.1 percentage points of recall. Keep this experimental. No calibration parameters are applied in the app.

## Controlled USB stress tests

80 validation views from the assessment side, 57 normal and 23 defective. These can overlap the 800 assessment views. Every comparison reuses identical labels. Results describe synthetic changes to the scene, with correlated views of some parts.

| Case | n | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 80 | 0.7625 | 0.5714 | 0.6957 | 0.6275 | 0.7864 | 0.2105 |
| Gray background | 80 | 0.4500 | 0.3220 | 0.8261 | 0.4634 | 0.6346 | 0.7018 |
| Gray then isolate | 80 | 0.7625 | 0.5714 | 0.6957 | 0.6275 | 0.7841 | 0.2105 |
| Isolate original | 80 | 0.7875 | 0.6071 | 0.7391 | 0.6667 | 0.7895 | 0.1930 |
| Wide canvas, stretch | 80 | 0.7125 | 0.5000 | 0.5217 | 0.5106 | 0.7384 | 0.2105 |
| Wide canvas, preserve ratio and pad | 80 | 0.7250 | 0.5200 | 0.5652 | 0.5417 | 0.6743 | 0.2105 |
| Smaller object | 80 | 0.7750 | 0.6667 | 0.4348 | 0.5263 | 0.6568 | 0.0877 |
| Smaller then normalize scale | 80 | 0.2875 | 0.2875 | 1.0000 | 0.4466 | 0.5759 | 1.0000 |
| Normalize original scale | 80 | 0.3250 | 0.2987 | 1.0000 | 0.4600 | 0.6484 | 0.9474 |
| Rotate 90 degrees | 80 | 0.7250 | 0.5294 | 0.3913 | 0.4500 | 0.6262 | 0.1404 |
| Rotate then align long axis | 80 | 0.5375 | 0.3478 | 0.6957 | 0.4638 | 0.5477 | 0.5263 |

- **Background** — change edge-connected near-white pixels to gray 160. Estimate foreground by excluding connected pixels within 22 levels per channel of the four-pixel rim median. Restore that background to white. False alarms fell from 40/57 to 12/57 on synthetic gray backgrounds. The same method on clean views improved only two net decisions. It can erase reflective material and conflicts with dark-background categories. Prefer a matched physical backdrop. Validate on genuine paired USB retakes before automatic substitution.
- **Geometry** — extend both sides by 64 white pixels. Centered padding slightly helped F1 over stretching while reducing ranking quality. Shrinking to 180 pixels changed recall substantially. Rescaling the isolated bounding box to fit 224 pixels on white flagged every small-object image as defective.
- **Orientation** — rotate tall estimated foregrounds another quarter turn. The long axis cannot distinguish opposite directions. Recall rose but false alarms rose sharply. Keep EXIF handling and request matched viewpoints.

## Independently labeled external photos

| Case | n | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zipper baseline and advisory | 32 | 0.6562 | 1.0000 | 0.4762 | 0.6452 | 0.8182 | 0.0000 |
| Zipper isolated | 32 | 0.6562 | 1.0000 | 0.4762 | 0.6452 | 0.8182 | 0.0000 |
| Zipper normalized scale | 32 | 0.5000 | 0.6316 | 0.5714 | 0.6000 | 0.5108 | 0.6364 |
| Zipper Platt experiment | 32 | 0.5312 | 1.0000 | 0.2857 | 0.4444 | 0.8182 | 0.0000 |
| Wood baseline and advisory | 20 | 0.5000 | 0.5000 | 1.0000 | 0.6667 | 0.5200 | 1.0000 |

All 32 zipper and 20 wood photos triggered capture warnings, leaving zero external images clear for unattended use. The raw classifier missed 11/21 zipper defects and flagged all 10 normal wood images. Wood is an unsupported category. On zippers the Brier loss increased from 0.2403 to 0.2746 with calibration. Zero zipper false positives among just 11 normals is weak evidence. No independently labeled external USB sample was available. The new zipper sample differs from the earlier 42 photos. Its 64.52% F1 cannot be interpreted as a gain over that sample.

Source: Bergmann et al., MVTec AD, CVPR 2019, [research mirror](https://huggingface.co/datasets/Voxel51/mvtec-ad/tree/30a183a3b96e3aef953f230784b123b719b09d97), CC BY-NC-SA 4.0. Sorted subtype sampling with Python seed 42 after excluding prior photo IDs, three per zipper defect type and two per wood defect type. Zipper border statistics were inspected during development. Wood was added after defining the checks. Neither constitutes a comprehensive novelty benchmark.
Both previously examined USB project photos also triggered framing and background warnings. Their physical condition is unknown, so they are excluded from accuracy metrics.

## Reproduction

Run `python -m scripts.robustness` with training dependencies and the private release bundle, image tree and manifest available. Optional private `private/diagnostics/fresh.json` and `wood.json` files contain arrays of [local filename, subtype, source URL] with images in that directory. The script runs offline and saves only private diagnostic intermediates. No datasets or trained weights accompany this report.
