# InspectIQ model card

**Intended use** · Assist a human inspecting a single view of a product represented in training. The selected 5-block model covers audiojack, bottle cap, button battery, end cap, eraser, PCB, plastic nut, switch, USB and zipper. Its held-out defect recall was 78.48% at a threshold of 0.54551. See the [verification report](../reports/verification.md) for category results. A negative result only describes this view. The classifier provides neither a defect type nor pixel-level ground truth.

## Data contract

Use only Real-IAD 256 and the base multi-view JSON protocol. Inspect original train/test counts first. An anomaly-detection training set may contain only normals, so pool labeled views and create a custom supervised split. Exclude unresolved annotations. OK denotes a normal view even under NG. Other resolved defect codes require a nonempty annotated mask. A referenced empty mask must agree with OK. Missing images and conflicting masks are logged. Only RGB pixels enter the CNN.

Specimens use category, acquisition path beginning with OK or NG, and S-number folder. C1–C5 identify views. Duplicate view keys are rejected. The audit assumes each such folder represents one part. Confirm this with the release before trusting estimates. Exact decoded RGB SHA-256 matches and near duplicates (256-bit horizontal difference hash within three bits) are discarded globally before selection. This heuristic can remove similar good parts or miss transformed duplicates. Inspect exclusions and matching examples privately.

Seed 42 shuffles whole groups. A subset-sum search selects the nearest feasible total from 30,000 to 50,000. The default target is 40,000. Within category, group size and positive count strata, allocate about 70/15/15 (28,000/6,000/6,000 at target). Rounding affects rare strata. Both classes are required in each partition. Specimens, paths and hashes cannot overlap. The manifest hash identifies the selected views. These are custom supervised estimates, ineligible for the official benchmark.

## Training and decision

Resize RGB to 256 square and divide by 255. Mild brightness variation applies only in training. Tiny marks can disappear at this resolution. Each block applies a padded 3×3 convolution, batch normalization, ReLU and stride-two max pooling. Compare prefixes of 32, 64, 128, 192, 256 channels. Global average pooling, dropout 0.3 and a linear layer produce one logit. All weights start randomly.

Train with AdamW at 0.001, batch 32, weighted BCE (negative/positive training count), CUDA AMP where available, plateau scheduling and a 30-epoch ceiling. Stop after five epochs without validation average precision improvement. For each best checkpoint sweep validation scores to maximize defect F1, preferring recall on ties. Choose by F1, recall and smaller parameter count. Lock the model and cutoff before test prediction. Reuse cached predictions for repeated reports.

Inspect the private precision-recall curve and false negatives with a domain expert. A lower cutoff usually catches more defective views but sends more normal views for reinspection. Never revise the cutoff using the test results. The sigmoid is uncalibrated. Warmer Grad-CAM regions are positive influences estimated from final pre-pool activations and average logit gradients. A flat map is unavailable. Background cues and coarse localization can mislead. No evidence supports new products, cameras or production deployment.
