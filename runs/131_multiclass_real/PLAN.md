# Run 131: best multi-class system vs iSeg on the real sets, true class list (fixed before scoring, 2026-12-30)

## System

Single-word prompt; NEGATE gate (run 118: head MK4, 8+up16 consensus); iSeg's entropy walk (8 iterations, ent 0.015).
Background class = iSeg walk of (1 − max over listed classes of the gate). Mean of walked maps over **K = 8 noise draws**
(K = 1 and 4 saved too). Decoder **bgc**: each pixel goes to the argmax over [background, classes].

## Class list

Both methods get each image's **primary** class list (classes present on ≥ 1% of the image). This is the same list iSeg's
existing `_given` runs used (iSeg as released, SD 2.1). No ground truth is used except to give this list and to score.

## Sets

| Set | Images | Classes |
|---|---:|---|
| VOC val | 1,409 | 20 + background |
| Pascal Context | 5,104 | 59 + background |
| COCO val2017 | 4,571 | 80 + background |

These are the paper's real sets.

## Metric

- Standard dataset-level mIoU over all classes + background, void / ignore excluded.
- Context is also reported over the 59 classes without background.
- Classes present but under 1% are in neither list: both methods miss them equally.

## Tests

- **PRIMARY:** per set, ours (K = 8, bgc) − iSeg (`_given`). Image bootstrap, 2,000 resamples, 95% CI.
  - Pass on a set: CI above 0.
  - Overall pass: VOC **and** at least one of Context / COCO pass.
- **Secondary (descriptive):**
  - ours K = 1 and K = 4;
  - ours with iSeg's background rule;
  - Task 1 (paper task) for both.

## Development history

Every choice was made on VOC **train** images, never on these val sets: iSeg walk (run 124), background class (runs 125–128), 8 noise draws (run 130, at the owner's request). Some of those choices were in-sample.
