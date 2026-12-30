# Run 123 (exploratory, development): standard multi-class segmentation vs the paper task on 100 VOC train images

- **Images:** 100 random PASCAL VOC 2012 segmentation train images (seed 2026), a development split. Ground truth is used for scoring only.
- **Maps:** NEGATE (run 118 method, run 117 reference photos) for all 20 classes on every image, gated and ungated.
- **Task 1 (paper):** items are (image, class) pairs with the class covering ≥ 1% of the image; binary mask at 0.55; class-macro mIoU.
- **Task 2 (standard):** one label map per image (background + 20 classes), 21-class dataset mIoU with void excluded. Pixels go to the argmax of the kept classes' maps where the maximum is ≥ 0.55, otherwise background.

| | Task 1 (class given) | Task 2: every class kept | Task 2: true class list (upper bound) |
|---|---:|---:|---:|
| NEGATE | 77.9 | 2.7 | 72.8 |
| No gate | 68.1 | 5.9 | 61.5 |

**Label-free presence checks for Task 2 (NEGATE maps):**

| Classes kept | mIoU | Background IoU |
|---|---:|---:|
| every class | 2.7 | 17.8 |
| gate retention (gated / ungated attention mass), best of sweep | 28.7 (absolute 0.5) / 37.4 (relative 0.8) | 79.5 / 76.3 |
| gated peak, relative, best of sweep | 33.8 (0.8) | 82.4 |
| joint profile competition (class wins on ≥ τ of its mask) | 45.5 (τ 0.7) | 73.3 |
| CLIP ViT-L/14 check (mean-fill crop and in-mask patches, softmax over 20 names) | 60.9 (τ 0.9) | 84.3 |
| **CLIP ≥ 0.7 AND joint ≥ 0.5** | **63.7** | 84.3 |
| CLIP OR joint | ≤ 51.6 | 73.8 |

Thresholds were swept on these same 100 images (in-sample), so the best rows are optimistic.

**Notes:**
- Smallest-on-top assignment was never better than argmax.
- Gate-based presence signals are weak, although the gate suppresses false activations within an image.
- Without a presence step the method is unusable for standard multi-class segmentation. With the true class list it loses only 5 points against Task 1.

## Run 123b: our maps × iSeg (plan `PLAN_123b.md`, frozen on dev before scoring 100 fresh VOC train images)

| Setting (standard 21-class mIoU) | Dev (100, in-sample) | Confirmation (100 fresh) |
|---|---:|---:|
| iSeg as released (TagCLIP labels) | 72.0 | 69.9 |
| ours + CLIP&joint check | 63.7 | 69.8 |
| fused maps + TagCLIP | 74.9 | 71.9 |
| **fused maps + 2-of-3 presence vote (frozen rule)** | **77.3** | **73.3** |
| ceiling: ours, true class list | 72.8 | 79.9 |
| ceiling: iSeg, true class list | 75.0 | 79.8 |
| ceiling: fused, true class list | 81.9 | 81.6 |

- **Primary passed:** fused + vote2 − iSeg released = **+3.4 [+0.3, +7.6]** (image bootstrap, 2,000 resamples).
- **Secondary:**
  - fused + TagCLIP − iSeg = +2.0 [+1.2, +3.2];
  - fused + vote2 − ours with our check = +3.4 [−1.8, +10.2].
- **Paper task on the confirmation images:** ours 81.3; iSeg 67.2, taking its label map's pixels for each present class.
- The remaining loss is presence: 73.3 against the 81.6 ceiling.
