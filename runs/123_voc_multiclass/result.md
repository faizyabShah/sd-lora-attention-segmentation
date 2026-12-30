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
