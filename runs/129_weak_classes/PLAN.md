# Run 129: weak classes (sheep, chair, tv, bus): diagnosis and gate fixes (exploratory; frozen before fresh 600–700, 2026-12-30)

## Diagnosis

Run 127 capture, images 100–400, gate + iSeg walk + bgc vs iSeg; and `xd.py` on images 0–700.

| Class | What goes wrong | Gate passes object / background | IoU: no gate → our gate → perfect gate |
|---|---|---:|---|
| sheep | spills into the background (84k false-positive pixels vs iSeg's 0.6k) | 0.67 / 0.31 | 74 → 77 → 81 (gate is not the main limit) |
| chair | spills into background and sofa; gate covers the whole furniture group (tables, sofa, floor) | 0.78 / 0.48 | 19 → 26 → **62** |
| tv | under-segmented (28% of pixels missed); gate has a hole on the dark screen | 0.64 / 0.30 | 52 → 56 → **80** |
| bus | under-segmented (14% → background, 10% → car) | 0.73 / 0.27 | 68 → 70 → **84** |

- **Reference photos:** every word has 20 positive photos and 480 negative photos, with nothing class-specific.
- **Why chair fails:** "chair-absent" COCO photos rarely contain tables or sofas, so the gate cannot learn chair ≠ table.

## Fixes on dev (VOC train 400–600, multi-class mIoU, bgc decoder)

| Fix | Overall | Change vs current gate |
|---|---:|---|
| current gate | 74.8 | — |
| **present-class negatives (pcn)** | **75.1** | sheep +5.5, chair +1.8, bus +4.3 |
| gate hole filling | 70.4 | tv +4, but −4.4 overall |
| dilation | 74.6 | |
| gain 8 | 73.5 | |
| 32-res gates (alone, averaged, geometric mean, pooled) | 54.9–70.8 | all hurt |

**pcn:** the positive profiles of the other present classes (from the true class list) are added to the class's negative centroids.

## Frozen comparison on fresh images 600–700

- **PRIMARY:** pcn bgc − base bgc, 21-class mIoU, image bootstrap (2,000 resamples). Passes if the 95% CI is above 0.
- **Secondary (descriptive):** per-class IoU for sheep, chair, tv and bus; Task 1.
