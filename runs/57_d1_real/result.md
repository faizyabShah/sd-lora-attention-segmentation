# Run 57: run 54's D1 on the real benchmarks (`PREREG.md`)

Run 44's items, profiles and pass; V0 and D1 from the same pass. Class-macro mIoU at 0.55 (raw), 95% paired photo bootstrap (2000). PASCAL VOC (20): 1947 items (1409 photos), PASCAL Context (59): 22691 items (5104 photos), COCO-Object (80): 9816 items (4571 photos).

## 1. Primary: D1 − V0 (uL, raw 0.55)

| Column | V0 | D1 | Δ [95%] | small (< 5%) | not small | reading |
|---|---:|---:|---|---|---|---|
| PASCAL VOC (20) | 0.713 | 0.727 | +0.014 [+0.008, +0.021] | +0.074 [+0.057, +0.089] | +0.005 [-0.001, +0.011] | **helps** |
| PASCAL Context (59) | 0.447 | 0.460 | +0.013 [+0.011, +0.016] | +0.032 [+0.029, +0.037] | +0.007 [+0.004, +0.009] | **helps** |
| COCO-Object (80) | 0.486 | 0.520 | +0.034 [+0.028, +0.040] | +0.051 [+0.045, +0.058] | +0.021 [+0.011, +0.027] | **helps** |

**Decision (PREREG 4): TRANSFERS** (3 of 3 columns help, 0 hurt).

## 2. Secondary and descriptive

| Contrast | PASCAL VOC (20) | PASCAL Context (59) | COCO-Object (80) |
|---|---|---|---|
| D1 − V0, + DenseCRF (uL) | +0.012 [+0.005, +0.019] | +0.012 [+0.010, +0.015] | +0.031 [+0.025, +0.037] |
| D1 − V0, no gate | -0.010 [-0.019, -0.001] | +0.005 [+0.002, +0.007] | +0.031 [+0.025, +0.036] |
| gate with D1 (uL − u-) | +0.110 [+0.097, +0.124] | +0.099 [+0.085, +0.104] | +0.044 [+0.036, +0.052] |
| D1 − NERVE | -0.022 [-0.038, -0.005] | -0.041 [-0.050, -0.024] | +0.018 [+0.005, +0.037] |
| D1 − iSeg | +0.022 [+0.002, +0.042] | +0.059 [+0.051, +0.071] | +0.044 [+0.032, +0.062] |
| V0 here − V0 in run 44 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

## 3. mIoU

| Map | PASCAL VOC (20) | PASCAL Context (59) | COCO-Object (80) |
|---|---:|---:|---:|
| uL|V0|raw | 0.713 | 0.447 | 0.486 |
| uL|D1|raw | 0.727 | 0.460 | 0.520 |
| uL|V0|crf | 0.702 | 0.437 | 0.482 |
| uL|D1|crf | 0.714 | 0.449 | 0.513 |
| u-|V0|raw | 0.627 | 0.357 | 0.445 |
| u-|D1|raw | 0.617 | 0.361 | 0.476 |
| uL|seed|raw | 0.433 | 0.270 | 0.374 |
| r44:nerve|own | 0.750 | 0.501 | 0.502 |
| r44:iseg|own | 0.705 | 0.401 | 0.476 |

## 4. Subsets (descriptive): D1 − V0 (uL, raw)

- Context, 20 VOC classes (7925 items): +0.002 [-0.001, +0.005]
- Context, other 39 (14766 items): +0.019 [+0.016, +0.023]
- COCO-Object, 20 VOC classes (5414 items): +0.020 [+0.016, +0.025]
- COCO-Object, other 60 (4402 items): +0.038 [+0.031, +0.046]
