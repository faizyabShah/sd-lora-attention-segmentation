# Run 53: run 52's walk with restart on the real benchmarks (`PREREG.md`)

Run 44's items, profiles and pass; V0 and RWR from the same pass. Class-macro mIoU at 0.55 (raw), 95% paired photo bootstrap (2000). PASCAL VOC (20): 1947 items (1409 photos), PASCAL Context (59): 22691 items (5104 photos), COCO-Object (80): 9816 items (4571 photos).

## 1. Primary: RWR − V0 (uL, raw 0.55)

| Column | V0 | RWR | Δ [95%] | small (< 5%) | not small | reading |
|---|---:|---:|---|---|---|---|
| PASCAL VOC (20) | 0.713 | 0.713 | -0.000 [-0.007, +0.006] | +0.029 [+0.015, +0.043] | -0.009 [-0.016, -0.002] | not resolved |
| PASCAL Context (59) | 0.447 | 0.449 | +0.002 [-0.000, +0.006] | +0.017 [+0.014, +0.023] | -0.006 [-0.008, -0.003] | not resolved |
| COCO-Object (80) | 0.486 | 0.504 | +0.017 [+0.012, +0.022] | +0.028 [+0.023, +0.034] | +0.003 [-0.007, +0.008] | **helps** |

**Decision (PREREG 4): does not transfer** (1 of 3 columns help, 0 hurt).

## 2. Secondary and descriptive

| Contrast | PASCAL VOC (20) | PASCAL Context (59) | COCO-Object (80) |
|---|---|---|---|
| RWR − V0, + DenseCRF (uL) | -0.002 [-0.009, +0.005] | +0.001 [-0.001, +0.005] | +0.015 [+0.008, +0.020] |
| RWR − V0, no gate | -0.023 [-0.032, -0.015] | -0.002 [-0.005, +0.000] | +0.013 [+0.008, +0.018] |
| gate with RWR (uL − u-) | +0.109 [+0.096, +0.122] | +0.095 [+0.082, +0.099] | +0.045 [+0.037, +0.052] |
| RWR − NERVE | -0.037 [-0.052, -0.020] | -0.052 [-0.062, -0.034] | +0.001 [-0.011, +0.020] |
| RWR − iSeg | +0.007 [-0.013, +0.029] | +0.048 [+0.039, +0.061] | +0.027 [+0.015, +0.045] |
| V0 here − V0 in run 44 | -0.000 [-0.000, -0.000] | -0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] |

## 3. mIoU

| Map | PASCAL VOC (20) | PASCAL Context (59) | COCO-Object (80) |
|---|---:|---:|---:|
| uL|V0|raw | 0.713 | 0.447 | 0.486 |
| uL|RWR|raw | 0.713 | 0.449 | 0.504 |
| uL|V0|crf | 0.702 | 0.437 | 0.482 |
| uL|RWR|crf | 0.700 | 0.438 | 0.496 |
| u-|V0|raw | 0.627 | 0.357 | 0.445 |
| u-|RWR|raw | 0.604 | 0.354 | 0.458 |
| uL|seed|raw | 0.433 | 0.270 | 0.374 |
| r44:nerve|own | 0.750 | 0.501 | 0.502 |
| r44:iseg|own | 0.705 | 0.401 | 0.476 |

## 4. Subsets (descriptive): RWR − V0 (uL, raw)

- Context, 20 VOC classes (7925 items): -0.009 [-0.013, -0.006]
- Context, other 39 (14766 items): +0.008 [+0.005, +0.014]
- COCO-Object, 20 VOC classes (5414 items): +0.008 [+0.002, +0.014]
- COCO-Object, other 60 (4402 items): +0.020 [+0.013, +0.027]
