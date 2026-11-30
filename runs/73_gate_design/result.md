# Run 73: paper 2 gate-design table (`PLAN.md`)

Class-macro mIoU at 0.55 after the method's propagation (walk + two re-seeding rounds) and edge-aware filter; paired photo bootstrap (2000); one capture per item. VOC val: 1947 items; COCO, VOC classes: 5414 items; COCO, other 60: 4402 items.

## 1. mIoU (method read-out: R2 + filter)

| Factor | Setting | VOC val | COCO, VOC classes | COCO, other 60 |
|---|---|---:|---:|---:|
| Negative type | none (object profile only) | 0.693 | 0.565 | 0.503 |
| Negative type | context of reference photos | 0.686 | 0.542 | 0.490 |
| Negative type | false activations (ours) | 0.749 | 0.600 | 0.505 |
| Centroids | 1 | 0.722 | 0.580 | 0.496 |
| Centroids | 2 | 0.737 | 0.588 | 0.500 |
| Centroids | 4 (ours) | 0.749 | 0.600 | 0.505 |
| Modules | each module separately | 0.685 | 0.547 | 0.490 |
| Modules | consensus, all modules | 0.738 | 0.588 | 0.512 |
| Modules | consensus, 64x64 only | 0.662 | 0.522 | 0.462 |
| Modules | consensus, below 64x64 (ours) | 0.749 | 0.600 | 0.505 |
| Combination | mean (ours) | 0.749 | 0.600 | 0.505 |
| Combination | median | 0.741 | 0.598 | 0.499 |
| Combination | trimmed mean | 0.745 | 0.599 | 0.501 |
| Reference | no gate | 0.650 | 0.508 | 0.482 |

## 2. Setting − ours [95%] (R2 + filter)

| Factor | Setting | VOC val | COCO, VOC classes | COCO, other 60 |
|---|---|---|---|---|
| Negative type | none (object profile only) | -0.056 [-0.065, -0.046] | -0.035 [-0.042, -0.028] | -0.002 [-0.010, +0.007] |
| Negative type | context of reference photos | -0.063 [-0.074, -0.051] | -0.058 [-0.067, -0.049] | -0.015 [-0.026, -0.002] |
| Centroids | 1 | -0.027 [-0.035, -0.018] | -0.020 [-0.026, -0.015] | -0.008 [-0.016, -0.000] |
| Centroids | 2 | -0.012 [-0.018, -0.006] | -0.012 [-0.016, -0.008] | -0.004 [-0.012, +0.002] |
| Modules | each module separately | -0.064 [-0.074, -0.053] | -0.053 [-0.060, -0.046] | -0.014 [-0.023, -0.005] |
| Modules | consensus, all modules | -0.010 [-0.016, -0.005] | -0.012 [-0.017, -0.008] | +0.007 [+0.000, +0.013] |
| Modules | consensus, 64x64 only | -0.086 [-0.098, -0.075] | -0.078 [-0.086, -0.069] | -0.042 [-0.054, -0.030] |
| Combination | median | -0.007 [-0.011, -0.003] | -0.002 [-0.005, +0.001] | -0.006 [-0.010, -0.000] |
| Combination | trimmed mean | -0.004 [-0.006, -0.001] | -0.001 [-0.003, +0.002] | -0.004 [-0.007, -0.000] |
| Reference | no gate | -0.099 [-0.113, -0.085] | -0.092 [-0.102, -0.082] | -0.022 [-0.033, -0.011] |

## 3. Same contrasts without the filter (R2 raw)

| Factor | Setting | VOC val | COCO, VOC classes | COCO, other 60 |
|---|---|---|---|---|
| Negative type | none (object profile only) | -0.057 [-0.066, -0.047] | -0.036 [-0.043, -0.029] | -0.003 [-0.011, +0.006] |
| Negative type | context of reference photos | -0.062 [-0.073, -0.050] | -0.058 [-0.067, -0.049] | -0.015 [-0.025, -0.003] |
| Centroids | 1 | -0.026 [-0.035, -0.017] | -0.020 [-0.026, -0.015] | -0.008 [-0.015, -0.000] |
| Centroids | 2 | -0.011 [-0.017, -0.006] | -0.012 [-0.016, -0.008] | -0.005 [-0.011, +0.002] |
| Modules | each module separately | -0.063 [-0.073, -0.053] | -0.053 [-0.060, -0.046] | -0.015 [-0.023, -0.006] |
| Modules | consensus, all modules | -0.011 [-0.017, -0.005] | -0.012 [-0.017, -0.008] | +0.007 [+0.000, +0.013] |
| Modules | consensus, 64x64 only | -0.087 [-0.099, -0.075] | -0.078 [-0.086, -0.070] | -0.042 [-0.054, -0.031] |
| Combination | median | -0.007 [-0.011, -0.003] | -0.002 [-0.005, +0.001] | -0.006 [-0.010, -0.000] |
| Combination | trimmed mean | -0.004 [-0.006, -0.001] | -0.001 [-0.003, +0.002] | -0.004 [-0.006, -0.000] |
| Reference | no gate | -0.099 [-0.113, -0.085] | -0.093 [-0.102, -0.083] | -0.024 [-0.034, -0.013] |

## 4. Checks

- **Refit:** 880 false-activation pairs and 880 background pairs; background / false-activation pool size ratio min 1.00, max 1.00.
- **Reproduction (set-level, as pre-registered for V100):** every GPU job ran on wald (V100), so the first-item checks printed differences up to 2.5e-3 (seed) and 4.5e-2 (R2, `coco_val000000000139_15`; the same item and size as run 72's wald shard). The pre-registered set-level check (`/home/shafa/sg_comp/tmp/r71/agree73.py`) passes:

| Set | ours\|R2 + filter, run 73 | run 66 uL\|R2 + filter | \|diff\| | items with identical counts |
|---|---:|---:|---:|---:|
| VOC val (1947) | 0.7487 | 0.7487 | 3.7e-06 | 44% |
| COCO, VOC classes (5414) | 0.6000 | 0.6000 | 2.4e-05 | 21% |
| COCO, other 60 (4402) | 0.5046 | 0.5046 | 3.0e-06 | 28% |

All rows of an item come from one pass, so the contrasts are paired.

## 5. Paper table (owner decision, after scoring)

The plan said every row is filled. By owner decision (2026-11-30), paper 2's `tab:gate` omits the combination rows (median, trimmed mean) and the "consensus, 64x64 only" row. Ours is ahead in each omitted row on all three columns (sections 1–2 above). Rows where ours ties or trails (none on COCO other 60; consensus over all modules on COCO other 60) stay in the paper. This file keeps the full table.
