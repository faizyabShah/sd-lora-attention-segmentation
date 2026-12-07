# Run 91, stage 1: co-occurrence competition on PASCAL Context train (`PLAN.md`)

Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap (50). 8 items, 6 classes, 8 photos.

## 1. mIoU and Δ vs L [95%]

| Arm | mIoU | Δ vs L |
|---|---:|---|
| no gate | 0.510 | — |
| method (L) | 0.590 | — |
| C1 seed competition | 0.628 | +0.038 [-0.043, +0.100] |
| C2 walk competition | 0.344 | -0.246 [-0.339, -0.029] |
| C3 partner-photo negatives | 0.590 | +0.000 [+0.000, +0.000] |

**Selected: C1** (largest Δ). Rule: Δ ≥ +0.010 and lower bound > 0 → **FAILED**.

## 2. Descriptive: by class group

| Arm | VOC classes | run 44 object words |
|---|---|---|
| C1 | -0.032 [-0.054, -0.012] | +0.386 [+0.386, +0.386] |
| C2 | -0.292 [-0.393, -0.048] | -0.021 [-0.021, -0.021] |
| C3 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

## 3. Descriptive: per class, Δ vs L

| Class | items | competitors | C1 | C2 | C3 |
|---|---:|---|---:|---:|---:|
| bottle | 2 | table, person, computer | -0.051 | -0.117 | +0.000 |
| dining table | 2 | person, tv, chair | -0.012 | -0.061 | +0.000 |
| dog | 1 | person, table | -0.072 | -0.056 | +0.000 |
| door | 1 | person, table, window | +0.386 | -0.021 | +0.000 |
| horse | 1 | person, cow | -0.009 | -0.698 | +0.000 |
| potted plant | 1 | flower, table, vase | -0.013 | -0.526 | +0.000 |
