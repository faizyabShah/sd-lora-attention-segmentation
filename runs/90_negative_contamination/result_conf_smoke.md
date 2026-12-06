# Run 90, confirmation of F (`PLAN.md`, Amendment 1)

Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap (50). PASCAL Context val: 2 items; PASCAL VOC val: 2 items; COCO, VOC classes: 2 items.

## 1. mIoU

| Arm | PASCAL Context val | PASCAL VOC val | COCO, VOC classes |
|---|---:|---:|---:|
| no gate | 0.248 | 0.919 | 0.028 |
| method (L) | 0.093 | 0.895 | 0.144 |
| F | 0.265 | 0.907 | 0.153 |

## 2. Endpoints: Δ(F − L) [95%]

| Column | Δ | Endpoint | Holds |
|---|---|---|---|
| PASCAL Context val | +0.172 [+0.172, +0.172] | primary: lower > 0 | yes |
| PASCAL VOC val | +0.012 [+0.000, +0.023] | secondary: lower > −0.010 | yes |
| COCO, VOC classes | +0.009 [+0.009, +0.009] | secondary: lower > −0.010 | yes |

**FAILED** (all four endpoints must hold).

## 3. Check: L vs run 66 / Table 3

| Column | L | run 66 | diff |
|---|---:|---:|---:|
| PASCAL Context val | 0.093 | 0.472 | -0.3790 |
| PASCAL VOC val | 0.895 | 0.749 | +0.1461 |
| COCO, VOC classes | 0.144 | 0.600 | -0.4559 |
