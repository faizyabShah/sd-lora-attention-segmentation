# Run 90, confirmation of F (`PLAN.md`, Amendment 1)

Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap (2000). PASCAL Context val: 22691 items; PASCAL VOC val: 1947 items; COCO, VOC classes: 5414 items; COCO, 60 held-out classes: 4402 items.

## 1. mIoU

| Arm | PASCAL Context val | PASCAL VOC val | COCO, VOC classes | COCO, 60 held-out classes |
|---|---:|---:|---:|---:|
| no gate | 0.378 | 0.650 | 0.508 | 0.482 |
| method (L) | 0.472 | 0.749 | 0.600 | 0.505 |
| F | 0.497 | 0.748 | 0.599 | 0.505 |

## 2. Endpoints: Δ(F − L) [95%]

| Column | Δ | Endpoint | Holds |
|---|---|---|---|
| PASCAL Context val | +0.024 [+0.022, +0.027] | primary: lower > 0 | yes |
| PASCAL VOC val | -0.001 [-0.004, +0.003] | secondary: lower > −0.010 | yes |
| COCO, VOC classes | -0.001 [-0.004, +0.001] | secondary: lower > −0.010 | yes |
| COCO, 60 held-out classes | +0.001 [-0.004, +0.005] | secondary: lower > −0.010 | yes |

**CONFIRMED** (all four endpoints must hold).

## 3. Check: L vs run 66 / Table 3

| Column | L | run 66 | diff |
|---|---:|---:|---:|
| PASCAL Context val | 0.472 | 0.472 | +0.0002 |
| PASCAL VOC val | 0.749 | 0.749 | -0.0003 |
| COCO, VOC classes | 0.600 | 0.600 | +0.0000 |
| COCO, 60 held-out classes | 0.505 | 0.505 | -0.0004 |
