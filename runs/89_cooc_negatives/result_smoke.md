# Run 89, stage 2: confirmation (`PLAN.md`)

Selected arm **P3** (stage 1). Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap (50). PASCAL VOC val: 2 items; COCO, VOC classes: 2 items.

## 1. mIoU

| Arm | PASCAL VOC val | COCO, VOC classes |
|---|---:|---:|
| no gate | 0.919 | 0.028 |
| method (L) | 0.895 | 0.144 |
| P3 | 0.882 | 0.136 |

## 2. Endpoints: Δ(X − L) [95%]

| Column | Δ | Endpoint | Holds |
|---|---|---|---|
| PASCAL VOC val | -0.013 [-0.013, -0.013] | secondary: lower > −0.010 | no |
| COCO, VOC classes | -0.008 [-0.008, -0.008] | secondary: lower > −0.010 | yes |

**FAILED** (all three endpoints must hold).

## 3. Check: L vs run 66 / Table 3 (0.749 / 0.600 / 0.505)

| Column | L |
|---|---:|
| PASCAL VOC val | 0.895 |
| COCO, VOC classes | 0.144 |
