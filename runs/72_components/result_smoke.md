# Run 72: paper 2 component table (`PLAN.md`)

Class-macro mIoU at 0.55; paired image / photo bootstrap (50). One capture per item; every row of a column is from it. VOC-Sim: 2 items, 1 classes; COCO-Cap: 2 items, 1 classes; COCO, VOC classes: 2 items, 2 classes; VOC val: 2 items, 2 classes.

## 1. mIoU

| | VOC-Sim | COCO-Cap | COCO, VOC classes | VOC val |
|---|---:|---:|---:|---:|
| Cross-attention seed | 0.580 | 0.624 | 0.013 | 0.379 |
| + re-seeded walk | 0.871 | 0.786 | 0.026 | 0.914 |
| + per-module gate | 0.862 | 0.798 | 0.054 | 0.896 |
| + low-res. consensus | 0.866 | 0.761 | 0.148 | 0.894 |
| + edge-aware filter (method) | 0.892 | 0.795 | 0.144 | 0.895 |
| DenseCRF instead of filter | 0.930 | 0.874 | 0.135 | 0.835 |
| two self-attention steps | 0.867 | 0.816 | 0.121 | 0.889 |
| walk without re-seeding | 0.841 | 0.787 | 0.135 | 0.889 |
| two steps + edge-aware filter | 0.867 | 0.868 | 0.110 | 0.891 |

## 2. Differences [95%]

| | VOC-Sim | COCO-Cap | COCO, VOC classes | VOC val |
|---|---:|---:|---:|---:|
| re-seeded walk − seed (no gate) | +0.291 [+0.230, +0.325] | +0.162 [+0.113, +0.236] | +0.013 [+0.013, +0.013] | +0.535 [+0.439, +0.632] |
| per-module gate − no gate | -0.010 [-0.011, -0.006] | +0.012 [-0.002, +0.022] | +0.029 [+0.029, +0.029] | -0.018 [-0.028, -0.009] |
| consensus − per-module gate | +0.004 [-0.013, +0.013] | -0.037 [-0.057, -0.009] | +0.093 [+0.093, +0.093] | -0.002 [-0.032, +0.028] |
| filter − none | +0.026 [+0.023, +0.032] | +0.034 [+0.024, +0.049] | -0.003 [-0.003, -0.003] | +0.001 [-0.001, +0.003] |
| DenseCRF − filter | +0.039 [+0.003, +0.106] | +0.079 [+0.072, +0.083] | -0.009 [-0.009, -0.009] | -0.060 [-0.106, -0.014] |
| re-seeded walk − two steps | -0.001 [-0.081, +0.042] | -0.055 [-0.064, -0.041] | +0.027 [+0.027, +0.027] | +0.005 [+0.000, +0.009] |
| re-seeded walk − one walk | +0.025 [-0.063, +0.073] | -0.025 [-0.032, -0.015] | +0.013 [+0.013, +0.013] | +0.005 [+0.003, +0.008] |
| method − two steps + filter | +0.025 [-0.069, +0.074] | -0.073 [-0.088, -0.050] | +0.034 [+0.034, +0.034] | +0.004 [-0.001, +0.009] |
