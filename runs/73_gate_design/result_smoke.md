# Run 73: paper 2 gate-design table (`PLAN.md`)

Class-macro mIoU at 0.55 after the method's propagation (walk + two re-seeding rounds) and edge-aware filter; paired photo bootstrap (50); one capture per item. VOC val: 2 items; COCO, VOC classes: 2 items.

## 1. mIoU (method read-out: R2 + filter)

| Factor | Setting | VOC val | COCO, VOC classes |
|---|---|---:|---:|
| Negative type | none (object profile only) | 0.890 | 0.115 |
| Negative type | context of reference photos | 0.907 | 0.028 |
| Negative type | false activations (ours) | 0.895 | 0.144 |
| Centroids | 1 | 0.876 | 0.127 |
| Centroids | 2 | 0.880 | 0.129 |
| Centroids | 4 (ours) | 0.895 | 0.144 |
| Modules | each module separately | 0.886 | 0.053 |
| Modules | consensus, all modules | 0.896 | 0.134 |
| Modules | consensus, 64x64 only | 0.900 | 0.047 |
| Modules | consensus, below 64x64 (ours) | 0.895 | 0.144 |
| Combination | mean (ours) | 0.895 | 0.144 |
| Combination | median | 0.916 | 0.145 |
| Combination | trimmed mean | 0.902 | 0.144 |
| Reference | no gate | 0.919 | 0.028 |

## 2. Setting − ours [95%] (R2 + filter)

| Factor | Setting | VOC val | COCO, VOC classes |
|---|---|---|---|
| Negative type | none (object profile only) | -0.005 [-0.007, -0.004] | -0.029 [-0.029, -0.029] |
| Negative type | context of reference photos | +0.012 [+0.009, +0.015] | -0.116 [-0.116, -0.116] |
| Centroids | 1 | -0.019 [-0.033, -0.006] | -0.017 [-0.017, -0.017] |
| Centroids | 2 | -0.015 [-0.029, -0.001] | -0.015 [-0.015, -0.015] |
| Modules | each module separately | -0.009 [-0.033, +0.014] | -0.091 [-0.091, -0.091] |
| Modules | consensus, all modules | +0.000 [-0.001, +0.002] | -0.010 [-0.010, -0.010] |
| Modules | consensus, 64x64 only | +0.005 [-0.007, +0.018] | -0.097 [-0.097, -0.097] |
| Combination | median | +0.021 [-0.004, +0.045] | +0.001 [+0.001, +0.001] |
| Combination | trimmed mean | +0.007 [-0.002, +0.017] | +0.000 [+0.000, +0.000] |
| Reference | no gate | +0.024 [+0.015, +0.033] | -0.116 [-0.116, -0.116] |

## 3. Same contrasts without the filter (R2 raw)

| Factor | Setting | VOC val | COCO, VOC classes |
|---|---|---|---|
| Negative type | none (object profile only) | -0.003 [-0.006, -0.000] | -0.034 [-0.034, -0.034] |
| Negative type | context of reference photos | +0.007 [-0.000, +0.014] | -0.122 [-0.122, -0.122] |
| Centroids | 1 | -0.016 [-0.029, -0.002] | -0.017 [-0.017, -0.017] |
| Centroids | 2 | -0.013 [-0.026, -0.000] | -0.018 [-0.018, -0.018] |
| Modules | each module separately | +0.002 [-0.028, +0.032] | -0.093 [-0.093, -0.093] |
| Modules | consensus, all modules | +0.002 [-0.001, +0.004] | -0.013 [-0.013, -0.013] |
| Modules | consensus, 64x64 only | +0.006 [-0.015, +0.027] | -0.099 [-0.099, -0.099] |
| Combination | median | +0.017 [-0.005, +0.039] | -0.000 [-0.000, -0.000] |
| Combination | trimmed mean | +0.003 [-0.003, +0.008] | -0.001 [-0.001, -0.001] |
| Reference | no gate | +0.020 [-0.000, +0.041] | -0.122 [-0.122, -0.122] |
