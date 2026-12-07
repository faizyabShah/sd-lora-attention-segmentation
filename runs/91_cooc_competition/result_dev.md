# Run 91, stage 1: co-occurrence competition on PASCAL Context train (`PLAN.md`)

Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap (2000). 9439 items, 30 classes, 4867 photos.

## 1. mIoU and Δ vs L [95%]

| Arm | mIoU | Δ vs L |
|---|---:|---|
| no gate | 0.468 | — |
| method (L) | 0.550 | — |
| C1 seed competition | 0.536 | -0.014 [-0.020, -0.009] |
| C2 walk competition | 0.394 | -0.156 [-0.164, -0.148] |
| C3 partner-photo negatives | 0.543 | -0.007 [-0.011, -0.003] |

**Selected: C3** (largest Δ). Rule: Δ ≥ +0.010 and lower bound > 0 → **FAILED**.

## 2. Descriptive: by class group

| Arm | VOC classes | run 44 object words |
|---|---|---|
| C1 | -0.026 [-0.030, -0.022] | +0.010 [-0.004, +0.023] |
| C2 | -0.186 [-0.194, -0.179] | -0.095 [-0.114, -0.076] |
| C3 | -0.005 [-0.008, -0.002] | -0.010 [-0.023, +0.001] |

## 3. Descriptive: per class, Δ vs L

| Class | items | competitors | C1 | C2 | C3 |
|---|---:|---|---:|---:|---:|
| aeroplane | 272 | person, suitcase | -0.008 | -0.141 | -0.001 |
| bag | 95 | person, suitcase, table | -0.008 | -0.102 | +0.030 |
| bicycle | 222 | person, motorbike, car | +0.016 | -0.165 | +0.015 |
| bird | 295 |  | +0.000 | +0.000 | +0.000 |
| boat | 203 | person | -0.064 | -0.106 | +0.007 |
| bottle | 226 | table, person, computer | -0.045 | -0.102 | -0.007 |
| bus | 191 | person, car | -0.082 | -0.526 | -0.008 |
| cabinet | 242 | sink, oven, light | +0.029 | -0.082 | -0.034 |
| car | 511 | person, train | -0.041 | -0.161 | +0.001 |
| cat | 500 | bed, computer, orange | -0.069 | -0.081 | -0.018 |
| chair | 608 | person, table, bed | +0.031 | -0.101 | +0.022 |
| computer | 52 | table, person, tv | -0.018 | -0.103 | -0.011 |
| cow | 122 | person, dog | -0.089 | -0.588 | -0.011 |
| dining table | 726 | person, tv, chair | +0.028 | +0.017 | +0.008 |
| dog | 568 | person, table | -0.030 | -0.069 | +0.010 |
| door | 225 | person, table, window | +0.016 | -0.101 | -0.003 |
| flower | 76 | vase, table, potted plant | +0.013 | -0.394 | +0.006 |
| horse | 207 | person, cow | -0.012 | -0.136 | +0.003 |
| light | 161 | car, sign, person | +0.016 | +0.017 | -0.001 |
| motorbike | 219 | person, bicycle, car | -0.028 | -0.529 | +0.006 |
| person | 1650 |  | +0.000 | +0.000 | +0.000 |
| plate | 116 | table, person, broccoli | -0.006 | -0.129 | -0.019 |
| potted plant | 238 | flower, table, vase | -0.010 | -0.280 | -0.105 |
| sheep | 147 | person | -0.033 | -0.014 | +0.001 |
| shelves | 224 | table, book, chair | +0.010 | -0.008 | -0.045 |
| sign | 112 | person, car | +0.055 | -0.023 | -0.029 |
| sofa | 400 | table, person, cat | +0.005 | -0.217 | +0.003 |
| train | 227 | car, person, clock | -0.062 | -0.282 | -0.013 |
| tv | 250 | computer, table, person | -0.031 | -0.247 | -0.017 |
| window | 354 | table, person, sink | -0.005 | -0.027 | +0.002 |
