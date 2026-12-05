# Run 86: NEGATE with OVAM's optimized token (`PLAN.md`)

Class-macro mIoU at 0.55 after R2, raw and with the edge-aware filter; paired image bootstrap (2000); one regeneration per image, word and token columns from the same generation. VOC-Sim: 490 images; COCO-Cap: 707 images; COCO-Cap, word in prompt: 465 images; COCO-Cap, word not in prompt: 242 images.

## 1. mIoU

| Query | Gate | Read-out | VOC-Sim | COCO-Cap | COCO-Cap, word in prompt | COCO-Cap, word not in prompt |
|---|---|---|---:|---:|---:|---:|
| class word | no | R2 + filter (method) | 0.779 | 0.678 | 0.700 | 0.630 |
| class word | no | R2 raw | 0.769 | 0.672 | 0.692 | 0.625 |
| class word | yes | R2 + filter (method) | 0.813 | 0.744 | 0.758 | 0.718 |
| class word | yes | R2 raw | 0.802 | 0.737 | 0.751 | 0.712 |
| OVAM token | no | R2 + filter (method) | 0.854 | 0.700 | 0.708 | 0.695 |
| OVAM token | no | R2 raw | 0.844 | 0.694 | 0.701 | 0.691 |
| OVAM token | yes | R2 + filter (method) | 0.849 | 0.757 | 0.778 | 0.724 |
| OVAM token | yes | R2 raw | 0.839 | 0.750 | 0.771 | 0.719 |

## 2. Differences [95%] (R2 + filter)

| Contrast | VOC-Sim | COCO-Cap | COCO-Cap, word in prompt | COCO-Cap, word not in prompt |
|---|---|---|---|---|
| token − word, both gated (NEGATE with the token − NEGATE) | +0.037 [+0.026, +0.047] | +0.013 [-0.001, +0.026] | +0.020 [+0.001, +0.038] | +0.006 [-0.023, +0.038] |
| token − word, no gate | +0.075 [+0.060, +0.089] | +0.022 [+0.004, +0.041] | +0.009 [-0.015, +0.031] | +0.065 [+0.017, +0.110] |
| gate gain with the token (tL − t-) | -0.004 [-0.012, +0.003] | +0.057 [+0.042, +0.070] | +0.070 [+0.053, +0.086] | +0.029 [+0.007, +0.050] |
| gate gain with the word (uL − u-) | +0.034 [+0.022, +0.047] | +0.066 [+0.047, +0.083] | +0.059 [+0.035, +0.083] | +0.088 [+0.058, +0.111] |
