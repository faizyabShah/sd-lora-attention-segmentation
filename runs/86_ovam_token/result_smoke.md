# Run 86: NEGATE with OVAM's optimized token (`PLAN.md`)

Class-macro mIoU at 0.55 after R2, raw and with the edge-aware filter; paired image bootstrap (50); one regeneration per image, word and token columns from the same generation. VOC-Sim: 2 images; COCO-Cap: 2 images; COCO-Cap, word not in prompt: 2 images.

## 1. mIoU

| Query | Gate | Read-out | VOC-Sim | COCO-Cap | COCO-Cap, word not in prompt |
|---|---|---|---:|---:|---:|
| class word | no | R2 + filter (method) | 0.897 | 0.803 | 0.803 |
| class word | no | R2 raw | 0.871 | 0.764 | 0.764 |
| class word | yes | R2 + filter (method) | 0.892 | 0.788 | 0.788 |
| class word | yes | R2 raw | 0.865 | 0.752 | 0.752 |
| OVAM token | no | R2 + filter (method) | 0.888 | 0.870 | 0.870 |
| OVAM token | no | R2 raw | 0.856 | 0.826 | 0.826 |
| OVAM token | yes | R2 + filter (method) | 0.894 | 0.836 | 0.836 |
| OVAM token | yes | R2 raw | 0.867 | 0.793 | 0.793 |

## 2. Differences [95%] (R2 + filter)

| Contrast | VOC-Sim | COCO-Cap | COCO-Cap, word not in prompt |
|---|---|---|---|
| token − word, both gated (NEGATE with the token − NEGATE) | +0.002 [+0.001, +0.004] | +0.049 [+0.007, +0.077] | +0.049 [+0.007, +0.077] |
| token − word, no gate | -0.009 [-0.024, +0.018] | +0.067 [+0.012, +0.104] | +0.067 [+0.012, +0.104] |
| gate gain with the token (tL − t-) | +0.006 [-0.042, +0.032] | -0.034 [-0.043, -0.020] | -0.034 [-0.043, -0.020] |
| gate gain with the word (uL − u-) | -0.006 [-0.028, +0.007] | -0.016 [-0.016, -0.015] | -0.016 [-0.016, -0.015] |
