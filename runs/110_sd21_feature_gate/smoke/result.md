# Run 110: SD 2.1 gate on richer UNet features vs SD 1.5 NEGATE (`PLAN.md`)

Class-macro mIoU, guided filter; SD 2.1 arms share one capture per item (run 110); SD 1.5 run 94 is its saved capture of the same items; photo / image bootstrap (200).
- chosen `t200|r16|up16|mk4|tg200|k4|g1|tau0.6|a0.9|FM8|c|t200|n1` (adopted), threshold 0.55

| | PASCAL VOC (3) | VOC-Sim (2) |
|---|---:|---:|
| SD 1.5, run 94, no gate | 0.719 | 0.674 |
| SD 1.5, run 94 NEGATE | 0.739 | 0.956 |
| SD 2.1, no gate | 0.634 | 0.723 |
| SD 2.1, run 94 NEGATE | 0.640 | 0.772 |
| SD 2.1, run 110 NEGATE | 0.651 | 0.723 |

## Differences [95%]

| | PASCAL VOC | VOC-Sim |
|---|---|---|
| SD 2.1 run 110 − SD 1.5 run 94 (NEGATE) | -0.088 [-0.211, -0.008] | -0.232 [-0.330, -0.050] |
| SD 2.1 run 110 − run 94 (NEGATE) | +0.011 [-0.009, +0.031] | -0.049 [-0.067, -0.020] |
| SD 2.1 gate gain, run 110 | +0.017 [-0.009, +0.060] | +0.000 [+0.000, +0.000] |
| SD 2.1 gate gain, run 94 | +0.006 [-0.011, +0.030] | +0.049 [+0.020, +0.067] |
| SD 1.5 gate gain, run 94 | +0.019 [-0.024, +0.085] | +0.282 [+0.191, +0.326] |
| SD 2.1 − SD 1.5 (no gate) | -0.085 [-0.235, +0.017] | +0.050 [-0.004, +0.141] |

## Gate gain by object size (mean item IoU change, descriptive)

| Set | area | n | SD 1.5 run 94 | SD 2.1 run 94 | SD 2.1 run 110 |
|---|---|---:|---:|---:|---:|
| PASCAL VOC | 0–0.02 | 0 | +nan | +nan | +nan |
| PASCAL VOC | 0.02–0.1 | 1 | -0.003 | -0.000 | -0.009 |
| PASCAL VOC | 0.1–0.3 | 1 | -0.024 | -0.011 | +0.000 |
| PASCAL VOC | 0.3–1 | 1 | +0.085 | +0.030 | +0.060 |
