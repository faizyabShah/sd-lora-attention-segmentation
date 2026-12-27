# Run 112: self-positive gate + in-object coverage (`PLAN.md`)

Class-macro mIoU, guided filter; each backbone's arms share one capture per item; photo / image bootstrap (200). SD 1.5 paper numbers are run 94's saved capture of the same items.
- sd21: chosen `sp-cg-q5-b5|p05` (adopted), threshold 0.475
- sd15: chosen `sp-cg-q5-b5|famB` (adopted), threshold 0.55

| | PASCAL VOC (3) | VOC-Sim (3) |
|---|---:|---:|
| SD 1.5, run 94, no gate | 0.719 | 0.807 |
| SD 1.5, run 94 NEGATE (paper) | 0.739 | 0.966 |
| SD 1.5, run 94 NEGATE (run 112 capture) | 0.739 | 0.966 |
| SD 1.5, run 112 NEGATE | 0.718 | 0.915 |
| SD 2.1, no gate | 0.634 | 0.830 |
| SD 2.1, run 94 NEGATE | 0.640 | 0.858 |
| SD 2.1, run 112 NEGATE | 0.716 | 0.848 |

## Differences [95%]

| | PASCAL VOC | VOC-Sim |
|---|---|---|
| SD 2.1 run 112 − SD 1.5 run 94 (NEGATE) | -0.023 [-0.109, +0.067] | -0.118 [-0.301, -0.052] |
| SD 2.1 run 112 − run 94 (NEGATE) | +0.075 [-0.071, +0.194] | -0.011 [-0.271, +0.207] |
| SD 2.1 gate gain, run 112 | +0.082 [-0.041, +0.183] | +0.018 [-0.251, +0.274] |
| SD 2.1 gate gain, run 94 | +0.006 [-0.010, +0.030] | +0.028 [+0.000, +0.067] |
| SD 1.5 gate gain, run 94 | +0.019 [-0.024, +0.085] | +0.159 [-0.001, +0.326] |
| SD 1.5 run 112 − run 94 (NEGATE, same capture) | -0.020 [-0.062, +0.002] | -0.051 [-0.136, +0.003] |
| SD 2.1 run 112 − SD 1.5 run 112 (NEGATE) | -0.003 [-0.048, +0.069] | -0.067 [-0.304, +0.080] |

## Change vs run 94 NEGATE by object size (mean item IoU change, same capture, descriptive)

| Set | area | n | SD 2.1 | SD 1.5 |
|---|---|---:|---:|---:|
| PASCAL VOC | 0–0.02 | 0 | +nan | +nan |
| PASCAL VOC | 0.02–0.1 | 1 | +0.103 | -0.002 |
| PASCAL VOC | 0.1–0.3 | 1 | +0.194 | +0.002 |
| PASCAL VOC | 0.3–1 | 1 | -0.071 | -0.062 |
