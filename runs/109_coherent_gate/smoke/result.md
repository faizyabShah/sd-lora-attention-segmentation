# Run 109: object-coherent gate, SD 2.1 and SDXL vs SD 1.5 NEGATE (`PLAN.md`)

Class-macro mIoU, guided filter; each backbone's incumbent and run 109 arms share one capture per item; SD 1.5 run 94 is its saved capture of the same items; photo / image bootstrap (200).
- sd21: chosen `t200|r16|up16|mk4|tg200|k4|g1|tau0.6|a0.9|smw10` (adopted), threshold 0.45
- sdxl: chosen `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k4|g1|smw3` (adopted), threshold 0.65
- sd15: chosen `t100|r8-16-64|8+up16|mk4|tg100|k4|g1|tau0.8|a0.8|smf0.5` (adopted), threshold 0.5

| | PASCAL VOC (3) | VOC-Sim (2) |
|---|---:|---:|
| SD 1.5, run 94 settings, no gate | 0.719 | 0.674 |
| SD 1.5, run 94 settings, NEGATE | 0.739 | 0.956 |
| SD 1.5, run 109 capture, run 94 NEGATE | 0.739 | 0.956 |
| SD 1.5, run 109 NEGATE | 0.739 | 0.929 |
| SD 2.1, no gate | 0.634 | 0.723 |
| SD 2.1, run 94 NEGATE | 0.640 | 0.772 |
| SD 2.1, run 109 NEGATE | 0.650 | 0.763 |
| SDXL, no gate | 0.554 | 0.765 |
| SDXL, run 107 NEGATE | 0.595 | 0.876 |
| SDXL, run 109 NEGATE | 0.569 | 0.958 |

## Differences [95%]

| | PASCAL VOC | VOC-Sim |
|---|---|---|
| SD 2.1 run 109 − SD 1.5 run 94 (NEGATE) | -0.089 [-0.207, -0.022] | -0.193 [-0.255, -0.077] |
| SDXL run 109 − SD 1.5 run 94 (NEGATE) | -0.170 [-0.359, +0.207] | +0.002 [-0.002, +0.004] |
| SD 2.1 run 109 − run 94 (NEGATE) | +0.010 [+0.008, +0.014] | -0.009 [-0.047, +0.008] |
| SDXL run 109 − run 107 (NEGATE) | -0.026 [-0.097, +0.116] | +0.082 [+0.028, +0.167] |
| SD 2.1 gate gain, run 109 | +0.016 [+0.004, +0.022] | +0.040 [-0.027, +0.075] |
| SDXL gate gain, run 109 | +0.014 [-0.062, +0.053] | +0.192 [+0.164, +0.207] |
| SD 1.5 gate gain, run 94 | +0.019 [-0.024, +0.041] | +0.282 [+0.191, +0.326] |
| SD 2.1 − SD 1.5 (no gate) | -0.085 [-0.235, -0.011] | +0.050 [-0.004, +0.141] |
| SD 1.5 run 109 − run 94 (NEGATE, same capture) | -0.000 [-0.009, +0.018] | -0.027 [-0.039, -0.002] |
| SD 2.1 run 109 − SD 1.5 run 109 (NEGATE) | -0.088 [-0.215, -0.025] | -0.166 [-0.216, -0.074] |

## Gate gain by object size (mean item IoU change, descriptive)

| Set | area | n | SD 1.5 run 94 | SD 2.1 run 94 | SD 2.1 run 109 | SDXL run 107 | SDXL run 109 |
|---|---|---:|---:|---:|---:|---:|---:|
| PASCAL VOC | 0–0.02 | 0 | +nan | +nan | +nan | +nan | +nan |
| PASCAL VOC | 0.02–0.1 | 1 | -0.003 | -0.000 | +0.013 | -0.084 | +0.032 |
| PASCAL VOC | 0.1–0.3 | 1 | -0.024 | -0.011 | +0.004 | +0.020 | -0.062 |
| PASCAL VOC | 0.3–1 | 1 | +0.085 | +0.030 | +0.032 | +0.186 | +0.073 |
