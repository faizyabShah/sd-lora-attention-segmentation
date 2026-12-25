# Run 107: SDXL NEGATE vs SD 1.5 NEGATE (`PLAN.md`)

Class-macro mIoU, guided filter; threshold 0.55 for run 79, the selected one for run 107 (0.55) and SD 1.5 run 94 (0.55). SDXL and SD 1.5 are separate captures of the same items; photo / image bootstrap (200) on the shared items.
- SDXL run 79: `t100|L60|mean|w|first|tau0.6|a0.9` with run 77's T5 gate on the seed; run 107: `t200|DM|mean|we|first|tau0.8|a0.8|T5|k8|g1`

| | PASCAL VOC (3) | VOC-Sim (2) |
|---|---:|---:|
| SD 1.5, run 94 settings, no gate | 0.719 | 0.674 |
| SD 1.5, run 94 settings, NEGATE | 0.739 | 0.956 |
| SDXL, run 79 settings, no gate | 0.775 | 0.762 |
| SDXL, run 79 settings, NEGATE | 0.741 | 0.948 |
| SDXL, run 107 settings, no gate | 0.684 | 0.948 |
| SDXL, run 107 settings, NEGATE | 0.684 | 0.948 |

## Differences [95%]

| | PASCAL VOC | VOC-Sim |
|---|---|---|
| SDXL run 107 − SD 1.5 run 94 (NEGATE) | -0.054 [-0.074, -0.014] | -0.008 [-0.014, +0.005] |
| SDXL run 107 − SD 1.5 run 94 (no gate) | -0.035 [-0.044, -0.017] | +0.274 [+0.196, +0.312] |
| SDXL gate gain, run 107 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| SD 1.5 gate gain, run 94 | +0.019 [-0.014, +0.041] | +0.282 [+0.191, +0.326] |
| SDXL run 107 − run 79 (NEGATE) | -0.057 [-0.090, -0.026] | -0.000 [-0.002, +0.004] |
| SDXL run 107 − run 79 (no gate) | -0.091 [-0.111, -0.051] | +0.186 [-0.005, +0.279] |
