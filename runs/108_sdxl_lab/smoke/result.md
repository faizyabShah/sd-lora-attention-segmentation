# Run 108: SDXL lab choice vs run 107 and SD 1.5 NEGATE (`PLAN.md`)

Class-macro mIoU, guided filter; thresholds run 107 0.55, run 108 0.475, SD 1.5 0.55. Run 107 and 108 arms share one SDXL capture per item; SD 1.5 is a separate capture of the same items; photo / image bootstrap (200).
- run 108 no gate `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8`; NEGATE `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5t100|both|k8|g1`

| | PASCAL VOC (3) | VOC-Sim (2) |
|---|---:|---:|
| SD 1.5, run 94 settings, no gate | 0.719 | 0.674 |
| SD 1.5, run 94 settings, NEGATE | 0.739 | 0.956 |
| SDXL, run 107 settings, no gate | 0.554 | 0.765 |
| SDXL, run 107 settings, NEGATE | 0.595 | 0.876 |
| SDXL, run 108 settings, no gate | 0.514 | 0.675 |
| SDXL, run 108 settings, NEGATE | 0.514 | 0.675 |

## Differences [95%]

| | PASCAL VOC | VOC-Sim |
|---|---|---|
| SDXL run 108 − SD 1.5 (NEGATE) | -0.225 [-0.647, -0.014] | -0.280 [-0.303, -0.240] |
| SDXL run 108 − SD 1.5 (no gate) | -0.206 [-0.561, -0.028] | +0.002 [-0.049, +0.023] |
| SDXL run 108 − run 107 (NEGATE) | -0.081 [-0.152, -0.046] | -0.200 [-0.280, -0.071] |
| SDXL run 108 − run 107 (no gate) | -0.040 [-0.131, +0.086] | -0.090 [-0.101, -0.074] |
| SDXL gate gain, run 108 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| SD 1.5 gate gain | +0.019 [-0.024, +0.085] | +0.282 [+0.191, +0.326] |
