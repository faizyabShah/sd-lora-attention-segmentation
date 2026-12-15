# Run 93: SD 2.1 vs SD 1.5 after a broader search on each backbone (`PLAN.md`)

Class-macro mIoU, guided filter; threshold 0.55 for old settings, the selected one for new (SD 2.1 0.55, SD 1.5 0.6). Photo / image bootstrap (200). New settings:
- sd21: `t50|r8-16|S16|p5q1N|g1|tau0.5|a0.8|up3up2`
- sd15: `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9|k8|n2`

| | PASCAL VOC (3) | PASCAL Context (3) | COCO-Object (3) | COCO, 20 VOC classes (3) | COCO, 30 dev classes (0) | COCO, 30 held-out classes (0) | VOC-Sim (3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SD 2.1, run 76 settings, no gate | 0.451 | 0.174 | 0.296 | 0.296 | nan | nan | 0.831 |
| SD 2.1, run 76 settings, NEGATE | 0.425 | 0.151 | 0.326 | 0.326 | nan | nan | 0.859 |
| SD 2.1, run 93 settings, no gate | 0.490 | 0.150 | 0.281 | 0.281 | nan | nan | 0.801 |
| SD 2.1, run 93 settings, NEGATE | 0.466 | 0.146 | 0.339 | 0.339 | nan | nan | 0.841 |
| SD 1.5, paper settings, no gate | 0.738 | 0.165 | 0.309 | 0.309 | nan | nan | 0.845 |
| SD 1.5, paper settings, NEGATE | 0.724 | 0.064 | 0.355 | 0.355 | nan | nan | 0.965 |
| SD 1.5, run 93 settings, no gate | 0.722 | 0.167 | 0.346 | 0.346 | nan | nan | 0.690 |
| SD 1.5, run 93 settings, NEGATE | 0.734 | 0.127 | 0.317 | 0.317 | nan | nan | 0.902 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | COCO-Object | COCO, 20 VOC classes | COCO, 30 dev classes | COCO, 30 held-out classes | VOC-Sim |
|---|---|---|---|---|---|---|---|
| SD 2.1 run 93 − SD 1.5 paper (NEGATE) | -0.258 [-0.426, +0.078] | +0.082 [+0.082, +0.082] | -0.016 [-0.016, -0.016] | -0.016 [-0.016, -0.016] | +nan [+nan, +nan] | +nan [+nan, +nan] | -0.123 [-0.259, -0.003] |
| SD 2.1 run 93 − SD 1.5 run 93 (NEGATE) | -0.268 [-0.392, -0.019] | +0.020 [+0.020, +0.020] | +0.022 [+0.022, +0.022] | +0.022 [+0.022, +0.022] | +nan [+nan, +nan] | +nan [+nan, +nan] | -0.061 [-0.122, -0.007] |
| SD 2.1 run 93 − run 76 (NEGATE) | +0.041 [-0.005, +0.073] | -0.005 [-0.005, -0.005] | +0.013 [+0.013, +0.013] | +0.013 [+0.013, +0.013] | +nan [+nan, +nan] | +nan [+nan, +nan] | -0.018 [-0.036, -0.001] |
| SD 1.5 run 93 − paper (NEGATE) | +0.010 [-0.034, +0.097] | +0.062 [+0.062, +0.062] | -0.038 [-0.038, -0.038] | -0.038 [-0.038, -0.038] | +nan [+nan, +nan] | +nan [+nan, +nan] | -0.062 [-0.137, +0.004] |
| SD 2.1 run 93 − SD 1.5 paper (no gate) | -0.249 [-0.419, +0.093] | -0.015 [-0.015, -0.015] | -0.028 [-0.028, -0.028] | -0.028 [-0.028, -0.028] | +nan [+nan, +nan] | +nan [+nan, +nan] | -0.044 [-0.112, +0.046] |
| SD 2.1 gate gain, run 93 | -0.023 [-0.030, -0.009] | -0.004 [-0.004, -0.004] | +0.058 [+0.058, +0.058] | +0.058 [+0.058, +0.058] | +nan [+nan, +nan] | +nan [+nan, +nan] | +0.040 [-0.003, +0.086] |
| SD 2.1 gate gain, run 76 | -0.026 [-0.064, +0.050] | -0.024 [-0.024, -0.024] | +0.029 [+0.029, +0.029] | +0.029 [+0.029, +0.029] | +nan [+nan, +nan] | +nan [+nan, +nan] | +0.028 [-0.000, +0.060] |
| SD 1.5 gate gain, paper | -0.014 [-0.024, +0.007] | -0.101 [-0.101, -0.101] | +0.045 [+0.045, +0.045] | +0.045 [+0.045, +0.045] | +nan [+nan, +nan] | +nan [+nan, +nan] | +0.119 [-0.002, +0.233] |

**Primary: SD 2.1 run 93 − SD 1.5 paper (NEGATE), mean over the three real sets = -0.064 [-0.120, +0.048] → FAILED** (primary; lower bound must be > 0)


**Secondary: SD 2.1 run 93 − SD 1.5 run 93 (NEGATE), mean over the three real sets = -0.075 [-0.117, +0.007] → FAILED** (descriptive)

