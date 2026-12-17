# Run 96: SD 3.5 Medium seeded from block 9 (`PLAN.md`)

Run 96 settings: `r512|s0.25|tn-clip|b9|g12-23|tau0.6|a0.9|Gem|head|p5q1N|k2|g0.5`; threshold no gate 0.55, gated 0.55. Run 95 ungated settings `r512|s0.4|tx-both|b0-23|g6-17|tau1|a0.8|none` at 0.55, same capture. SD 1.5 from run 94's capture (0.55); NERVE from runs 43 / 44. Same items in every row; class-macro mIoU; paired photo / image bootstrap (2000).

| | PASCAL VOC (1947) | PASCAL Context (22691) | COCO-Object (9816) | COCO, 30 held-out classes (2152) | VOC-Sim (490) | COCO-Cap (707) |
|---|---:|---:|---:|---:|---:|---:|
| SD 3.5, no gate (run 96 settings) | 0.594 | 0.349 | 0.398 | 0.390 | 0.720 | 0.622 |
| SD 3.5, NEGATE (run 96 settings) | 0.594 | 0.350 | 0.403 | 0.398 | 0.710 | 0.621 |
| SD 3.5, no gate (run 95 settings, same capture) | 0.558 | 0.372 | 0.403 | 0.404 | 0.672 | 0.594 |
| SD 1.5, no gate (adopted) | 0.649 | 0.377 | 0.483 | 0.492 | 0.715 | 0.661 |
| SD 1.5, NEGATE (adopted, protocol 144) | 0.753 | 0.507 | 0.532 | 0.508 | 0.812 | 0.738 |
| NERVE (as released) | 0.750 | 0.501 | 0.502 | 0.480 | 0.805 | 0.702 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | COCO-Object | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|
| Run 96 no gate − run 95 no gate | +0.036 [+0.024, +0.049] | -0.023 [-0.027, -0.016] | -0.005 [-0.014, +0.002] | -0.013 [-0.029, -0.001] | +0.047 [+0.031, +0.065] | +0.029 [+0.009, +0.047] |
| Gate gain (run 96) | -0.000 [-0.005, +0.004] | +0.001 [-0.000, +0.003] | +0.005 [+0.003, +0.007] | +0.008 [+0.004, +0.011] | -0.010 [-0.016, -0.004] | -0.002 [-0.008, +0.004] |
| Run 96 NEGATE − SD 1.5 NEGATE (adopted) | -0.159 [-0.175, -0.142] | -0.157 [-0.163, -0.140] | -0.129 [-0.142, -0.118] | -0.110 [-0.133, -0.086] | -0.102 [-0.120, -0.083] | -0.118 [-0.137, -0.098] |
| Run 96 no gate − SD 1.5 no gate | -0.055 [-0.071, -0.038] | -0.028 [-0.035, -0.021] | -0.085 [-0.096, -0.076] | -0.102 [-0.119, -0.085] | +0.005 [-0.017, +0.025] | -0.038 [-0.063, -0.015] |
| Run 96 NEGATE − NERVE | -0.156 [-0.174, -0.137] | -0.151 [-0.160, -0.122] | -0.099 [-0.110, -0.083] | -0.082 [-0.108, -0.053] | -0.095 [-0.116, -0.074] | -0.082 [-0.108, -0.052] |

**Primary: run 96 NEGATE − SD 1.5 NEGATE (adopted), mean over the three real sets = -0.148 [-0.155, -0.139] → FAILED** (lower bound must be > 0)


**Secondary 1: run 96 no gate − run 95 no gate (same capture), mean over the three real sets = +0.003 [-0.003, +0.008] → FAILED** (lower bound must be > 0)


**Secondary 2: run 96 gate gain, mean over the three real sets = +0.002 [+0.000, +0.004] → PASSED** (lower bound must be > 0)

