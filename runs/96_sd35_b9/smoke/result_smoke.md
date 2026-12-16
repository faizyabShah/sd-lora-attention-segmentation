# Run 96: SD 3.5 Medium seeded from block 9 (`PLAN.md`)

Run 96 settings: `r512|s0.4|jx-t5|b9|g12-23|tau0.6|a0.9|Gm|raw|p5q1F|k4|g1`; threshold no gate 0.55, gated 0.55. Run 95 ungated settings `r512|s0.4|tx-both|b0-23|g6-17|tau1|a0.8|none` at 0.55, same capture. SD 1.5 from run 94's capture (0.55); NERVE from runs 43 / 44. Same items in every row; class-macro mIoU; paired photo / image bootstrap (200).

| | PASCAL VOC (3) | PASCAL Context (3) | COCO-Object (3) | COCO, 30 held-out classes (0) | VOC-Sim (3) | COCO-Cap (3) |
|---|---:|---:|---:|---:|---:|---:|
| SD 3.5, no gate (run 96 settings) | 0.567 | 0.236 | 0.295 | nan | 0.925 | 0.446 |
| SD 3.5, NEGATE (run 96 settings) | 0.567 | 0.236 | 0.295 | nan | 0.925 | 0.446 |
| SD 3.5, no gate (run 95 settings, same capture) | 0.678 | 0.254 | 0.164 | nan | 0.863 | 0.543 |
| SD 1.5, no gate (adopted) | 0.719 | 0.156 | 0.299 | nan | 0.807 | 0.862 |
| SD 1.5, NEGATE (adopted, protocol 144) | 0.739 | 0.070 | 0.305 | nan | 0.966 | 0.886 |
| NERVE (as released) | 0.768 | 0.091 | 0.204 | nan | 0.869 | 0.821 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | COCO-Object | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|
| Run 96 no gate − run 95 no gate | -0.111 [-0.411, +0.270] | -0.018 [-0.018, -0.018] | +0.130 [+0.130, +0.130] | +nan [+nan, +nan] | +0.062 [-0.017, +0.133] | -0.097 [-0.251, +0.034] |
| Gate gain (run 96) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +nan [+nan, +nan] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Run 96 NEGATE − SD 1.5 NEGATE (adopted) | -0.172 [-0.447, +0.135] | +0.166 [+0.166, +0.166] | -0.011 [-0.011, -0.011] | +nan [+nan, +nan] | -0.041 [-0.053, -0.028] | -0.440 [-0.621, -0.064] |
| Run 96 no gate − SD 1.5 no gate | -0.152 [-0.361, +0.131] | +0.080 [+0.080, +0.080] | -0.004 [-0.004, -0.004] | +nan [+nan, +nan] | +0.118 [-0.029, +0.273] | -0.417 [-0.603, -0.060] |
| Run 96 NEGATE − NERVE | -0.201 [-0.453, -0.053] | +0.145 [+0.145, +0.145] | +0.091 [+0.091, +0.091] | +nan [+nan, +nan] | +0.056 [+0.037, +0.088] | -0.375 [-0.558, -0.066] |

**Primary: run 96 NEGATE − SD 1.5 NEGATE (adopted), mean over the three real sets = -0.005 [-0.097, +0.097] → FAILED** (lower bound must be > 0)


**Secondary 1: run 96 no gate − run 95 no gate (same capture), mean over the three real sets = +0.001 [-0.100, +0.128] → FAILED** (lower bound must be > 0)


**Secondary 2: run 96 gate gain, mean over the three real sets = +0.000 [+0.000, +0.000] → FAILED** (lower bound must be > 0)

