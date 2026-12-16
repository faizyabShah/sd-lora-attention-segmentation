# Run 95: NEGATE on SD 3.5 Medium (`PLAN.md`)

Chosen settings: `r512|s0.4|tx-both|b0-23|g6-17|tau1|a0.8|Gall|raw|p5q1N|k2|g0.5`; threshold no gate 0.55, gated 0.55. SD 1.5 rows from run 94's capture (threshold 0.55); NERVE from runs 43 / 44. Same items in every row; class-macro mIoU; paired photo / image bootstrap (2000).

| | PASCAL VOC (1947) | PASCAL Context (22691) | COCO-Object (9816) | COCO, 30 held-out classes (2152) | VOC-Sim (490) | COCO-Cap (707) |
|---|---:|---:|---:|---:|---:|---:|
| SD 3.5 Medium, no gate | 0.558 | 0.371 | 0.403 | 0.404 | 0.673 | 0.594 |
| SD 3.5 Medium, NEGATE | 0.573 | 0.377 | 0.408 | 0.405 | 0.687 | 0.618 |
| SD 1.5, no gate (adopted settings) | 0.649 | 0.377 | 0.483 | 0.492 | 0.715 | 0.661 |
| SD 1.5, NEGATE (adopted, protocol 144) | 0.753 | 0.507 | 0.532 | 0.508 | 0.812 | 0.738 |
| SD 1.5, NEGATE (paper settings) | 0.749 | 0.471 | 0.528 | 0.513 | 0.799 | 0.735 |
| NERVE (as released) | 0.750 | 0.501 | 0.502 | 0.480 | 0.805 | 0.702 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | COCO-Object | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|
| SD 3.5 gate gain (NEGATE − no gate) | +0.015 [+0.009, +0.021] | +0.005 [+0.001, +0.007] | +0.005 [+0.002, +0.008] | +0.001 [-0.004, +0.006] | +0.014 [+0.006, +0.022] | +0.024 [+0.014, +0.034] |
| SD 3.5 NEGATE − SD 1.5 NEGATE (adopted) | -0.180 [-0.197, -0.164] | -0.131 [-0.136, -0.116] | -0.124 [-0.135, -0.112] | -0.102 [-0.123, -0.080] | -0.125 [-0.142, -0.107] | -0.121 [-0.142, -0.100] |
| SD 3.5 no gate − SD 1.5 no gate | -0.091 [-0.107, -0.075] | -0.006 [-0.013, +0.001] | -0.080 [-0.090, -0.070] | -0.088 [-0.104, -0.068] | -0.042 [-0.064, -0.022] | -0.067 [-0.092, -0.046] |
| SD 3.5 NEGATE − NERVE | -0.177 [-0.194, -0.159] | -0.124 [-0.134, -0.099] | -0.094 [-0.105, -0.076] | -0.075 [-0.098, -0.045] | -0.119 [-0.136, -0.099] | -0.085 [-0.111, -0.057] |
| SD 3.5 no gate − NERVE | -0.192 [-0.208, -0.174] | -0.130 [-0.139, -0.102] | -0.099 [-0.110, -0.080] | -0.076 [-0.099, -0.045] | -0.132 [-0.151, -0.113] | -0.109 [-0.135, -0.081] |

**Primary: SD 3.5 NEGATE − SD 1.5 NEGATE (adopted), mean over the three real sets = -0.145 [-0.151, -0.136] → FAILED** (lower bound must be > 0)


**Secondary: SD 3.5 gate gain, mean over the three real sets = +0.009 [+0.006, +0.011] → PASSED** (lower bound must be > 0)

