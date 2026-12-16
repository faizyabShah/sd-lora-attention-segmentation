# Run 95: NEGATE on SD 3.5 Medium (`PLAN.md`)

Chosen settings: `r512|s0.4|jx-t5|b8-15|g12-23|tau0.6|a0.9|Gml|head|p5q1F|k4|g1`; threshold no gate 0.55, gated 0.55. SD 1.5 rows from run 94's capture (threshold 0.55); NERVE from runs 43 / 44. Same items in every row; class-macro mIoU; paired photo / image bootstrap (200).

| | PASCAL VOC (3) | PASCAL Context (3) | COCO-Object (3) | COCO, 30 held-out classes (0) | VOC-Sim (3) | COCO-Cap (3) |
|---|---:|---:|---:|---:|---:|---:|
| SD 3.5 Medium, no gate | 0.684 | 0.188 | 0.261 | nan | 0.904 | 0.507 |
| SD 3.5 Medium, NEGATE | 0.684 | 0.188 | 0.261 | nan | 0.904 | 0.507 |
| SD 1.5, no gate (adopted settings) | 0.719 | 0.156 | 0.299 | nan | 0.807 | 0.862 |
| SD 1.5, NEGATE (adopted, protocol 144) | 0.739 | 0.070 | 0.305 | nan | 0.966 | 0.886 |
| SD 1.5, NEGATE (paper settings) | 0.724 | 0.064 | 0.355 | nan | 0.965 | 0.906 |
| NERVE (as released) | 0.768 | 0.091 | 0.204 | nan | 0.869 | 0.821 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | COCO-Object | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|
| SD 3.5 gate gain (NEGATE − no gate) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +nan [+nan, +nan] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| SD 3.5 NEGATE − SD 1.5 NEGATE (adopted) | -0.054 [-0.204, +0.190] | +0.118 [+0.118, +0.118] | -0.045 [-0.045, -0.045] | +nan [+nan, +nan] | -0.062 [-0.092, -0.035] | -0.378 [-0.625, -0.052] |
| SD 3.5 no gate − SD 1.5 no gate | -0.035 [-0.228, +0.187] | +0.032 [+0.032, +0.032] | -0.038 [-0.038, -0.038] | +nan [+nan, +nan] | +0.096 [-0.049, +0.234] | -0.355 [-0.607, -0.048] |
| SD 3.5 NEGATE − NERVE | -0.084 [-0.156, +0.003] | +0.097 [+0.097, +0.097] | +0.057 [+0.057, +0.057] | +nan [+nan, +nan] | +0.035 [-0.002, +0.097] | -0.314 [-0.562, -0.054] |
| SD 3.5 no gate − NERVE | -0.084 [-0.156, +0.003] | +0.097 [+0.097, +0.097] | +0.057 [+0.057, +0.057] | +nan [+nan, +nan] | +0.035 [-0.002, +0.097] | -0.314 [-0.562, -0.054] |

**Primary: SD 3.5 NEGATE − SD 1.5 NEGATE (adopted), mean over the three real sets = +0.006 [-0.044, +0.088] → FAILED** (lower bound must be > 0)


**Secondary: SD 3.5 gate gain, mean over the three real sets = +0.000 [+0.000, +0.000] → FAILED** (lower bound must be > 0)

