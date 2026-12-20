# Run 99: SD 3.5 Medium walk graph, no gate (`PLAN.md`)

Arms: N `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.9|rs0.55`; W `s0.4|ao.k0-clip|b7-11|jq.g12-23|gr512|tau0.6|a0.9|rs0.55`; A `s0.25|tn-clip|b9|jq.g12-23|gr512|tau0.6|a0.9|rs0.55`; AN `s0.25|tn-clip|b9|of.b7-11|gr1024|tau0.4|a0.9|rs0.55`. Threshold 0.55, guided filter; SD 1.5 from run 94's capture; NERVE from runs 43 / 44. Same items in every row; class-macro mIoU; paired photo / image bootstrap (2000).

| | PASCAL VOC (1947) | PASCAL Context (22691) | COCO-Object (9816) | COCO, 30 held-out classes (2152) | VOC-Sim (490) | COCO-Cap (707) |
|---|---:|---:|---:|---:|---:|---:|
| SD 3.5, N: W seed + run 99 walk | 0.575 | 0.307 | 0.345 | 0.338 | 0.749 | 0.651 |
| SD 3.5, W: W seed + old walk (run 98) | 0.546 | 0.295 | 0.314 | 0.304 | 0.728 | 0.616 |
| SD 3.5, A: attention-map seed + old walk | 0.594 | 0.349 | 0.398 | 0.390 | 0.720 | 0.623 |
| SD 3.5, A seed + run 99 walk | 0.564 | 0.339 | 0.411 | 0.411 | 0.697 | 0.592 |
| SD 1.5, no gate (adopted) | 0.649 | 0.377 | 0.483 | 0.492 | 0.715 | 0.661 |
| SD 1.5, NEGATE (adopted, protocol 144) | 0.753 | 0.507 | 0.532 | 0.508 | 0.812 | 0.738 |
| NERVE (as released) | 0.750 | 0.501 | 0.502 | 0.480 | 0.805 | 0.702 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | COCO-Object | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|
| N − W | +0.030 [+0.021, +0.038] | +0.012 [+0.010, +0.014] | +0.031 [+0.028, +0.035] | +0.034 [+0.027, +0.040] | +0.020 [+0.012, +0.029] | +0.035 [+0.026, +0.045] |
| N − A | -0.019 [-0.034, -0.004] | -0.042 [-0.059, -0.037] | -0.053 [-0.060, -0.044] | -0.052 [-0.064, -0.039] | +0.029 [+0.011, +0.047] | +0.028 [+0.009, +0.048] |
| A + new walk − A | -0.030 [-0.040, -0.020] | -0.010 [-0.013, -0.007] | +0.013 [+0.008, +0.018] | +0.021 [+0.012, +0.028] | -0.023 [-0.034, -0.011] | -0.031 [-0.043, -0.019] |
| N − SD 1.5 no gate | -0.073 [-0.091, -0.055] | -0.070 [-0.087, -0.064] | -0.138 [-0.149, -0.127] | -0.154 [-0.172, -0.135] | +0.034 [+0.009, +0.056] | -0.010 [-0.034, +0.013] |
| N − SD 1.5 NEGATE | -0.177 [-0.197, -0.159] | -0.200 [-0.207, -0.187] | -0.187 [-0.199, -0.175] | -0.170 [-0.193, -0.148] | -0.063 [-0.083, -0.043] | -0.088 [-0.108, -0.067] |
| N − NERVE | -0.174 [-0.193, -0.154] | -0.194 [-0.203, -0.178] | -0.157 [-0.168, -0.139] | -0.142 [-0.166, -0.113] | -0.057 [-0.076, -0.036] | -0.052 [-0.078, -0.022] |

**Primary: N − W (same capture), mean over the three real sets = +0.024 [+0.021, +0.027] → PASSED** (lower bound must be > 0)


**Secondary: N − SD 1.5 no gate, mean over the three real sets = -0.094 [-0.103, -0.087] → FAILED** (lower bound must be > 0)

Ungated gap to SD 1.5 closed (vs A): (N − A) / (SD 1.5 no gate − A) = -0.038 / +0.056 = -0.68

