# Run 98: SD 3.5 Medium read-outs, no gate (`PLAN.md`)

Picks: A `r512|s0.25|tn-clip|b9|g12-23|tau0.6|a0.9|none`; W `r512|s0.4|ao.k0-clip|b7-11|g12-23|tau0.6|a0.9|none`; ALT `r512|s0.4|ao.k2-both|b0-22|g12-23|tau0.6|a0.9|none`. All rows threshold 0.55, guided filter (seed-only rows raw); SD 1.5 from run 94's capture; NERVE from runs 43 / 44. Same items in every row; class-macro mIoU; paired photo / image bootstrap (2000).

| | PASCAL VOC (1947) | PASCAL Context (22691) | COCO-Object (9816) | COCO, 30 held-out classes (2152) | VOC-Sim (490) | COCO-Cap (707) |
|---|---:|---:|---:|---:|---:|---:|
| SD 3.5, A: attention map (run 96 seed) | 0.594 | 0.349 | 0.398 | 0.390 | 0.720 | 0.623 |
| SD 3.5, W: best output-space read-out | 0.566 | 0.329 | 0.338 | 0.329 | 0.729 | 0.618 |
| SD 3.5, ALT: best of the other family | 0.489 | 0.315 | 0.349 | 0.335 | 0.535 | 0.493 |
| SD 3.5, A seed only (no walk) | 0.415 | 0.249 | 0.357 | 0.372 | 0.469 | 0.397 |
| SD 3.5, W seed only (no walk) | 0.533 | 0.328 | 0.365 | 0.370 | 0.635 | 0.561 |
| SD 1.5, no gate (adopted) | 0.649 | 0.377 | 0.483 | 0.492 | 0.715 | 0.661 |
| SD 1.5, NEGATE (adopted, protocol 144) | 0.753 | 0.507 | 0.532 | 0.508 | 0.812 | 0.738 |
| NERVE (as released) | 0.750 | 0.501 | 0.502 | 0.480 | 0.805 | 0.702 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | COCO-Object | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|
| W − A | -0.028 [-0.042, -0.015] | -0.020 [-0.038, -0.015] | -0.060 [-0.067, -0.053] | -0.061 [-0.073, -0.049] | +0.009 [-0.008, +0.025] | -0.005 [-0.023, +0.013] |
| ALT − A | -0.105 [-0.121, -0.090] | -0.034 [-0.045, -0.029] | -0.049 [-0.061, -0.036] | -0.055 [-0.079, -0.028] | -0.185 [-0.207, -0.162] | -0.129 [-0.154, -0.103] |
| W − ALT | +0.077 [+0.060, +0.094] | +0.014 [+0.003, +0.020] | -0.011 [-0.023, +0.001] | -0.006 [-0.034, +0.018] | +0.194 [+0.171, +0.214] | +0.125 [+0.098, +0.148] |
| W − SD 1.5 no gate | -0.083 [-0.099, -0.066] | -0.048 [-0.066, -0.041] | -0.145 [-0.156, -0.136] | -0.163 [-0.180, -0.144] | +0.013 [-0.007, +0.033] | -0.043 [-0.066, -0.020] |
| A − SD 1.5 no gate | -0.055 [-0.071, -0.038] | -0.028 [-0.035, -0.021] | -0.085 [-0.096, -0.076] | -0.102 [-0.119, -0.085] | +0.005 [-0.017, +0.025] | -0.038 [-0.063, -0.015] |
| W − SD 1.5 NEGATE | -0.187 [-0.204, -0.170] | -0.178 [-0.185, -0.164] | -0.194 [-0.207, -0.182] | -0.179 [-0.201, -0.156] | -0.083 [-0.099, -0.066] | -0.121 [-0.141, -0.100] |
| W seed − A seed | +0.118 [+0.105, +0.129] | +0.079 [+0.072, +0.084] | +0.008 [+0.001, +0.016] | -0.002 [-0.015, +0.009] | +0.165 [+0.150, +0.180] | +0.163 [+0.146, +0.181] |

**Primary: W − A (same capture), mean over the three real sets = -0.036 [-0.044, -0.031] → FAILED** (lower bound must be > 0)


**Secondary: W − SD 1.5 no gate, mean over the three real sets = -0.092 [-0.101, -0.086] → FAILED** (lower bound must be > 0)

Ungated gap closed: (W − A) / (SD 1.5 no gate − A) = -0.036 / +0.056 = -0.65

