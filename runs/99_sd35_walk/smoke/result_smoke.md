# Run 99: SD 3.5 Medium walk graph, no gate (`PLAN.md`)

Arms: N `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.95|rs0.65`; W `s0.4|ao.k0-clip|b7-11|jq.g12-23|gr512|tau0.6|a0.9|rs0.55`; A `s0.25|tn-clip|b9|jq.g12-23|gr512|tau0.6|a0.9|rs0.55`; AN `s0.25|tn-clip|b9|of.b7-11|gr1024|tau0.4|a0.95|rs0.65`. Threshold 0.55, guided filter; SD 1.5 from run 94's capture; NERVE from runs 43 / 44. Same items in every row; class-macro mIoU; paired photo / image bootstrap (200).

| | PASCAL VOC (3) | PASCAL Context (3) | COCO-Object (3) | COCO, 30 held-out classes (0) | VOC-Sim (3) | COCO-Cap (3) |
|---|---:|---:|---:|---:|---:|---:|
| SD 3.5, N: W seed + run 99 walk | 0.635 | 0.246 | 0.153 | nan | 0.959 | 0.596 |
| SD 3.5, W: W seed + old walk (run 98) | 0.578 | 0.232 | 0.108 | nan | 0.923 | 0.583 |
| SD 3.5, A: attention-map seed + old walk | 0.690 | 0.417 | 0.164 | nan | 0.935 | 0.701 |
| SD 3.5, A seed + run 99 walk | 0.626 | 0.118 | 0.230 | nan | 0.741 | 0.599 |
| SD 1.5, no gate (adopted) | 0.719 | 0.156 | 0.299 | nan | 0.807 | 0.862 |
| SD 1.5, NEGATE (adopted, protocol 144) | 0.739 | 0.070 | 0.305 | nan | 0.966 | 0.886 |
| NERVE (as released) | 0.768 | 0.091 | 0.204 | nan | 0.869 | 0.821 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | COCO-Object | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|
| N − W | +0.057 [-0.021, +0.133] | +0.014 [+0.014, +0.014] | +0.045 [+0.045, +0.045] | +nan [+nan, +nan] | +0.036 [+0.016, +0.085] | +0.013 [-0.066, +0.205] |
| N − A | -0.055 [-0.169, +0.005] | -0.170 [-0.170, -0.170] | -0.012 [-0.012, -0.012] | +nan [+nan, +nan] | +0.024 [+0.005, +0.087] | -0.105 [-0.244, +0.072] |
| A + new walk − A | -0.064 [-0.557, +0.342] | -0.299 [-0.299, -0.299] | +0.066 [+0.066, +0.066] | +nan [+nan, +nan] | -0.194 [-0.510, +0.115] | -0.102 [-0.244, +0.061] |
| N − SD 1.5 no gate | -0.084 [-0.107, -0.061] | +0.090 [+0.090, +0.090] | -0.146 [-0.146, -0.146] | +nan [+nan, +nan] | +0.152 [-0.002, +0.321] | -0.267 [-0.599, +0.067] |
| N − SD 1.5 NEGATE | -0.104 [-0.171, -0.036] | +0.176 [+0.176, +0.176] | -0.153 [-0.153, -0.153] | +nan [+nan, +nan] | -0.007 [-0.023, -0.001] | -0.290 [-0.616, +0.061] |
| N − NERVE | -0.133 [-0.291, +0.069] | +0.155 [+0.155, +0.155] | -0.051 [-0.051, -0.051] | +nan [+nan, +nan] | +0.090 [+0.085, +0.109] | -0.226 [-0.554, +0.119] |

**Primary: N − W (same capture), mean over the three real sets = +0.039 [+0.013, +0.064] → PASSED** (lower bound must be > 0)


**Secondary: N − SD 1.5 no gate, mean over the three real sets = -0.047 [-0.054, -0.039] → FAILED** (lower bound must be > 0)

Ungated gap to SD 1.5 closed (vs A): (N − A) / (SD 1.5 no gate − A) = -0.079 / -0.032 = nan

