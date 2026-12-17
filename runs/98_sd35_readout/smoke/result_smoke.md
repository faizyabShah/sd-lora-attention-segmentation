# Run 98: SD 3.5 Medium read-outs, no gate (`PLAN.md`)

Picks: A `r512|s0.25|tn-clip|b9|g12-23|tau0.6|a0.9|none`; W `r512|s0.4|ao.k2-clip|b7-11|g12-23|tau0.6|a0.9|none`; ALT `r512|s0.25|ao.k0-clip|b7-11|g12-23|tau0.6|a0.9|none`; K1 `r512|s0.4|ao.k1-clip|b12-22|g12-23|tau0.6|a0.9|none`. All rows threshold 0.55, guided filter (seed-only rows raw); SD 1.5 from run 94's capture; NERVE from runs 43 / 44. Same items in every row; class-macro mIoU; paired photo / image bootstrap (200).

| | PASCAL VOC (3) | PASCAL Context (3) | COCO-Object (3) | COCO, 30 held-out classes (0) | VOC-Sim (3) | COCO-Cap (3) |
|---|---:|---:|---:|---:|---:|---:|
| SD 3.5, A: attention map (run 96 seed) | 0.690 | 0.417 | 0.164 | nan | 0.935 | 0.701 |
| SD 3.5, W: best output-space read-out | 0.468 | 0.336 | 0.187 | nan | 0.242 | 0.473 |
| SD 3.5, ALT: best of the other family | 0.607 | 0.231 | 0.116 | nan | 0.931 | 0.578 |
| SD 3.5, K1: best k1 read-out | 0.293 | 0.301 | 0.051 | nan | 0.683 | 0.362 |
| SD 3.5, A seed only (no walk) | 0.566 | 0.154 | 0.222 | nan | 0.590 | 0.497 |
| SD 3.5, W seed only (no walk) | 0.294 | 0.126 | 0.203 | nan | 0.036 | 0.342 |
| SD 1.5, no gate (adopted) | 0.719 | 0.156 | 0.299 | nan | 0.807 | 0.862 |
| SD 1.5, NEGATE (adopted, protocol 144) | 0.739 | 0.070 | 0.305 | nan | 0.966 | 0.886 |
| NERVE (as released) | 0.768 | 0.091 | 0.204 | nan | 0.869 | 0.821 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | COCO-Object | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|
| W − A | -0.223 [-0.607, +0.329] | -0.081 [-0.081, -0.081] | +0.023 [+0.023, +0.023] | +nan [+nan, +nan] | -0.692 [-0.847, -0.084] | -0.228 [-0.297, -0.070] |
| ALT − A | -0.083 [-0.263, +0.115] | -0.185 [-0.185, -0.185] | -0.049 [-0.049, -0.049] | +nan [+nan, +nan] | -0.004 [-0.008, -0.000] | -0.123 [-0.226, +0.003] |
| W − ALT | -0.139 [-0.721, +0.592] | +0.104 [+0.104, +0.104] | +0.071 [+0.071, +0.071] | +nan [+nan, +nan] | -0.689 [-0.843, -0.084] | -0.105 [-0.299, -0.003] |
| W − SD 1.5 no gate | -0.252 [-0.690, +0.392] | +0.180 [+0.180, +0.180] | -0.112 [-0.112, -0.112] | +nan [+nan, +nan] | -0.565 [-0.851, -0.003] | -0.390 [-0.583, -0.077] |
| A − SD 1.5 no gate | -0.029 [-0.083, +0.062] | +0.261 [+0.261, +0.261] | -0.134 [-0.134, -0.134] | +nan [+nan, +nan] | +0.127 [-0.006, +0.313] | -0.162 [-0.355, +0.046] |
| W − SD 1.5 NEGATE | -0.271 [-0.775, +0.395] | +0.266 [+0.266, +0.266] | -0.118 [-0.118, -0.118] | +nan [+nan, +nan] | -0.724 [-0.860, -0.194] | -0.413 [-0.601, -0.081] |
| W seed − A seed | -0.272 [-0.519, -0.044] | -0.027 [-0.027, -0.027] | -0.019 [-0.019, -0.019] | +nan [+nan, +nan] | -0.554 [-0.628, -0.486] | -0.156 [-0.241, -0.019] |
| K1 − A | -0.397 [-0.631, -0.161] | -0.116 [-0.116, -0.116] | -0.114 [-0.114, -0.114] | +nan [+nan, +nan] | -0.251 [-0.589, +0.004] | -0.339 [-0.878, +0.069] |

**Primary: W − A (same capture), mean over the three real sets = -0.094 [-0.222, +0.090] → FAILED** (lower bound must be > 0)


**Secondary: W − SD 1.5 no gate, mean over the three real sets = -0.061 [-0.207, +0.153] → FAILED** (lower bound must be > 0)

Ungated gap closed: (W − A) / (SD 1.5 no gate − A) = -0.094 / -0.032 = nan

