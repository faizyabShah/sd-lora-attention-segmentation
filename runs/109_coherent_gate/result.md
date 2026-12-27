# Run 109: object-coherent gate, SD 2.1 and SDXL vs SD 1.5 NEGATE (`PLAN.md`)

Class-macro mIoU, guided filter; each backbone's incumbent and run 109 arms share one capture per item; SD 1.5 run 94 is its saved capture of the same items; photo / image bootstrap (2000).
- sd21: chosen `t200|r16|up16|mk4|tg200|k4|g1|tau0.6|a0.9` (incumbent kept), threshold 0.55
- sdxl: chosen `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1` (incumbent kept), threshold 0.55
- sd15: chosen `t100|r8-16-64|8+up16|mk4|tg100|k4|g1|tau0.8|a0.8` (incumbent kept), threshold 0.55

| | PASCAL VOC (1947) | PASCAL Context (22691) | Context, 20 VOC classes (7925) | Context, 30 dev classes (113) | Context, 30 held-out classes (301) | COCO-Object (9816) | COCO, 20 VOC classes (5414) | COCO, 30 dev classes (2250) | COCO, 30 held-out classes (2152) | VOC-Sim (490) | COCO-Cap (707) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SD 1.5, run 94 settings, no gate | 0.649 | 0.377 | 0.610 | 0.274 | 0.320 | 0.483 | 0.504 | 0.460 | 0.492 | 0.715 | 0.661 |
| SD 1.5, run 94 settings, NEGATE | 0.753 | 0.507 | 0.704 | 0.536 | 0.366 | 0.532 | 0.610 | 0.505 | 0.508 | 0.812 | 0.738 |
| SD 2.1, no gate | 0.657 | 0.373 | 0.610 | 0.295 | 0.282 | 0.495 | 0.528 | 0.477 | 0.490 | 0.711 | 0.676 |
| SD 2.1, run 94 NEGATE | 0.717 | 0.456 | 0.657 | 0.555 | 0.327 | 0.530 | 0.589 | 0.509 | 0.512 | 0.763 | 0.715 |
| SD 2.1, run 109 NEGATE | 0.717 | 0.456 | 0.657 | 0.555 | 0.327 | 0.530 | 0.589 | 0.509 | 0.512 | 0.763 | 0.715 |
| SDXL, no gate | 0.628 | 0.296 | 0.569 | 0.207 | 0.238 | 0.431 | 0.463 | 0.416 | 0.425 | 0.737 | 0.633 |
| SDXL, run 107 NEGATE | 0.692 | 0.382 | 0.622 | 0.363 | 0.307 | 0.465 | 0.535 | 0.456 | 0.428 | 0.770 | 0.697 |
| SDXL, run 109 NEGATE | 0.692 | 0.382 | 0.622 | 0.363 | 0.307 | 0.465 | 0.535 | 0.456 | 0.428 | 0.770 | 0.697 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | Context, 20 VOC classes | Context, 30 dev classes | Context, 30 held-out classes | COCO-Object | COCO, 20 VOC classes | COCO, 30 dev classes | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SD 2.1 run 109 − SD 1.5 run 94 (NEGATE) | -0.036 [-0.051, -0.021] | -0.051 [-0.057, -0.046] | -0.047 [-0.054, -0.040] | +0.018 [-0.016, +0.053] | -0.039 [-0.065, -0.012] | -0.002 [-0.010, +0.008] | -0.020 [-0.030, -0.011] | +0.004 [-0.008, +0.020] | +0.005 [-0.013, +0.022] | -0.049 [-0.065, -0.033] | -0.024 [-0.045, -0.006] |
| SDXL run 109 − SD 1.5 run 94 (NEGATE) | -0.061 [-0.074, -0.047] | -0.125 [-0.131, -0.114] | -0.082 [-0.089, -0.074] | -0.174 [-0.215, -0.035] | -0.059 [-0.096, -0.022] | -0.067 [-0.077, -0.057] | -0.075 [-0.085, -0.065] | -0.049 [-0.063, -0.033] | -0.079 [-0.104, -0.060] | -0.041 [-0.060, -0.022] | -0.042 [-0.066, -0.021] |
| SD 2.1 run 109 − run 94 (NEGATE) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| SDXL run 109 − run 107 (NEGATE) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| SD 2.1 gate gain, run 109 | +0.059 [+0.049, +0.070] | +0.083 [+0.067, +0.087] | +0.047 [+0.041, +0.052] | +0.259 [+0.049, +0.287] | +0.044 [+0.019, +0.073] | +0.035 [+0.027, +0.043] | +0.061 [+0.053, +0.068] | +0.032 [+0.016, +0.046] | +0.022 [+0.008, +0.036] | +0.053 [+0.037, +0.066] | +0.039 [+0.021, +0.056] |
| SDXL gate gain, run 109 | +0.064 [+0.054, +0.075] | +0.086 [+0.079, +0.090] | +0.053 [+0.048, +0.059] | +0.156 [+0.062, +0.186] | +0.070 [+0.040, +0.102] | +0.034 [+0.027, +0.040] | +0.072 [+0.064, +0.080] | +0.040 [+0.027, +0.050] | +0.003 [-0.009, +0.015] | +0.033 [+0.019, +0.046] | +0.064 [+0.047, +0.081] |
| SD 1.5 gate gain, run 94 | +0.104 [+0.091, +0.118] | +0.130 [+0.115, +0.135] | +0.094 [+0.086, +0.101] | +0.262 [+0.065, +0.288] | +0.046 [+0.026, +0.068] | +0.049 [+0.040, +0.058] | +0.105 [+0.095, +0.115] | +0.046 [+0.031, +0.056] | +0.016 [-0.003, +0.036] | +0.097 [+0.078, +0.112] | +0.077 [+0.059, +0.096] |
| SD 2.1 − SD 1.5 (no gate) | +0.009 [-0.007, +0.026] | -0.003 [-0.009, +0.003] | +0.001 [-0.008, +0.009] | +0.021 [-0.013, +0.066] | -0.037 [-0.073, +0.003] | +0.012 [+0.004, +0.023] | +0.024 [+0.014, +0.034] | +0.018 [+0.005, +0.033] | -0.002 [-0.021, +0.021] | -0.005 [-0.023, +0.012] | +0.015 [-0.012, +0.038] |

## Gate gain by object size (mean item IoU change, descriptive)

| Set | area | n | SD 1.5 run 94 | SD 2.1 run 94 | SD 2.1 run 109 | SDXL run 107 | SDXL run 109 |
|---|---|---:|---:|---:|---:|---:|---:|
| PASCAL VOC | 0–0.02 | 146 | +0.176 | +0.141 | +0.141 | +0.098 | +0.098 |
| PASCAL VOC | 0.02–0.1 | 649 | +0.139 | +0.117 | +0.117 | +0.113 | +0.113 |
| PASCAL VOC | 0.1–0.3 | 721 | +0.130 | +0.072 | +0.072 | +0.101 | +0.101 |
| PASCAL VOC | 0.3–1 | 431 | +0.181 | +0.083 | +0.083 | +0.065 | +0.065 |
| PASCAL Context | 0–0.02 | 1948 | +0.073 | +0.057 | +0.057 | +0.053 | +0.053 |
| PASCAL Context | 0.02–0.1 | 7165 | +0.137 | +0.096 | +0.096 | +0.092 | +0.092 |
| PASCAL Context | 0.1–0.3 | 7807 | +0.233 | +0.140 | +0.140 | +0.146 | +0.146 |
| PASCAL Context | 0.3–1 | 5771 | +0.282 | +0.162 | +0.162 | +0.132 | +0.132 |
| COCO-Object | 0–0.02 | 1492 | +0.085 | +0.071 | +0.071 | +0.048 | +0.048 |
| COCO-Object | 0.02–0.1 | 4016 | +0.114 | +0.084 | +0.084 | +0.093 | +0.093 |
| COCO-Object | 0.1–0.3 | 2742 | +0.156 | +0.082 | +0.082 | +0.105 | +0.105 |
| COCO-Object | 0.3–1 | 1566 | +0.162 | +0.084 | +0.084 | +0.093 | +0.093 |

**Primary A: SD 2.1 NEGATE (run 109) − SD 1.5 NEGATE (run 94), mean over the three real sets = -0.030 [-0.036, -0.023] → FAILED** (non-inferiority, Bonferroni 97.5%: lower bound must be > -0.010)

**Primary B: SDXL NEGATE (run 109) − SD 1.5 NEGATE (run 94), mean over the three real sets = -0.084 [-0.091, -0.077] → FAILED** (non-inferiority, Bonferroni 97.5%: lower bound must be > -0.010)

**Secondary 1: SD 2.1 run 109 − run 94 (NEGATE, same capture), mean over the three real sets = +0.000 [+0.000, +0.000] → FAILED** (improvement: lower bound must be > +0.000)

**Secondary 2: SDXL run 109 − run 107 (NEGATE, same capture), mean over the three real sets = +0.000 [+0.000, +0.000] → FAILED** (improvement: lower bound must be > +0.000)

**Secondary 3: SD 2.1 gate gain (run 109), mean over the three real sets = +0.059 [+0.051, +0.063] → PASSED** (gain: lower bound must be > +0.000)

**Secondary 4: SDXL gate gain (run 109), mean over the three real sets = +0.061 [+0.056, +0.066] → PASSED** (gain: lower bound must be > +0.000)

## Reading (written after the report)

- **Run 109 failed.** Both primaries failed: SD 2.1 −0.030 [−0.036, −0.023] and SDXL −0.084 vs SD 1.5 NEGATE. Both secondaries that asked for an improvement were exactly 0, because no backbone adopted a variant.
- **Smoothing does not fix the weak gate.** None of the 25 pooled, walked, floored, stronger or softer variants beat the incumbent on dev94. On SD 2.1 the best variant was −0.001 and on SDXL −0.000. So the large-object deficit is not spatial noise in the gate. The gate's features separate true from false activations less well on SD 2.1 and SDXL than on SD 1.5.
- **SD 1.5 control:** power 2 plus floor 0.25 gained +0.006 on dev, but its lower bound was ≤ 0 and it failed the column guard (VOC −0.012). Kept as a descriptive note only.
- Gate gain by size is unchanged from runs 94 and 107: on objects covering more than 10% of the image, SD 2.1 and SDXL gain about half of what SD 1.5 gains.
- **Next lever:** better gate features on SD 2.1, the backbone whose ungated map already matches SD 1.5 (run 110).
