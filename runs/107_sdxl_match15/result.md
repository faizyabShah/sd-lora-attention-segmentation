# Run 107: SDXL NEGATE vs SD 1.5 NEGATE (`PLAN.md`)

Class-macro mIoU, guided filter; threshold 0.55 for run 79, the selected one for run 107 (0.55) and SD 1.5 run 94 (0.55). SDXL and SD 1.5 are separate captures of the same items; photo / image bootstrap (2000) on the shared items.
- SDXL run 79: `t100|L60|mean|w|first|tau0.6|a0.9` with run 77's T5 gate on the seed; run 107: `t200|T5|goca|we|all|tau0.8|a0.8|T5|k8|g1`

| | PASCAL VOC (1947) | PASCAL Context (22691) | Context, 20 VOC classes (7925) | Context, 30 dev classes (113) | Context, 30 held-out classes (301) | COCO-Object (9816) | COCO, 20 VOC classes (5414) | COCO, 30 dev classes (2250) | COCO, 30 held-out classes (2152) | VOC-Sim (490) | COCO-Cap (707) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SD 1.5, run 94 settings, no gate | 0.649 | 0.377 | 0.610 | 0.274 | 0.320 | 0.483 | 0.504 | 0.460 | 0.492 | 0.715 | 0.661 |
| SD 1.5, run 94 settings, NEGATE | 0.753 | 0.507 | 0.704 | 0.536 | 0.366 | 0.532 | 0.610 | 0.505 | 0.508 | 0.812 | 0.738 |
| SDXL, run 79 settings, no gate | 0.550 | 0.242 | 0.488 | 0.162 | 0.154 | 0.386 | 0.409 | 0.363 | 0.394 | 0.687 | 0.547 |
| SDXL, run 79 settings, NEGATE | 0.650 | 0.290 | 0.585 | 0.326 | 0.231 | 0.447 | 0.505 | 0.419 | 0.436 | 0.783 | 0.666 |
| SDXL, run 107 settings, no gate | 0.628 | 0.296 | 0.569 | 0.207 | 0.238 | 0.431 | 0.463 | 0.416 | 0.425 | 0.737 | 0.633 |
| SDXL, run 107 settings, NEGATE | 0.692 | 0.382 | 0.622 | 0.363 | 0.308 | 0.465 | 0.535 | 0.456 | 0.428 | 0.770 | 0.697 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | Context, 20 VOC classes | Context, 30 dev classes | Context, 30 held-out classes | COCO-Object | COCO, 20 VOC classes | COCO, 30 dev classes | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SDXL run 107 − SD 1.5 run 94 (NEGATE) | -0.061 [-0.075, -0.048] | -0.125 [-0.131, -0.114] | -0.082 [-0.089, -0.074] | -0.173 [-0.218, -0.037] | -0.058 [-0.097, -0.023] | -0.067 [-0.078, -0.057] | -0.075 [-0.085, -0.065] | -0.049 [-0.063, -0.034] | -0.079 [-0.103, -0.058] | -0.041 [-0.060, -0.022] | -0.041 [-0.064, -0.021] |
| SDXL run 107 − SD 1.5 run 94 (no gate) | -0.021 [-0.037, -0.006] | -0.081 [-0.087, -0.075] | -0.041 [-0.050, -0.032] | -0.067 [-0.113, -0.034] | -0.082 [-0.119, -0.045] | -0.052 [-0.062, -0.043] | -0.041 [-0.053, -0.030] | -0.044 [-0.059, -0.026] | -0.067 [-0.085, -0.051] | +0.022 [+0.001, +0.044] | -0.028 [-0.061, +0.000] |
| SDXL gate gain, run 107 | +0.064 [+0.054, +0.075] | +0.086 [+0.079, +0.091] | +0.053 [+0.048, +0.059] | +0.156 [+0.062, +0.184] | +0.070 [+0.040, +0.102] | +0.034 [+0.027, +0.040] | +0.072 [+0.064, +0.080] | +0.040 [+0.027, +0.050] | +0.003 [-0.009, +0.016] | +0.033 [+0.019, +0.047] | +0.064 [+0.045, +0.081] |
| SD 1.5 gate gain, run 94 | +0.104 [+0.090, +0.117] | +0.130 [+0.115, +0.135] | +0.094 [+0.087, +0.102] | +0.262 [+0.065, +0.287] | +0.046 [+0.027, +0.068] | +0.049 [+0.040, +0.058] | +0.105 [+0.096, +0.116] | +0.046 [+0.032, +0.056] | +0.016 [-0.002, +0.037] | +0.097 [+0.079, +0.113] | +0.077 [+0.058, +0.095] |
| SDXL run 107 − run 79 (NEGATE) | +0.042 [+0.030, +0.054] | +0.092 [+0.081, +0.107] | +0.037 [+0.031, +0.043] | +0.037 [-0.109, +0.227] | +0.077 [+0.048, +0.106] | +0.019 [+0.011, +0.027] | +0.030 [+0.023, +0.038] | +0.038 [+0.023, +0.054] | -0.008 [-0.022, +0.005] | -0.013 [-0.028, +0.002] | +0.030 [+0.008, +0.049] |
| SDXL run 107 − run 79 (no gate) | +0.078 [+0.064, +0.090] | +0.054 [+0.050, +0.068] | +0.080 [+0.072, +0.088] | +0.045 [+0.019, +0.231] | +0.083 [+0.055, +0.116] | +0.045 [+0.038, +0.055] | +0.054 [+0.043, +0.064] | +0.054 [+0.041, +0.071] | +0.031 [+0.016, +0.046] | +0.051 [+0.027, +0.073] | +0.086 [+0.060, +0.109] |

**Primary: SDXL NEGATE (run 107) − SD 1.5 NEGATE (run 94), mean over the three real sets = -0.084 [-0.090, -0.077] → FAILED** (non-inferiority: lower bound must be > −0.010; not superior, lower bound ≤ 0)

**Secondary 1: SDXL no gate (run 107) − SD 1.5 no gate (run 94) = -0.051 [-0.058, -0.045] → FAILED** (lower bound > −0.010)

**Secondary 2: SDXL gate gain (run 107) = +0.061 [+0.056, +0.065] → PASSED** (lower bound > 0). SD 1.5 gate gain +0.095; SDXL − SD 1.5 gain -0.033 [-0.039, -0.025] (descriptive)


## Reading (written after the numbers, against `PLAN.md`)

- **Primary FAILED** (−0.084 [−0.090, −0.077]); **secondary 1 FAILED** (−0.051); **secondary 2 PASSED** (+0.061).
- Pre-registered row 3 applies: secondary 1 fails and stage 1 gained +0.067 on dev (≥ 0.02). The seed improved but not enough; SDXL's base stays below SD 1.5.
- What worked: the run 79 gate blocks (T5) as the seed, GoCA head weights, t 200, word + end token. On the real sets, the new base beats the run 79 base by +0.045 to +0.078, and the new NEGATE beats run 79 NEGATE by +0.019 to +0.092. VOC no gate is now 0.628 vs SD 1.5's 0.649 (−0.021).
- New weakness: the gate. On SDXL it adds +0.061 vs +0.095 on SD 1.5. It adds nothing on COCO held-out (+0.003), and NEGATE loses VOC-Sim to run 79 (−0.013). So the gap grew from −0.05 (base) to −0.08 (NEGATE). Context is the worst set (−0.125 NEGATE).
- Descriptive: `w` and `rt` scored the same to 4 decimals in every arm. SDXL's start-token share is near constant across pixels, so dividing by it changes only the scale, which min-max removes. Head min-max (`hmm`) was the worst head rule.
