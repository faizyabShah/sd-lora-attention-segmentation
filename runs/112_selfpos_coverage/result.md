# Run 112: self-positive gate + in-object coverage (`PLAN.md`)

Class-macro mIoU, guided filter; each backbone's arms share one capture per item; photo / image bootstrap (2000). SD 1.5 paper numbers are run 94's saved capture of the same items.
- sd21: chosen `inc|c0` (incumbent kept), threshold 0.55
- sd15: chosen `inc|c0` (incumbent kept), threshold 0.55

| | PASCAL VOC (1947) | PASCAL Context (22691) | Context, 20 VOC classes (7925) | Context, 30 dev classes (113) | Context, 30 held-out classes (301) | COCO-Object (9816) | COCO, 20 VOC classes (5414) | COCO, 30 dev classes (2250) | COCO, 30 held-out classes (2152) | VOC-Sim (490) | COCO-Cap (707) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SD 1.5, run 94, no gate | 0.649 | 0.377 | 0.610 | 0.274 | 0.320 | 0.483 | 0.504 | 0.460 | 0.492 | 0.715 | 0.661 |
| SD 1.5, run 94 NEGATE (paper) | 0.753 | 0.507 | 0.704 | 0.536 | 0.366 | 0.532 | 0.610 | 0.505 | 0.508 | 0.812 | 0.738 |
| SD 2.1, no gate | 0.657 | 0.373 | 0.610 | 0.295 | 0.282 | 0.495 | 0.528 | 0.477 | 0.490 | 0.711 | 0.676 |
| SD 2.1, run 94 NEGATE | 0.717 | 0.456 | 0.657 | 0.555 | 0.327 | 0.530 | 0.589 | 0.509 | 0.512 | 0.763 | 0.715 |
| SD 2.1, run 112 NEGATE | 0.717 | 0.456 | 0.657 | 0.555 | 0.327 | 0.530 | 0.589 | 0.509 | 0.512 | 0.763 | 0.715 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | Context, 20 VOC classes | Context, 30 dev classes | Context, 30 held-out classes | COCO-Object | COCO, 20 VOC classes | COCO, 30 dev classes | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SD 2.1 run 112 − SD 1.5 run 94 (NEGATE) | -0.036 [-0.050, -0.021] | -0.051 [-0.057, -0.046] | -0.047 [-0.054, -0.040] | +0.018 [-0.016, +0.052] | -0.039 [-0.068, -0.012] | -0.002 [-0.010, +0.008] | -0.020 [-0.030, -0.012] | +0.004 [-0.008, +0.021] | +0.005 [-0.013, +0.022] | -0.049 [-0.065, -0.032] | -0.024 [-0.044, -0.007] |
| SD 2.1 run 112 − run 94 (NEGATE) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| SD 2.1 gate gain, run 112 | +0.059 [+0.049, +0.070] | +0.083 [+0.067, +0.086] | +0.047 [+0.041, +0.052] | +0.259 [+0.050, +0.285] | +0.044 [+0.019, +0.073] | +0.035 [+0.027, +0.043] | +0.061 [+0.053, +0.068] | +0.032 [+0.017, +0.046] | +0.022 [+0.008, +0.035] | +0.053 [+0.038, +0.066] | +0.039 [+0.021, +0.056] |
| SD 2.1 gate gain, run 94 | +0.059 [+0.049, +0.070] | +0.083 [+0.067, +0.086] | +0.047 [+0.041, +0.052] | +0.259 [+0.050, +0.285] | +0.044 [+0.019, +0.073] | +0.035 [+0.027, +0.043] | +0.061 [+0.053, +0.068] | +0.032 [+0.017, +0.046] | +0.022 [+0.008, +0.035] | +0.053 [+0.038, +0.066] | +0.039 [+0.021, +0.056] |
| SD 1.5 gate gain, run 94 | +0.104 [+0.090, +0.118] | +0.130 [+0.115, +0.135] | +0.094 [+0.087, +0.102] | +0.262 [+0.065, +0.288] | +0.046 [+0.027, +0.069] | +0.049 [+0.039, +0.058] | +0.105 [+0.095, +0.116] | +0.046 [+0.032, +0.056] | +0.016 [-0.003, +0.037] | +0.097 [+0.078, +0.112] | +0.077 [+0.058, +0.096] |

## Change vs run 94 NEGATE by object size (mean item IoU change, same capture, descriptive)

| Set | area | n | SD 2.1 | SD 1.5 |
|---|---|---:|---:|---:|
| PASCAL VOC | 0–0.02 | 146 | +0.000 | — |
| PASCAL VOC | 0.02–0.1 | 649 | +0.000 | — |
| PASCAL VOC | 0.1–0.3 | 721 | +0.000 | — |
| PASCAL VOC | 0.3–1 | 431 | +0.000 | — |
| PASCAL Context | 0–0.02 | 1948 | +0.000 | — |
| PASCAL Context | 0.02–0.1 | 7165 | +0.000 | — |
| PASCAL Context | 0.1–0.3 | 7807 | +0.000 | — |
| PASCAL Context | 0.3–1 | 5771 | +0.000 | — |
| COCO-Object | 0–0.02 | 1492 | +0.000 | — |
| COCO-Object | 0.02–0.1 | 4016 | +0.000 | — |
| COCO-Object | 0.1–0.3 | 2742 | +0.000 | — |
| COCO-Object | 0.3–1 | 1566 | +0.000 | — |

**Primary: SD 2.1 NEGATE (run 112) − SD 1.5 NEGATE (run 94), mean over the three real sets = -0.030 [-0.035, -0.023] → FAILED** (non-inferiority: lower bound must be > -0.010)

**Secondary 1: SD 2.1 run 112 − run 94 (NEGATE, same capture), mean over the three real sets = +0.000 [+0.000, +0.000] → FAILED** (improvement: lower bound must be > +0.000)

**Secondary 2: SD 2.1 NEGATE (run 112) − SD 1.5 NEGATE (run 94), mean over VOC-Sim and COCO-Cap = -0.036 [-0.049, -0.024] → FAILED** (non-inferiority: lower bound must be > -0.010)

## Reading (2026-12-27)

**FAILED. No arm was adopted on either backbone, so the test numbers are run 94's: SD 2.1 NEGATE stays 0.030 below SD 1.5 NEGATE.**

1. **The self-positive gate hurts on both backbones.** On dev, all 8 variants are below the method: SD 2.1 −0.026 to −0.059, SD 1.5 −0.013 to −0.067.
   - The photo's own top gate-approved tokens are not a label-free stand-in for run 111's oracle in-mask tokens.
   - They include the false activations the gate already lets through, so mixing them in moves the positive towards the errors.
   - The more weight on the self part (b 1.0 vs 0.5), the worse.
2. **No coverage option helps with the real gate.**
   - Best: `rd3` (3 re-seeding rounds), +0.003 on SD 2.1 (lower bound +0.001), below the +0.005 margin; +0.001 on SD 1.5.
   - Flatter seeds, gate fill, other resolutions and the walk alpha all lose 0.004–0.047.
3. **With the perfect gate, coverage options close most of SD 2.1's ceiling gap.** Descriptive; oracle diagnostic only.

   | Perfect gate + | SD 2.1 | SD 1.5 | gap |
   |---|---:|---:|---:|
   | c0 | 0.778 | 0.829 | −0.051 |
   | fill | 0.852 | 0.864 | −0.012 |
   | famB | 0.828 | 0.826 | +0.002 |
   | p05 | 0.836 | 0.865 | −0.029 |

   - So SD 2.1's weaker in-object map is not a fixed limit: given a clean gate, filling or a 64 × 64 seed recovers it.
   - With the real gate, the same options spread the map into the false activations the gate misses, so they lose.
4. **What follows.** Both of run 111's levers depend on gate accuracy.
   - The self positive cannot be taken from the photo without importing the gate's own errors.
   - The coverage fix works only once the gate is clean.
   - SD 2.1's gap therefore comes back to how well the gate separates true from false activations on real photos. Runs 94 and 109–112 have not moved this.
