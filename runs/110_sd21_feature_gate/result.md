# Run 110: SD 2.1 gate on richer UNet features vs SD 1.5 NEGATE (`PLAN.md`)

Class-macro mIoU, guided filter; SD 2.1 arms share one capture per item (run 94: incumbent kept); SD 1.5 run 94 is its saved capture of the same items; photo / image bootstrap (2000).
- chosen `t200|r16|up16|mk4|tg200|k4|g1|tau0.6|a0.9` (incumbent kept), threshold 0.55

| | PASCAL VOC (1947) | PASCAL Context (22691) | Context, 20 VOC classes (7925) | Context, 30 dev classes (113) | Context, 30 held-out classes (301) | COCO-Object (9816) | COCO, 20 VOC classes (5414) | COCO, 30 dev classes (2250) | COCO, 30 held-out classes (2152) | VOC-Sim (490) | COCO-Cap (707) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SD 1.5, run 94, no gate | 0.649 | 0.377 | 0.610 | 0.274 | 0.320 | 0.483 | 0.504 | 0.460 | 0.492 | 0.715 | 0.661 |
| SD 1.5, run 94 NEGATE | 0.753 | 0.507 | 0.704 | 0.536 | 0.366 | 0.532 | 0.610 | 0.505 | 0.508 | 0.812 | 0.738 |
| SD 2.1, no gate | 0.657 | 0.373 | 0.610 | 0.295 | 0.282 | 0.495 | 0.528 | 0.477 | 0.490 | 0.711 | 0.676 |
| SD 2.1, run 94 NEGATE | 0.717 | 0.456 | 0.657 | 0.555 | 0.327 | 0.530 | 0.589 | 0.509 | 0.512 | 0.763 | 0.715 |
| SD 2.1, run 110 NEGATE | 0.717 | 0.456 | 0.657 | 0.555 | 0.327 | 0.530 | 0.589 | 0.509 | 0.512 | 0.763 | 0.715 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | Context, 20 VOC classes | Context, 30 dev classes | Context, 30 held-out classes | COCO-Object | COCO, 20 VOC classes | COCO, 30 dev classes | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SD 2.1 run 110 − SD 1.5 run 94 (NEGATE) | -0.036 [-0.051, -0.021] | -0.051 [-0.057, -0.046] | -0.047 [-0.054, -0.040] | +0.018 [-0.017, +0.053] | -0.039 [-0.069, -0.011] | -0.002 [-0.009, +0.008] | -0.020 [-0.030, -0.012] | +0.004 [-0.008, +0.020] | +0.005 [-0.012, +0.023] | -0.049 [-0.065, -0.032] | -0.024 [-0.044, -0.007] |
| SD 2.1 run 110 − run 94 (NEGATE) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| SD 2.1 gate gain, run 110 | +0.059 [+0.049, +0.070] | +0.083 [+0.067, +0.087] | +0.047 [+0.041, +0.052] | +0.259 [+0.051, +0.284] | +0.044 [+0.017, +0.070] | +0.035 [+0.027, +0.043] | +0.061 [+0.054, +0.068] | +0.032 [+0.017, +0.046] | +0.022 [+0.008, +0.036] | +0.053 [+0.037, +0.067] | +0.039 [+0.021, +0.056] |
| SD 2.1 gate gain, run 94 | +0.059 [+0.049, +0.070] | +0.083 [+0.067, +0.087] | +0.047 [+0.041, +0.052] | +0.259 [+0.051, +0.284] | +0.044 [+0.017, +0.070] | +0.035 [+0.027, +0.043] | +0.061 [+0.054, +0.068] | +0.032 [+0.017, +0.046] | +0.022 [+0.008, +0.036] | +0.053 [+0.037, +0.067] | +0.039 [+0.021, +0.056] |
| SD 1.5 gate gain, run 94 | +0.104 [+0.090, +0.118] | +0.130 [+0.115, +0.135] | +0.094 [+0.086, +0.102] | +0.262 [+0.064, +0.287] | +0.046 [+0.027, +0.068] | +0.049 [+0.040, +0.058] | +0.105 [+0.095, +0.116] | +0.046 [+0.031, +0.056] | +0.016 [-0.003, +0.037] | +0.097 [+0.078, +0.113] | +0.077 [+0.058, +0.095] |
| SD 2.1 − SD 1.5 (no gate) | +0.009 [-0.006, +0.025] | -0.003 [-0.009, +0.003] | +0.001 [-0.008, +0.009] | +0.021 [-0.016, +0.069] | -0.037 [-0.074, +0.001] | +0.012 [+0.003, +0.023] | +0.024 [+0.014, +0.034] | +0.018 [+0.004, +0.033] | -0.002 [-0.021, +0.021] | -0.005 [-0.022, +0.012] | +0.015 [-0.011, +0.037] |

## Gate gain by object size (mean item IoU change, descriptive)

| Set | area | n | SD 1.5 run 94 | SD 2.1 run 94 | SD 2.1 run 110 |
|---|---|---:|---:|---:|---:|
| PASCAL VOC | 0–0.02 | 146 | +0.176 | +0.141 | +0.141 |
| PASCAL VOC | 0.02–0.1 | 649 | +0.139 | +0.117 | +0.117 |
| PASCAL VOC | 0.1–0.3 | 721 | +0.130 | +0.072 | +0.072 |
| PASCAL VOC | 0.3–1 | 431 | +0.181 | +0.083 | +0.083 |
| PASCAL Context | 0–0.02 | 1948 | +0.073 | +0.057 | +0.057 |
| PASCAL Context | 0.02–0.1 | 7165 | +0.137 | +0.096 | +0.096 |
| PASCAL Context | 0.1–0.3 | 7807 | +0.233 | +0.140 | +0.140 |
| PASCAL Context | 0.3–1 | 5771 | +0.282 | +0.162 | +0.162 |
| COCO-Object | 0–0.02 | 1492 | +0.085 | +0.071 | +0.071 |
| COCO-Object | 0.02–0.1 | 4016 | +0.114 | +0.084 | +0.084 |
| COCO-Object | 0.1–0.3 | 2742 | +0.156 | +0.082 | +0.082 |
| COCO-Object | 0.3–1 | 1566 | +0.162 | +0.084 | +0.084 |

**Primary: SD 2.1 NEGATE (run 110) − SD 1.5 NEGATE (run 94), mean over the three real sets = -0.030 [-0.035, -0.023] → FAILED** (non-inferiority: lower bound must be > -0.010)

**Secondary 1: SD 2.1 run 110 − run 94 (NEGATE, same capture), mean over the three real sets = +0.000 [+0.000, +0.000] → FAILED** (improvement: lower bound must be > +0.000)

**Secondary 2: SD 2.1 NEGATE (run 110) − SD 1.5 NEGATE (run 94), mean over VOC-Sim and COCO-Cap = -0.036 [-0.049, -0.024] → FAILED** (non-inferiority: lower bound must be > -0.010)

## Reading (written after the report)

- **Run 110 failed.** The primary is −0.030 [−0.035, −0.023]. Secondary 1 is exactly 0 because no arm was adopted, and secondary 2 is −0.036.
- **The incumbent's features are the best gate source.** Every other feature point is worse on dev:
  - pre-projection X16: −0.010 to −0.015;
  - residual R16: −0.04;
  - DIFT's `up_blocks.1` output D32: −0.07, about the same as no gate;
  - mid output M8: −0.10, worse than no gate.
  - Averaging over 4 noise draws and moving to DIFT's step 261 did not help.
- **The refit check passed:** the refitted Q16|g|t200 reproduces the incumbent (max |diff| 5e-4 to 4e-2; dev −0.001).
- **Reading (fixed in advance, "incumbent kept"):** reading the gate from richer feature points does not help SD 2.1's MK4 gate. The features that are best for correspondence are poor at telling present from absent words. The query projection already holds the useful part.
- **Where the bottleneck is now:** the profile recipe (positives and negatives) or SD 2.1's representation, not where the gate reads.
- **Cosmetic:** the dev table prints the Q16|g|t200|n1 row twice (display only).
