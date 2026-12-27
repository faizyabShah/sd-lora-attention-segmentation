# Run 113: SD 2.1 stuff words read at a later step (`PLAN.md`)

Class-macro mIoU at 0.55 (SD 1.5 at its run 94 threshold 0.55), guided filter; SD 2.1 arms share one capture; photo / image bootstrap (2000).

Stuff items / items using t 600 in S / items: PASCAL VOC 0 / 0 / 1947; PASCAL Context 14509 / 7339 / 22691; COCO-Object 0 / 0 / 9816; VOC-Sim 0 / 0 / 490; COCO-Cap 0 / 0 / 707

| | PASCAL VOC (1947) | PASCAL Context (22691) | Context, stuff classes (14509) | Context, other classes (8182) | Context, 20 VOC classes (7925) | Context, 30 held-out classes (301) | COCO-Object (9816) | COCO, 20 VOC classes (5414) | COCO, 30 held-out classes (2152) | VOC-Sim (490) | COCO-Cap (707) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SD 1.5 run 94, no gate | 0.649 | 0.377 | 0.239 | 0.501 | 0.610 | 0.320 | 0.483 | 0.504 | 0.492 | 0.715 | 0.661 |
| SD 1.5 run 94 NEGATE (paper) | 0.753 | 0.507 | 0.398 | 0.606 | 0.704 | 0.366 | 0.532 | 0.610 | 0.508 | 0.812 | 0.738 |
| SD 2.1, no gate | 0.657 | 0.373 | 0.231 | 0.502 | 0.610 | 0.283 | 0.495 | 0.528 | 0.490 | 0.711 | 0.676 |
| SD 2.1 run 94 NEGATE | 0.717 | 0.456 | 0.324 | 0.575 | 0.657 | 0.327 | 0.530 | 0.589 | 0.512 | 0.763 | 0.715 |
| SD 2.1 + stuff step (S) | 0.717 | 0.461 | 0.334 | 0.575 | 0.656 | 0.327 | 0.530 | 0.589 | 0.512 | 0.763 | 0.715 |
| SD 2.1 + stuff step + mirrored gate (SF) | 0.720 | 0.462 | 0.336 | 0.575 | 0.656 | 0.325 | 0.532 | 0.591 | 0.514 | 0.763 | 0.713 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | Context, stuff classes | Context, other classes | Context, 20 VOC classes | Context, 30 held-out classes | COCO-Object | COCO, 20 VOC classes | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S − run 94 (SD 2.1) | +0.000 [+0.000, +0.000] | +0.005 [+0.002, +0.007] | +0.010 [+0.005, +0.015] | +0.000 [+0.000, +0.000] | -0.001 [-0.002, -0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| SF − S | +0.003 [+0.000, +0.006] | +0.001 [-0.000, +0.002] | +0.002 [+0.001, +0.004] | -0.000 [-0.002, +0.001] | +0.000 [-0.001, +0.002] | -0.002 [-0.008, +0.004] | +0.002 [+0.000, +0.004] | +0.002 [-0.000, +0.004] | +0.002 [-0.001, +0.005] | -0.000 [-0.003, +0.002] | -0.002 [-0.005, +0.002] |
| SF − run 94 (SD 2.1) | +0.003 [+0.000, +0.006] | +0.006 [+0.003, +0.008] | +0.012 [+0.007, +0.017] | -0.000 [-0.002, +0.001] | -0.000 [-0.002, +0.001] | -0.002 [-0.008, +0.004] | +0.002 [+0.000, +0.004] | +0.002 [-0.000, +0.004] | +0.002 [-0.001, +0.005] | -0.000 [-0.003, +0.002] | -0.002 [-0.005, +0.002] |
| S − SD 1.5 NEGATE | -0.036 [-0.051, -0.021] | -0.046 [-0.052, -0.041] | -0.064 [-0.071, -0.057] | -0.030 [-0.039, -0.023] | -0.048 [-0.054, -0.041] | -0.039 [-0.069, -0.012] | -0.002 [-0.010, +0.008] | -0.020 [-0.030, -0.010] | +0.005 [-0.012, +0.024] | -0.049 [-0.065, -0.032] | -0.024 [-0.045, -0.007] |
| SF − SD 1.5 NEGATE | -0.033 [-0.047, -0.019] | -0.046 [-0.051, -0.040] | -0.062 [-0.069, -0.054] | -0.031 [-0.039, -0.023] | -0.047 [-0.054, -0.040] | -0.041 [-0.071, -0.013] | +0.000 [-0.008, +0.010] | -0.018 [-0.028, -0.008] | +0.007 [-0.010, +0.026] | -0.049 [-0.066, -0.032] | -0.025 [-0.045, -0.009] |

**Primary: SD 2.1 S − run 94 NEGATE (same capture), mean over the three real sets = +0.002 [+0.001, +0.002] → PASSED** (improvement: lower bound must be > +0.000)

**Secondary 2: SD 2.1 SF − S (same capture), mean over the three real sets = +0.002 [+0.001, +0.003] → PASSED** (improvement: lower bound must be > +0.000)

**Secondary 3: SD 2.1 S − SD 1.5 run 94 NEGATE, mean over the three real sets = -0.028 [-0.034, -0.022] → FAILED** (non-inferiority: lower bound must be > -0.010)

**Secondary 3b: SD 2.1 SF − SD 1.5 run 94 NEGATE, mean over the three real sets = -0.026 [-0.032, -0.020] → FAILED** (non-inferiority: lower bound must be > -0.010)

**Secondary 1: SD 2.1 S − run 94 NEGATE, Context stuff classes = +0.010 [+0.005, +0.015] → PASSED** (improvement: lower bound must be > +0.000)

**Secondary 4: SD 2.1 S − run 94 NEGATE, mean over VOC-Sim and COCO-Cap = +0.000 [+0.000, +0.000] → PASSED** (non-inferiority: lower bound must be > -0.010)

## Reading

- **The primary test passed, but the gain is small.**
  - S beats SD 2.1 run 94 NEGATE by +0.002 on the real-set mean.
  - The whole gain sits in Context stuff classes: +0.010, against +0.048 in the lab.
  - The lab estimate was optimistic, as the plan warned: its stuff photos came from SD 2.1's worst classes.
  - VOC and COCO-Object have no stuff classes, so they are unchanged by construction.
  - About half the Context stuff items (7,339 of 14,509) used step 600.
- **Mirrored-gate averaging (SF) passed: +0.002 over S.**
- **SD 2.1 is still well below SD 1.5.** SF − SD 1.5 NEGATE = −0.026; the non-inferiority tests failed. Remaining gaps:
  - VOC −0.033;
  - Context −0.046 (stuff −0.062, other −0.031);
  - COCO ±0.
- **Nothing is adopted.** Both changes are real but too small to matter for the backbone comparison. Adoption is Faiz's call.
