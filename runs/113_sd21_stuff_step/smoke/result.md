# Run 113: SD 2.1 stuff words read at a later step (`PLAN.md`)

Class-macro mIoU at 0.55 (SD 1.5 at its run 94 threshold 0.55), guided filter; SD 2.1 arms share one capture; photo / image bootstrap (200).

Stuff items / items using t 600 in S / items: PASCAL Context 3 / 1 / 6; VOC-Sim 0 / 0 / 1

| | PASCAL Context (6) | Context, stuff classes (3) | Context, other classes (3) | Context, 20 VOC classes (4) | VOC-Sim (1) |
|---|---:|---:|---:|---:|---:|
| SD 1.5 run 94, no gate | 0.411 | 0.353 | 0.469 | 0.382 | 0.642 |
| SD 1.5 run 94 NEGATE (paper) | 0.561 | 0.457 | 0.664 | 0.499 | 0.968 |
| SD 2.1, no gate | 0.339 | 0.383 | 0.295 | 0.266 | 0.638 |
| SD 2.1 run 94 NEGATE | 0.553 | 0.593 | 0.512 | 0.437 | 0.704 |
| SD 2.1 + stuff step (S) | 0.521 | 0.530 | 0.512 | 0.437 | 0.704 |
| SD 2.1 + stuff step + mirrored gate (SF) | 0.524 | 0.531 | 0.518 | 0.440 | 0.693 |

## Differences [95%]

| | PASCAL Context | Context, stuff classes | Context, other classes | Context, 20 VOC classes | VOC-Sim |
|---|---|---|---|---|---|
| S − run 94 (SD 2.1) | -0.031 [-0.062, +0.000] | -0.062 [-0.187, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| SF − S | +0.003 [-0.002, +0.008] | +0.001 [-0.003, +0.007] | +0.005 [-0.008, +0.019] | +0.003 [-0.006, +0.012] | -0.011 [-0.011, -0.011] |
| SF − run 94 (SD 2.1) | -0.028 [-0.064, +0.008] | -0.062 [-0.189, +0.007] | +0.005 [-0.008, +0.019] | +0.003 [-0.006, +0.012] | -0.011 [-0.011, -0.011] |
| S − SD 1.5 NEGATE | -0.039 [-0.131, +0.043] | +0.073 [-0.064, +0.208] | -0.152 [-0.207, -0.053] | -0.062 [-0.202, +0.077] | -0.264 [-0.264, -0.264] |
| SF − SD 1.5 NEGATE | -0.036 [-0.136, +0.044] | +0.074 [-0.066, +0.205] | -0.147 [-0.204, -0.049] | -0.059 [-0.196, +0.078] | -0.275 [-0.275, -0.275] |

**Secondary 1: SD 2.1 S − run 94 NEGATE, Context stuff classes = -0.062 [-0.187, +0.000] → FAILED** (improvement: lower bound must be > +0.000)
