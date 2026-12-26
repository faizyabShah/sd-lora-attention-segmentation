# Run 108: SDXL lab choice vs run 107 and SD 1.5 NEGATE (`PLAN.md`)

Class-macro mIoU, guided filter; thresholds run 107 0.55, run 108 0.55, SD 1.5 0.55. Run 107 and 108 arms share one SDXL capture per item; SD 1.5 is a separate capture of the same items; photo / image bootstrap (2000).
- run 108 no gate `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8`; NEGATE `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5t100|seed|k8|g1`

| | PASCAL VOC (1947) | PASCAL Context (22691) | Context, 20 VOC classes (7925) | Context, 30 dev classes (113) | Context, 30 held-out classes (301) | COCO-Object (9816) | COCO, 20 VOC classes (5414) | COCO, 30 dev classes (2250) | COCO, 30 held-out classes (2152) | VOC-Sim (490) | COCO-Cap (707) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SD 1.5, run 94 settings, no gate | 0.649 | 0.377 | 0.610 | 0.274 | 0.320 | 0.483 | 0.504 | 0.460 | 0.492 | 0.715 | 0.661 |
| SD 1.5, run 94 settings, NEGATE | 0.753 | 0.507 | 0.704 | 0.536 | 0.366 | 0.532 | 0.610 | 0.505 | 0.508 | 0.812 | 0.738 |
| SDXL, run 107 settings, no gate | 0.628 | 0.296 | 0.569 | 0.207 | 0.238 | 0.431 | 0.463 | 0.416 | 0.425 | 0.737 | 0.633 |
| SDXL, run 107 settings, NEGATE | 0.692 | 0.382 | 0.622 | 0.363 | 0.307 | 0.465 | 0.535 | 0.456 | 0.428 | 0.770 | 0.697 |
| SDXL, run 108 settings, no gate | 0.628 | 0.296 | 0.569 | 0.207 | 0.238 | 0.431 | 0.463 | 0.416 | 0.425 | 0.737 | 0.633 |
| SDXL, run 108 settings, NEGATE | 0.686 | 0.372 | 0.620 | 0.342 | 0.291 | 0.462 | 0.531 | 0.452 | 0.425 | 0.772 | 0.694 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | Context, 20 VOC classes | Context, 30 dev classes | Context, 30 held-out classes | COCO-Object | COCO, 20 VOC classes | COCO, 30 dev classes | COCO, 30 held-out classes | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SDXL run 108 − SD 1.5 (NEGATE) | -0.066 [-0.080, -0.053] | -0.135 [-0.141, -0.124] | -0.084 [-0.092, -0.077] | -0.195 [-0.233, -0.055] | -0.075 [-0.115, -0.036] | -0.071 [-0.082, -0.060] | -0.078 [-0.088, -0.069] | -0.053 [-0.067, -0.037] | -0.083 [-0.107, -0.064] | -0.040 [-0.057, -0.021] | -0.044 [-0.068, -0.022] |
| SDXL run 108 − SD 1.5 (no gate) | -0.021 [-0.036, -0.006] | -0.081 [-0.088, -0.075] | -0.041 [-0.050, -0.032] | -0.067 [-0.112, -0.033] | -0.082 [-0.120, -0.045] | -0.052 [-0.061, -0.043] | -0.041 [-0.053, -0.030] | -0.044 [-0.060, -0.026] | -0.067 [-0.086, -0.051] | +0.022 [+0.002, +0.044] | -0.028 [-0.060, +0.000] |
| SDXL run 108 − run 107 (NEGATE) | -0.005 [-0.010, -0.000] | -0.010 [-0.012, -0.008] | -0.002 [-0.005, -0.000] | -0.021 [-0.032, -0.012] | -0.017 [-0.028, -0.006] | -0.004 [-0.007, -0.001] | -0.004 [-0.007, -0.001] | -0.004 [-0.010, +0.001] | -0.003 [-0.008, +0.001] | +0.001 [-0.005, +0.008] | -0.003 [-0.010, +0.005] |
| SDXL run 108 − run 107 (no gate) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| SDXL gate gain, run 108 | +0.059 [+0.048, +0.069] | +0.077 [+0.069, +0.080] | +0.051 [+0.045, +0.057] | +0.134 [+0.042, +0.162] | +0.053 [+0.024, +0.084] | +0.031 [+0.023, +0.037] | +0.068 [+0.060, +0.077] | +0.036 [+0.022, +0.046] | -0.000 [-0.012, +0.013] | +0.034 [+0.019, +0.049] | +0.061 [+0.044, +0.079] |
| SD 1.5 gate gain | +0.104 [+0.090, +0.117] | +0.130 [+0.115, +0.135] | +0.094 [+0.086, +0.101] | +0.262 [+0.065, +0.287] | +0.046 [+0.026, +0.068] | +0.049 [+0.040, +0.059] | +0.105 [+0.096, +0.115] | +0.046 [+0.032, +0.055] | +0.016 [-0.003, +0.037] | +0.097 [+0.078, +0.113] | +0.077 [+0.059, +0.096] |

**Primary: SDXL NEGATE (run 108) − SD 1.5 NEGATE, mean over the three real sets = -0.091 [-0.096, -0.083] → FAILED** (non-inferiority: lower bound must be > -0.010)

**Secondary 1: SDXL NEGATE run 108 − run 107, mean over the three real sets = -0.006 [-0.008, -0.004] → FAILED** (improvement: lower bound must be > +0.000)

**Secondary 2: SDXL no gate (run 108) − SD 1.5 no gate, mean over the three real sets = -0.051 [-0.057, -0.045] → FAILED** (non-inferiority: lower bound must be > -0.010)

**Secondary 3: SDXL gate gain (run 108), mean over the three real sets = +0.055 [+0.050, +0.059] → PASSED** (gain: lower bound must be > +0.000)

## Reading (against `PLAN.md`)

- **Primary FAILED** (−0.091 vs SD 1.5 NEGATE). **Secondary 1 FAILED** (−0.006 vs run 107). **Secondary 2 FAILED** (base −0.051, unchanged). **Secondary 3 PASSED** (gate gain +0.055).
- **A\* = C: none of the base ablations helps** (stage A). Image size (768/1280), token read-outs (end only, +padding, mid-sentence word), noise averaging (4 draws), walk graph from t=100/t=50 or from attn1 features, and single-encoder keys are all ≤ +0.001 or worse. Single-encoder keys lose heavily (CLIP-L −0.106, bigG −0.035): both encoders carry the map.
- **Fitted head weights are the only base lever (+0.036 / +0.032 dev) but fail the guard**: VOC +0.056, Context +0.14, COCO +0.04, but COCO dev other-60 classes −0.09 (fitL60) / −0.057 (fitT5). The learned weights help classes like those in the fit photos and hurt other classes; not adopted (descriptive).
- **Gate:** no new source beats run 107's T5 seed gate on dev (0.5340). 64×64 up/down blocks (U1, D1) and T5+U1 hurt; gating after the walk is worse than on the seed. Per-block AUC: up_blocks.0 blocks 0.82–0.84, 64×64 blocks 0.44–0.56 (near chance).
- **Oracle gate ≫ best gate** (+0.296 at the seed vs +0.056): the gate's features, not the seed, limit the SDXL gate (descriptive). Best gate gets ~19% of oracle headroom.
- **Selection note:** the code excluded the run 107 gated arm from rule B's candidates, so rule B picked T5t100 (dev 0.5301 < run 107's 0.5340), which is why run 108 NEGATE is 0.006 below run 107. Had run 107's arm been eligible, run 108 = run 107 and secondary 1 would still fail (difference 0). Conclusions unchanged.
- **Net:** SDXL stays at run 107 (NEGATE −0.084 vs SD 1.5). Within label-free read-outs of this capture, the SDXL base map and gate have no cheap lever left; the remaining gap is the backbone's attention, not our read-out.
