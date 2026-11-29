# Run 70: one graph recipe on the full generated benchmarks (`PLAN.md`)

Class-macro mIoU at 0.55; paired image bootstrap (2000). U- = graph from one t = 100 pass over the generated image (the real-photo recipe); unprefixed rows are run 66's generation-time graph on the same images and seeds.

## 1. mIoU

| Read-out | VOC-Sim (490) | COCO-Cap (707) |
|---|---:|---:|
| V0 (run 66) | 0.801 | 0.736 |
| D1 (run 66) | 0.780 | 0.733 |
| R2 (run 66) | 0.802 | 0.737 |
| R2 + g (paper 2) | 0.813 | 0.744 |
| R2 + crf (run 66) | 0.815 | 0.752 |
| U-D1 | 0.775 | 0.726 |
| U-D1 + g | 0.786 | 0.735 |
| U-R2 | 0.806 | 0.743 |
| U-R2 + g | 0.819 | 0.753 |
| U-R2 + crf | 0.818 | 0.754 |
| no gate: R2 + g | 0.779 | 0.678 |
| no gate: U-R2 + g | 0.787 | 0.671 |

## 2. Differences [95%]

| Contrast | VOC-Sim | COCO-Cap |
|---|---|---|
| U-R2 + g − R2 + g (paper 2) | +0.006 [-0.001, +0.013] | +0.009 [-0.002, +0.021] |
| U-R2 − U-D1 (re-seeding) | +0.031 [+0.025, +0.036] | +0.017 [+0.012, +0.023] |
| U-R2 + g − U-R2 (filter) | +0.013 [+0.012, +0.014] | +0.009 [+0.008, +0.011] |
| U-D1 − D1 (walk) | -0.006 [-0.011, -0.001] | -0.007 [-0.016, +0.002] |
| U-R2 + g − V0 | +0.018 [+0.009, +0.027] | +0.017 [+0.006, +0.028] |
| U-R2 + crf − R2 + crf | +0.003 [-0.005, +0.011] | +0.002 [-0.009, +0.015] |
| no gate: U-R2 + g − R2 + g | +0.008 [+0.000, +0.015] | -0.007 [-0.020, +0.005] |
| R2 − D1 (run 66, generation graph) | +0.022 [+0.016, +0.027] | +0.004 [-0.004, +0.012] |
| R2 + g − R2 (run 66, filter) | +0.011 [+0.009, +0.012] | +0.007 [+0.006, +0.008] |

## 3. U-R2 + g − R2 + g by size

- VOC-Sim, small: +0.017 [-0.030, +0.060]
- VOC-Sim, not small: +0.006 [-0.002, +0.013]
- COCO-Cap, small: +0.098 [+0.054, +0.137]
- COCO-Cap, not small: +0.002 [-0.007, +0.012]
