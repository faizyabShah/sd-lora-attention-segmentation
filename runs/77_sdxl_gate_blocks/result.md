# Run 77: SDXL gate from many blocks, benchmark rows (`PLAN.md`)

Class-macro mIoU at 0.55 with the edge-aware filter (run 66's scorer); paired photo bootstrap for NEGATE − none.

## 1. mIoU

| Backbone | Settings | Gate | VOC val | COCO, 20 VOC classes | COCO, 60 other classes |
|---|---|---|---:|---:|---:|
| SD 1.5 | fixed (paper) | none | 0.650 | 0.508 | 0.482 |
| | | NEGATE | 0.749 | 0.600 | 0.505 |
| SD 2.1-base | own settings (run 76) | none | 0.646 | 0.528 | 0.509 |
| | | NEGATE | 0.711 | 0.586 | 0.521 |
| SDXL | SD 1.5 settings (run 75) | none | 0.472 | 0.365 | 0.292 |
| | | NEGATE | 0.490 | 0.365 | 0.235 |
| SDXL | own settings, first-block gate (run 76) | none | 0.550 | 0.409 | 0.378 |
| | | NEGATE | 0.509 | 0.382 | 0.259 |
| SDXL | own settings, gate T5 (run 77) | none | 0.550 | 0.409 | 0.378 |
| | | NEGATE | 0.635 | 0.489 | 0.352 |

## 2. NEGATE − none [95%]

| Backbone | Settings | VOC val | COCO, 20 VOC classes | COCO, 60 other classes |
|---|---|---|---|---|
| SD 1.5 | fixed (paper) | +0.099 [+0.085, +0.113] | +0.092 [+0.082, +0.102] | +0.022 [+0.011, +0.033] |
| SD 2.1-base | own settings (run 76) | +0.065 [+0.054, +0.076] | +0.058 [+0.050, +0.066] | +0.012 [+0.003, +0.020] |
| SDXL | SD 1.5 settings (run 75) | +0.018 [-0.000, +0.034] | -0.000 [-0.012, +0.012] | -0.057 [-0.065, -0.047] |
| SDXL | own settings, first-block gate (run 76) | -0.041 [-0.059, -0.023] | -0.026 [-0.038, -0.014] | -0.119 [-0.132, -0.106] |
| SDXL | own settings, gate T5 (run 77) | +0.085 [+0.069, +0.101] | +0.080 [+0.069, +0.092] | -0.026 [-0.039, -0.016] |
