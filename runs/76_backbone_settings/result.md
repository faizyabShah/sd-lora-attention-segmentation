# Run 76 stage C: backbone table with settings per backbone (`PLAN.md`)

Class-macro mIoU at 0.55 with the edge-aware filter (run 66's scorer). Run 76 settings: sd21: t50_px512 · r8-16 · up3, gate C-low; sdxl: t100_px1024 · low|all · first, gate C-low.

## 1. mIoU

| Backbone | Input | Settings | Gate | VOC val | COCO, 20 VOC classes | COCO, 60 other classes | items |
|---|---|---|---|---:|---:|---:|---|
| SD 1.5 | 512 | fixed | none | 0.650 | 0.508 | 0.482 | 1947 / 5414 / 4402 |
| | | | NEGATE | 0.749 | 0.600 | 0.505 | |
| SD 2.1-base | 512 | SD 1.5 settings (run 75) | none | 0.583 | 0.464 | 0.462 | 1947 / 5414 / 4402 |
| | | | NEGATE | 0.715 | 0.579 | 0.492 | |
| SD 2.1-base | t50_px512 | run 76 | none | 0.646 | 0.528 | 0.509 | 1947 / 5414 / 4402 |
| | | | NEGATE | 0.711 | 0.586 | 0.521 | |
| SDXL | 1024 | SD 1.5 settings (run 75) | none | 0.472 | 0.365 | 0.292 | 1947 / 5414 / 4402 |
| | | | NEGATE | 0.490 | 0.365 | 0.235 | |
| SDXL | t100_px1024 | run 76 | none | 0.550 | 0.409 | 0.378 | 1947 / 5414 / 4402 |
| | | | NEGATE | 0.509 | 0.382 | 0.259 | |

## 2. NEGATE − none [95%]

| Backbone | Settings | VOC val | COCO, 20 VOC classes | COCO, 60 other classes |
|---|---|---|---|---|
| SD 1.5 | fixed | +0.099 [+0.085, +0.113] | +0.092 [+0.082, +0.102] | +0.022 [+0.011, +0.033] |
| SD 2.1-base | SD 1.5 settings (run 75) | +0.132 [+0.119, +0.145] | +0.115 [+0.106, +0.124] | +0.030 [+0.018, +0.043] |
| SD 2.1-base | run 76 | +0.065 [+0.054, +0.076] | +0.058 [+0.050, +0.066] | +0.012 [+0.003, +0.020] |
| SDXL | SD 1.5 settings (run 75) | +0.018 [-0.000, +0.034] | -0.000 [-0.012, +0.012] | -0.057 [-0.065, -0.047] |
| SDXL | run 76 | -0.041 [-0.059, -0.023] | -0.026 [-0.038, -0.014] | -0.119 [-0.132, -0.106] |
