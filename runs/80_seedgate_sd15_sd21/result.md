# Run 80: seed-level gate on SD 1.5 and SD 2.1-base (`PLAN.md`)

Class-macro mIoU at 0.55 with the edge-aware filter (run 66's scorer); differences by paired photo bootstrap (2,000).

## 1. mIoU

| Backbone | Gate | VOC val | COCO, 20 VOC classes | COCO, 60 other classes |
|---|---|---:|---:|---:|
| SD 1.5 | none | 0.650 | 0.508 | 0.482 |
|  | per module | 0.749 | 0.600 | 0.505 |
|  | seed-level | 0.722 | 0.584 | 0.526 |
| SD 2.1-base | none | 0.646 | 0.528 | 0.509 |
|  | per module | 0.711 | 0.586 | 0.521 |
|  | seed-level | 0.687 | 0.570 | 0.520 |
| SDXL (runs 77, 79) | none | 0.550 | 0.409 | 0.378 |
|  | per module | 0.635 | 0.489 | 0.352 |
|  | seed-level | 0.649 | 0.505 | 0.427 |

## 2. Differences [95%]

| Backbone | Difference | VOC val | COCO, 20 VOC classes | COCO, 60 other classes |
|---|---|---|---|---|
| SD 1.5 | per module − none | +0.099 [+0.085, +0.113] | +0.092 [+0.082, +0.102] | +0.022 [+0.011, +0.033] |
|  | seed-level − none | +0.073 [+0.060, +0.086] | +0.076 [+0.067, +0.086] | +0.044 [+0.033, +0.052] |
|  | seed-level − per module | -0.026 [-0.035, -0.018] | -0.016 [-0.020, -0.011] | +0.021 [+0.015, +0.026] |
| SD 2.1-base | per module − none | +0.065 [+0.054, +0.076] | +0.058 [+0.050, +0.066] | +0.012 [+0.003, +0.020] |
|  | seed-level − none | +0.041 [+0.031, +0.052] | +0.042 [+0.034, +0.051] | +0.011 [+0.002, +0.019] |
|  | seed-level − per module | -0.024 [-0.029, -0.018] | -0.016 [-0.019, -0.012] | -0.001 [-0.005, +0.003] |
| SDXL (runs 77, 79) | per module − none | +0.085 [+0.069, +0.101] | +0.080 [+0.069, +0.092] | -0.026 [-0.039, -0.016] |
|  | seed-level − none | +0.099 [+0.087, +0.111] | +0.096 [+0.085, +0.106] | +0.049 [+0.040, +0.059] |
|  | seed-level − per module | +0.014 [+0.001, +0.028] | +0.016 [+0.007, +0.025] | +0.075 [+0.067, +0.086] |
