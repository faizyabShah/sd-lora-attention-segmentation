# Run 87: Table 4 extended — generated benchmarks and GoCA on three backbones (`PLAN.md`)

Class-macro mIoU (paired photo / image bootstrap, 2000). NEGATE: each backbone's paper settings, read-out R2 + edge-aware filter at 0.55. Generated images are processed as photos (one noised pass), for every backbone. GoCA: class-word adapter, its affinity output, min-max, fixed 0.5 (adapter rule) and 0.55.

## 1. mIoU

| Backbone | Method | VOC val | COCO, VOC classes | COCO, other 60 | VOC-Sim | COCO-Cap |
|---|---|---:|---:|---:|---:|---:|
| SD 1.5 | NEGATE, no gate | 0.650 | 0.508 | 0.482 | 0.707 | 0.658 |
| | NEGATE | 0.749 | 0.600 | 0.505 | 0.798 | 0.735 |
| | GoCA (0.5) | 0.398 | 0.278 | 0.201 | 0.668 | 0.450 |
| | GoCA (0.55) | 0.432 | 0.302 | 0.221 | 0.689 | 0.481 |
| SD 2.1-base | NEGATE, no gate | 0.646 | 0.528 | 0.509 | 0.698 | 0.648 |
| | NEGATE | 0.711 | 0.586 | 0.521 | 0.756 | 0.700 |
| | GoCA (0.5) | 0.541 | 0.393 | 0.310 | 0.710 | 0.540 |
| | GoCA (0.55) | 0.573 | 0.429 | 0.343 | 0.720 | 0.571 |
| SDXL | NEGATE, no gate | 0.550 | 0.409 | 0.378 | 0.687 | 0.547 |
| | NEGATE | 0.649 | 0.505 | 0.427 | 0.784 | 0.667 |
| | GoCA (0.5) | 0.576 | 0.410 | 0.329 | 0.786 | 0.604 |
| | GoCA (0.55) | 0.586 | 0.422 | 0.349 | 0.769 | 0.603 |

## 2. NEGATE gate − none [95%]

| Backbone | VOC val | COCO, VOC classes | COCO, other 60 | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|
| SD 1.5 | +0.099 [+0.085, +0.113] | +0.092 [+0.082, +0.102] | +0.022 [+0.011, +0.033] | +0.091 [+0.073, +0.108] | +0.077 [+0.057, +0.095] |
| SD 2.1-base | +0.065 [+0.054, +0.076] | +0.058 [+0.050, +0.066] | +0.012 [+0.003, +0.020] | +0.058 [+0.042, +0.073] | +0.052 [+0.033, +0.070] |
| SDXL | +0.099 [+0.087, +0.111] | +0.096 [+0.085, +0.106] | +0.049 [+0.040, +0.059] | +0.097 [+0.076, +0.116] | +0.119 [+0.099, +0.140] |

## 3. Checks and references

| Backbone | Column | this run, none / NEGATE | Table 4 source, none / NEGATE |
|---|---|---|---|
| SD 1.5 | VOC val | 0.650 / 0.749 | 0.650 / 0.749 |
| SD 1.5 | COCO, VOC classes | 0.508 / 0.600 | 0.508 / 0.600 |
| SD 1.5 | COCO, other 60 | 0.482 / 0.505 | 0.482 / 0.505 |
| SD 2.1-base | VOC val | 0.646 / 0.711 | 0.646 / 0.711 |
| SD 2.1-base | COCO, VOC classes | 0.528 / 0.586 | 0.528 / 0.586 |
| SD 2.1-base | COCO, other 60 | 0.509 / 0.521 | 0.509 / 0.521 |
| SDXL | VOC val | 0.550 / 0.649 | 0.550 / 0.649 |
| SDXL | COCO, VOC classes | 0.409 / 0.505 | 0.409 / 0.505 |
| SDXL | COCO, other 60 | 0.378 / 0.427 | 0.378 / 0.427 |
| SD 1.5, generation route (paper Table 1) | VOC-Sim | — | 0.779 / 0.813 |
| SD 1.5, generation route (paper Table 1) | COCO-Cap | — | 0.678 / 0.744 |
