# Run 87: Table 4 extended — generated benchmarks and GoCA on three backbones (`PLAN.md`)

Class-macro mIoU (paired photo / image bootstrap, 50). NEGATE: each backbone's paper settings, read-out R2 + edge-aware filter at 0.55. Generated images are processed as photos (one noised pass), for every backbone. GoCA: class-word adapter, its affinity output, min-max, fixed 0.5 (adapter rule) and 0.55.

## 1. mIoU

| Backbone | Method | VOC val | COCO, VOC classes | COCO, other 60 | VOC-Sim | COCO-Cap |
|---|---|---:|---:|---:|---:|---:|
| SD 1.5 | NEGATE, no gate | 0.919 | 0.028 | — | 0.741 | 0.823 |
| | NEGATE | 0.895 | 0.144 | — | 0.954 | 0.926 |
| | GoCA (0.5) | 0.491 | 0.032 | — | 0.627 | 0.773 |
| | GoCA (0.55) | 0.514 | 0.035 | — | 0.688 | 0.794 |
| SD 2.1-base | NEGATE, no gate | 0.478 | 0.098 | — | 0.721 | 0.546 |
| | NEGATE | 0.413 | 0.165 | — | 0.770 | 0.752 |
| | GoCA (0.5) | 0.730 | 0.024 | — | 0.794 | 0.698 |
| | GoCA (0.55) | 0.710 | 0.028 | — | 0.813 | 0.689 |
| SDXL | NEGATE, no gate | 0.958 | 0.103 | — | 0.762 | 0.660 |
| | NEGATE | 0.900 | 0.122 | — | 0.948 | 0.967 |
| | GoCA (0.5) | 0.676 | 0.061 | — | 0.922 | 0.914 |
| | GoCA (0.55) | 0.799 | 0.074 | — | 0.943 | 0.883 |

## 2. NEGATE gate − none [95%]

| Backbone | VOC val | COCO, VOC classes | COCO, other 60 | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|
| SD 1.5 | -0.024 [-0.033, -0.015] | +0.116 [+0.116, +0.116] | — | +0.213 [+0.112, +0.262] | +0.103 [+0.065, +0.141] |
| SD 2.1-base | -0.064 [-0.125, -0.004] | +0.067 [+0.067, +0.067] | — | +0.049 [+0.004, +0.075] | +0.206 [+0.083, +0.329] |
| SDXL | -0.058 [-0.105, -0.011] | +0.019 [+0.019, +0.019] | — | +0.186 [-0.009, +0.281] | +0.307 [+0.045, +0.570] |

## 3. Checks and references

| Backbone | Column | this run, none / NEGATE | Table 4 source, none / NEGATE |
|---|---|---|---|
| SD 1.5 | VOC val | 0.919 / 0.895 | 0.650 / 0.749 |
| SD 1.5 | COCO, VOC classes | 0.028 / 0.144 | 0.508 / 0.600 |
| SD 2.1-base | VOC val | 0.478 / 0.413 | 0.646 / 0.711 |
| SD 2.1-base | COCO, VOC classes | 0.098 / 0.165 | 0.528 / 0.586 |
| SDXL | VOC val | 0.958 / 0.900 | 0.550 / 0.649 |
| SDXL | COCO, VOC classes | 0.103 / 0.122 | 0.409 / 0.505 |
| SD 1.5, generation route (paper Table 1) | VOC-Sim | — | 0.779 / 0.813 |
| SD 1.5, generation route (paper Table 1) | COCO-Cap | — | 0.678 / 0.744 |
