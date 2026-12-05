# Run 88: why SDXL is lower — seed backbone x walk-graph backbone (`PLAN.md`)

Class-macro mIoU, R2 + edge-aware filter at 0.55 (paired bootstrap, 2000). Every seed is walked on every backbone's graph in one capture per graph.

## 1n. mIoU, seeds no gate

| Seed backbone | Graph backbone | VOC val | COCO-Object | VOC-Sim | COCO-Cap |
|---|---|---:|---:|---:|---:|
| SD 1.5 | SD 1.5 | 0.650 | 0.489 | 0.707 | 0.658 |
| SD 1.5 | SD 2.1-base | 0.641 | 0.495 | 0.695 | 0.648 |
| SD 1.5 | SDXL | 0.632 | 0.486 | 0.704 | 0.655 |
| SD 2.1-base | SD 1.5 | 0.652 | 0.511 | 0.708 | 0.651 |
| SD 2.1-base | SD 2.1-base | 0.646 | 0.514 | 0.698 | 0.648 |
| SD 2.1-base | SDXL | 0.641 | 0.508 | 0.704 | 0.652 |
| SDXL | SD 1.5 | 0.569 | 0.390 | 0.697 | 0.562 |
| SDXL | SD 2.1-base | 0.564 | 0.392 | 0.689 | 0.556 |
| SDXL | SDXL | 0.550 | 0.386 | 0.687 | 0.547 |
## 1g. mIoU, seeds gate (each backbone's own NEGATE gate)

| Seed backbone | Graph backbone | VOC val | COCO-Object | VOC-Sim | COCO-Cap |
|---|---|---:|---:|---:|---:|
| SD 1.5 | SD 1.5 | 0.749 | 0.528 | 0.798 | 0.735 |
| SD 1.5 | SD 2.1-base | 0.748 | 0.537 | 0.793 | 0.734 |
| SD 1.5 | SDXL | 0.740 | 0.526 | 0.795 | 0.737 |
| SD 2.1-base | SD 1.5 | 0.715 | 0.533 | 0.763 | 0.704 |
| SD 2.1-base | SD 2.1-base | 0.711 | 0.537 | 0.756 | 0.700 |
| SD 2.1-base | SDXL | 0.704 | 0.532 | 0.758 | 0.704 |
| SDXL | SD 1.5 | 0.662 | 0.449 | 0.795 | 0.669 |
| SDXL | SD 2.1-base | 0.661 | 0.453 | 0.787 | 0.665 |
| SDXL | SDXL | 0.649 | 0.447 | 0.784 | 0.667 |

## 2. Contrasts [95%] (R2 + filter, no gate)

| Contrast | VOC val | COCO-Object | VOC-Sim | COCO-Cap |
|---|---|---|---|---|
| SDXL seed − SD 1.5 seed, both on the SD 1.5 graph | -0.081 [-0.095, -0.065] | -0.099 [-0.109, -0.090] | -0.010 [-0.030, +0.011] | -0.096 [-0.123, -0.070] |
| SDXL seed − SD 1.5 seed, both on the SDXL graph | -0.082 [-0.097, -0.067] | -0.100 [-0.111, -0.091] | -0.017 [-0.038, +0.004] | -0.107 [-0.136, -0.078] |
| SDXL graph − SD 1.5 graph, SD 1.5 seed | -0.017 [-0.025, -0.010] | -0.003 [-0.007, +0.001] | -0.003 [-0.010, +0.004] | -0.004 [-0.013, +0.006] |
| SDXL graph − SD 1.5 graph, SDXL seed | -0.019 [-0.026, -0.012] | -0.004 [-0.007, -0.001] | -0.010 [-0.018, -0.003] | -0.015 [-0.022, -0.007] |

## 3. Seed diagnostics (64 x 64, class-macro means)

| Backbone | Quantity | VOC val | COCO-Object | VOC-Sim | COCO-Cap |
|---|---|---:|---:|---:|---:|
| SD 1.5 | seed AUROC, no gate | 0.933 | 0.925 | 0.938 | 0.933 |
| SD 1.5 | seed AUROC, gate | 0.967 | 0.948 | 0.955 | 0.959 |
| SD 1.5 | seed mass on the object, no gate | 0.343 | 0.252 | 0.616 | 0.452 |
| SD 1.5 | seed mass on the object, gate | 0.427 | 0.314 | 0.685 | 0.545 |
| SD 1.5 | mean word probability (raw) | 0.012 | 0.013 | 0.014 | 0.012 |
| SD 2.1-base | seed AUROC, no gate | 0.946 | 0.937 | 0.930 | 0.935 |
| SD 2.1-base | seed AUROC, gate | 0.968 | 0.951 | 0.948 | 0.954 |
| SD 2.1-base | seed mass on the object, no gate | 0.406 | 0.302 | 0.653 | 0.509 |
| SD 2.1-base | seed mass on the object, gate | 0.455 | 0.337 | 0.698 | 0.564 |
| SD 2.1-base | mean word probability (raw) | 0.007 | 0.007 | 0.009 | 0.007 |
| SDXL | seed AUROC, no gate | 0.910 | 0.892 | 0.947 | 0.897 |
| SDXL | seed AUROC, gate | 0.949 | 0.921 | 0.964 | 0.941 |
| SDXL | seed mass on the object, no gate | 0.330 | 0.223 | 0.598 | 0.423 |
| SDXL | seed mass on the object, gate | 0.444 | 0.303 | 0.729 | 0.554 |
| SDXL | mean word probability (raw) | 0.118 | 0.128 | 0.123 | 0.120 |

## 4. Threshold: own pipeline at 0.55 vs the best single threshold per column (in-sample oracle, diagnostic)

| Backbone | Gate | VOC val | COCO-Object | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|
| SD 1.5 | no | 0.650 / 0.652 at 0.47 | 0.489 / 0.489 at 0.55 | 0.707 / 0.746 at 0.30 | 0.658 / 0.663 at 0.47 |
| SD 1.5 | yes | 0.749 / 0.749 at 0.53 | 0.528 / 0.528 at 0.55 | 0.798 / 0.798 at 0.55 | 0.735 / 0.735 at 0.55 |
| SD 2.1-base | no | 0.646 / 0.656 at 0.42 | 0.514 / 0.514 at 0.53 | 0.698 / 0.737 at 0.30 | 0.648 / 0.653 at 0.47 |
| SD 2.1-base | yes | 0.711 / 0.717 at 0.47 | 0.537 / 0.538 at 0.53 | 0.756 / 0.766 at 0.35 | 0.700 / 0.706 at 0.47 |
| SDXL | no | 0.550 / 0.560 at 0.42 | 0.386 / 0.386 at 0.55 | 0.687 / 0.746 at 0.30 | 0.547 / 0.568 at 0.38 |
| SDXL | yes | 0.649 / 0.655 at 0.45 | 0.447 / 0.447 at 0.55 | 0.784 / 0.796 at 0.40 | 0.667 / 0.670 at 0.47 |
