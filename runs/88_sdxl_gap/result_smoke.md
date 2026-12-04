# Run 88: why SDXL is lower — seed backbone x walk-graph backbone (`PLAN.md`)

Class-macro mIoU, R2 + edge-aware filter at 0.55 (paired bootstrap, 50). Every seed is walked on every backbone's graph in one capture per graph.

## 1n. mIoU, seeds no gate

| Seed backbone | Graph backbone | VOC val | COCO-Object | VOC-Sim | COCO-Cap |
|---|---|---:|---:|---:|---:|
| SD 1.5 | SD 1.5 | 0.919 | 0.028 | 0.741 | 0.823 |
| SD 1.5 | SD 2.1-base | 0.885 | 0.033 | 0.681 | 0.838 |
| SD 1.5 | SDXL | 0.905 | 0.031 | 0.737 | 0.871 |
| SD 2.1-base | SD 1.5 | 0.502 | 0.096 | 0.762 | 0.545 |
| SD 2.1-base | SD 2.1-base | 0.478 | 0.098 | 0.721 | 0.546 |
| SD 2.1-base | SDXL | 0.501 | 0.098 | 0.736 | 0.565 |
| SDXL | SD 1.5 | 0.946 | 0.146 | 0.775 | 0.755 |
| SDXL | SD 2.1-base | 0.941 | 0.125 | 0.736 | 0.581 |
| SDXL | SDXL | 0.958 | 0.103 | 0.762 | 0.660 |
## 1g. mIoU, seeds gate (each backbone's own NEGATE gate)

| Seed backbone | Graph backbone | VOC val | COCO-Object | VOC-Sim | COCO-Cap |
|---|---|---:|---:|---:|---:|
| SD 1.5 | SD 1.5 | 0.895 | 0.144 | 0.954 | 0.926 |
| SD 1.5 | SD 2.1-base | 0.895 | 0.143 | 0.930 | 0.939 |
| SD 1.5 | SDXL | 0.886 | 0.126 | 0.950 | 0.944 |
| SD 2.1-base | SD 1.5 | 0.406 | 0.155 | 0.931 | 0.739 |
| SD 2.1-base | SD 2.1-base | 0.413 | 0.165 | 0.770 | 0.752 |
| SD 2.1-base | SDXL | 0.416 | 0.154 | 0.928 | 0.735 |
| SDXL | SD 1.5 | 0.886 | 0.118 | 0.941 | 0.956 |
| SDXL | SD 2.1-base | 0.902 | 0.135 | 0.943 | 0.969 |
| SDXL | SDXL | 0.900 | 0.122 | 0.948 | 0.967 |

## 2. Contrasts [95%] (R2 + filter, no gate)

| Contrast | VOC val | COCO-Object | VOC-Sim | COCO-Cap |
|---|---|---|---|---|
| SDXL seed − SD 1.5 seed, both on the SD 1.5 graph | +0.027 [-0.003, +0.056] | +0.118 [+0.118, +0.118] | +0.034 [-0.011, +0.120] | -0.069 [-0.216, +0.078] |
| SDXL seed − SD 1.5 seed, both on the SDXL graph | +0.053 [+0.010, +0.096] | +0.072 [+0.072, +0.072] | +0.025 [-0.024, +0.123] | -0.211 [-0.379, -0.043] |
| SDXL graph − SD 1.5 graph, SD 1.5 seed | -0.015 [-0.039, +0.010] | +0.003 [+0.003, +0.003] | -0.004 [-0.007, +0.002] | +0.047 [-0.015, +0.110] |
| SDXL graph − SD 1.5 graph, SDXL seed | +0.012 [-0.000, +0.023] | -0.043 [-0.043, -0.043] | -0.014 [-0.020, +0.004] | -0.095 [-0.179, -0.012] |

## 3. Seed diagnostics (64 x 64, class-macro means)

| Backbone | Quantity | VOC val | COCO-Object | VOC-Sim | COCO-Cap |
|---|---|---:|---:|---:|---:|
| SD 1.5 | seed AUROC, no gate | 0.925 | 0.753 | 0.977 | 0.980 |
| SD 1.5 | seed AUROC, gate | 0.960 | 0.902 | 0.985 | 0.988 |
| SD 1.5 | seed mass on the object, no gate | 0.530 | 0.021 | 0.474 | 0.550 |
| SD 1.5 | seed mass on the object, gate | 0.627 | 0.034 | 0.586 | 0.650 |
| SD 1.5 | mean word probability (raw) | 0.013 | 0.006 | 0.008 | 0.014 |
| SD 2.1-base | seed AUROC, no gate | 0.880 | 0.985 | 0.976 | 0.978 |
| SD 2.1-base | seed AUROC, gate | 0.882 | 0.993 | 0.987 | 0.980 |
| SD 2.1-base | seed mass on the object, no gate | 0.553 | 0.037 | 0.523 | 0.628 |
| SD 2.1-base | seed mass on the object, gate | 0.607 | 0.051 | 0.623 | 0.675 |
| SD 2.1-base | mean word probability (raw) | 0.007 | 0.003 | 0.003 | 0.011 |
| SDXL | seed AUROC, no gate | 0.951 | 0.890 | 0.977 | 0.984 |
| SDXL | seed AUROC, gate | 0.964 | 0.962 | 0.985 | 0.993 |
| SDXL | seed mass on the object, no gate | 0.533 | 0.025 | 0.387 | 0.599 |
| SDXL | seed mass on the object, gate | 0.656 | 0.041 | 0.551 | 0.702 |
| SDXL | mean word probability (raw) | 0.121 | 0.113 | 0.129 | 0.111 |

## 4. Threshold: own pipeline at 0.55 vs the best single threshold per column (in-sample oracle, diagnostic)

| Backbone | Gate | VOC val | COCO-Object | VOC-Sim | COCO-Cap |
|---|---|---|---|---|---|
| SD 1.5 | no | 0.919 / 0.919 at 0.55 | 0.028 / 0.028 at 0.57 | 0.741 / 0.896 at 0.38 | 0.823 / 0.851 at 0.47 |
| SD 1.5 | yes | 0.895 / 0.899 at 0.62 | 0.144 / 0.148 at 0.68 | 0.954 / 0.957 at 0.57 | 0.926 / 0.934 at 0.65 |
| SD 2.1-base | no | 0.478 / 0.778 at 0.33 | 0.098 / 0.114 at 0.70 | 0.721 / 0.836 at 0.33 | 0.546 / 0.714 at 0.30 |
| SD 2.1-base | yes | 0.413 / 0.655 at 0.30 | 0.165 / 0.188 at 0.70 | 0.770 / 0.877 at 0.35 | 0.752 / 0.803 at 0.30 |
| SDXL | no | 0.958 / 0.959 at 0.53 | 0.103 / 0.132 at 0.70 | 0.762 / 0.841 at 0.35 | 0.660 / 0.910 at 0.33 |
| SDXL | yes | 0.900 / 0.928 at 0.42 | 0.122 / 0.141 at 0.70 | 0.948 / 0.960 at 0.62 | 0.967 / 0.968 at 0.53 |
