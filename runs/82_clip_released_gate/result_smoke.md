# Run 82: our gate on the released CLIP segmentors (`PLAN.md`)

Run 44's real-photo items. Each method runs as released; **gated** = only the queried class's probability map multiplied by the SD 1.5 low-resolution consensus gate, then the released post-processing. Ungated and gated from the same forward pass. Class-macro mIoU; 95% paired photo bootstrap (50 samples). Items: PASCAL VOC (20) 6 (5 photos), PASCAL Context (59) 24 (5 photos), COCO-Object (80) 10 (5 photos).

## 1. Gated − ungated

| Method | PASCAL VOC (20) | PASCAL Context (59) | COCO-Object (80) |
|---|---|---|---|
| SCLIP | 0.419 → 0.460: +0.041 [-0.030, +0.108] not resolved | 0.268 → 0.200: -0.069 [-0.101, -0.021] hurts | 0.347 → 0.269: -0.078 [-0.127, -0.050] hurts |
| ClearCLIP | 0.440 → 0.477: +0.037 [-0.071, +0.096] not resolved | 0.245 → 0.181: -0.063 [-0.098, -0.016] hurts | 0.246 → 0.227: -0.019 [-0.096, +0.050] not resolved |
| NACLIP | 0.495 → 0.541: +0.045 [-0.053, +0.105] not resolved | 0.320 → 0.207: -0.113 [-0.176, -0.043] hurts | 0.434 → 0.337: -0.098 [-0.179, -0.057] hurts |
| ProxyCLIP | 0.568 → 0.576: +0.008 [-0.067, +0.055] not resolved | 0.334 → 0.218: -0.116 [-0.146, -0.052] hurts | 0.351 → 0.274: -0.077 [-0.100, -0.021] hurts |
| NEGATE (paper Table 2, other capture; reference) | 0.749 | 0.472 | 0.528 |

## 2. Subsets (descriptive)

| Method | Subset | items | ungated | gated | Δ [95%] |
|---|---|---:|---:|---:|---|
| SCLIP | Context, 20 VOC classes | 7 | 0.223 | 0.165 | -0.058 [-0.078, -0.016] |
| ClearCLIP | Context, 20 VOC classes | 7 | 0.209 | 0.150 | -0.059 [-0.088, -0.017] |
| NACLIP | Context, 20 VOC classes | 7 | 0.258 | 0.161 | -0.097 [-0.230, -0.017] |
| ProxyCLIP | Context, 20 VOC classes | 7 | 0.199 | 0.098 | -0.101 [-0.156, -0.020] |
| SCLIP | Context, other 39 | 17 | 0.286 | 0.213 | -0.073 [-0.109, -0.013] |
| ClearCLIP | Context, other 39 | 17 | 0.258 | 0.193 | -0.065 [-0.109, -0.009] |
| NACLIP | Context, other 39 | 17 | 0.343 | 0.224 | -0.119 [-0.176, -0.023] |
| ProxyCLIP | Context, other 39 | 17 | 0.386 | 0.265 | -0.121 [-0.145, -0.022] |
| SCLIP | COCO, 20 VOC classes | 5 | 0.245 | 0.174 | -0.071 [-0.095, -0.040] |
| ClearCLIP | COCO, 20 VOC classes | 5 | 0.135 | 0.130 | -0.004 [-0.007, +0.000] |
| NACLIP | COCO, 20 VOC classes | 5 | 0.344 | 0.228 | -0.116 [-0.170, -0.057] |
| ProxyCLIP | COCO, 20 VOC classes | 5 | 0.124 | 0.055 | -0.068 [-0.068, +0.000] |
| SCLIP | COCO, other 60 | 5 | 0.423 | 0.340 | -0.083 [-0.146, -0.020] |
| ClearCLIP | COCO, other 60 | 5 | 0.330 | 0.300 | -0.031 [-0.193, +0.130] |
| NACLIP | COCO, other 60 | 5 | 0.502 | 0.418 | -0.084 [-0.194, -0.045] |
| ProxyCLIP | COCO, other 60 | 5 | 0.521 | 0.438 | -0.083 [-0.139, +0.002] |

## 3. Checks

| Method | Column | exact released post-processing (photos) | ungated mIoU, this run | run 44 | items identical to run 44 | mean pixels differing |
|---|---|---|---:|---:|---:|---:|
| SCLIP | PASCAL VOC (20) | 6/6 items | 0.419 | 0.419 | 0.167 | — |
| ClearCLIP | PASCAL VOC (20) | 6/6 items | 0.440 | 0.440 | 0.167 | — |
| NACLIP | PASCAL VOC (20) | 6/6 items | 0.495 | 0.495 | 0.000 | — |
| ProxyCLIP | PASCAL VOC (20) | 6/6 items | 0.568 | 0.568 | 0.167 | — |
| SCLIP | PASCAL Context (59) | 24/24 items | 0.268 | 0.268 | 0.458 | — |
| ClearCLIP | PASCAL Context (59) | 24/24 items | 0.245 | 0.245 | 0.417 | — |
| NACLIP | PASCAL Context (59) | 24/24 items | 0.320 | 0.320 | 0.458 | — |
| ProxyCLIP | PASCAL Context (59) | 24/24 items | 0.334 | 0.334 | 0.417 | — |
| SCLIP | COCO-Object (80) | 10/10 items | 0.347 | 0.347 | 0.000 | — |
| ClearCLIP | COCO-Object (80) | 10/10 items | 0.246 | 0.246 | 0.300 | — |
| NACLIP | COCO-Object (80) | 10/10 items | 0.434 | 0.434 | 0.000 | — |
| ProxyCLIP | COCO-Object (80) | 10/10 items | 0.351 | 0.351 | 0.500 | — |

Items without a gate (G = 1): {'voc': 0, 'context': 0, 'coco': 0}.

Nothing here is promoted into NEGATE; this measures the gate as a plug-in.
