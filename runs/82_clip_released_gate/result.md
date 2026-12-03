# Run 82: our gate on the released CLIP segmentors (`PLAN.md`)

Run 44's real-photo items. Each method runs as released; **gated** = only the queried class's probability map multiplied by the SD 1.5 low-resolution consensus gate, then the released post-processing. Ungated and gated from the same forward pass. Class-macro mIoU; 95% paired photo bootstrap (2000 samples). Items: PASCAL VOC (20) 1947 (1409 photos), PASCAL Context (59) 22691 (5104 photos), COCO-Object (80) 9816 (4571 photos).

## 1. Gated − ungated

| Method | PASCAL VOC (20) | PASCAL Context (59) | COCO-Object (80) |
|---|---|---|---|
| SCLIP | 0.629 → 0.628: -0.000 [-0.008, +0.008] not resolved | 0.410 → 0.336: -0.074 [-0.077, -0.070] hurts | 0.411 → 0.370: -0.041 [-0.045, -0.036] hurts |
| ClearCLIP | 0.545 → 0.436: -0.109 [-0.125, -0.093] hurts | 0.424 → 0.375: -0.050 [-0.053, -0.046] hurts | 0.383 → 0.315: -0.068 [-0.074, -0.062] hurts |
| NACLIP | 0.677 → 0.634: -0.043 [-0.052, -0.034] hurts | 0.470 → 0.376: -0.094 [-0.099, -0.090] hurts | 0.444 → 0.390: -0.054 [-0.060, -0.048] hurts |
| ProxyCLIP | 0.645 → 0.597: -0.048 [-0.058, -0.037] hurts | 0.459 → 0.368: -0.091 [-0.096, -0.082] hurts | 0.438 → 0.366: -0.071 [-0.078, -0.064] hurts |
| NEGATE (paper Table 2, other capture; reference) | 0.749 | 0.472 | 0.528 |

## 2. Subsets (descriptive)

| Method | Subset | items | ungated | gated | Δ [95%] |
|---|---|---:|---:|---:|---|
| SCLIP | Context, 20 VOC classes | 7925 | 0.561 | 0.520 | -0.042 [-0.046, -0.037] |
| ClearCLIP | Context, 20 VOC classes | 7925 | 0.562 | 0.548 | -0.014 [-0.019, -0.010] |
| NACLIP | Context, 20 VOC classes | 7925 | 0.583 | 0.520 | -0.062 [-0.067, -0.057] |
| ProxyCLIP | Context, 20 VOC classes | 7925 | 0.600 | 0.545 | -0.055 [-0.060, -0.050] |
| SCLIP | Context, other 39 | 14766 | 0.333 | 0.242 | -0.091 [-0.096, -0.085] |
| ClearCLIP | Context, other 39 | 14766 | 0.354 | 0.286 | -0.068 [-0.073, -0.062] |
| NACLIP | Context, other 39 | 14766 | 0.412 | 0.302 | -0.110 [-0.117, -0.105] |
| ProxyCLIP | Context, other 39 | 14766 | 0.387 | 0.278 | -0.109 [-0.117, -0.096] |
| SCLIP | COCO, 20 VOC classes | 5414 | 0.487 | 0.436 | -0.051 [-0.057, -0.044] |
| ClearCLIP | COCO, 20 VOC classes | 5414 | 0.437 | 0.359 | -0.078 [-0.087, -0.068] |
| NACLIP | COCO, 20 VOC classes | 5414 | 0.526 | 0.461 | -0.065 [-0.071, -0.059] |
| ProxyCLIP | COCO, 20 VOC classes | 5414 | 0.474 | 0.378 | -0.096 [-0.104, -0.088] |
| SCLIP | COCO, other 60 | 4402 | 0.386 | 0.348 | -0.037 [-0.043, -0.031] |
| ClearCLIP | COCO, other 60 | 4402 | 0.365 | 0.300 | -0.065 [-0.072, -0.056] |
| NACLIP | COCO, other 60 | 4402 | 0.417 | 0.367 | -0.050 [-0.057, -0.043] |
| ProxyCLIP | COCO, other 60 | 4402 | 0.426 | 0.362 | -0.063 [-0.071, -0.054] |

## 3. Checks

| Method | Column | exact released post-processing (photos) | ungated mIoU, this run | run 44 | items identical to run 44 | mean pixels differing |
|---|---|---|---:|---:|---:|---:|
| SCLIP | PASCAL VOC (20) | 1947/1947 items | 0.629 | 0.629 | 0.124 | 2.45e-04 |
| ClearCLIP | PASCAL VOC (20) | 1947/1947 items | 0.545 | 0.545 | 0.218 | 2.34e-04 |
| NACLIP | PASCAL VOC (20) | 1947/1947 items | 0.677 | 0.677 | 0.067 | 1.94e-04 |
| ProxyCLIP | PASCAL VOC (20) | 1947/1947 items | 0.645 | 0.645 | 0.202 | 9.29e-05 |
| SCLIP | PASCAL Context (59) | 22691/22691 items | 0.410 | 0.410 | 0.244 | 2.52e-04 |
| ClearCLIP | PASCAL Context (59) | 22691/22691 items | 0.424 | 0.424 | 0.292 | 2.24e-04 |
| NACLIP | PASCAL Context (59) | 22691/22691 items | 0.470 | 0.470 | 0.215 | 1.83e-04 |
| ProxyCLIP | PASCAL Context (59) | 22691/22691 items | 0.459 | 0.459 | 0.374 | 1.07e-04 |
| SCLIP | COCO-Object (80) | 9816/9816 items | 0.411 | 0.411 | 0.197 | 1.96e-04 |
| ClearCLIP | COCO-Object (80) | 9816/9816 items | 0.383 | 0.383 | 0.405 | 1.47e-04 |
| NACLIP | COCO-Object (80) | 9816/9816 items | 0.444 | 0.444 | 0.154 | 1.37e-04 |
| ProxyCLIP | COCO-Object (80) | 9816/9816 items | 0.438 | 0.438 | 0.439 | 7.33e-05 |

Items without a gate (G = 1): {'voc': 0, 'context': 0, 'coco': 0}.

Nothing here is promoted into NEGATE; this measures the gate as a plug-in.
