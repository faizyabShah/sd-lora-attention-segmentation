# Run 115 (run 85 repeated with the run 94 gate): the gate inside DiffSegmenter, iSeg and NERVE, and NERVE's walk from NEGATE's seeds (`PLAN.md`)

Run 44's real items; class-macro mIoU; 95% paired photo bootstrap (2000). Gated and ungated come from the same passes. Each method keeps its released read-out (DiffSegmenter: min-max, 0.5; iSeg, NERVE: label map).

## 1. Gated − ungated

| Method | Arm | PASCAL VOC (20) | PASCAL Context (59) | COCO-Object (80) |
|---|---|---|---|---|
| DiffSegmenter | gate on its cross-attention map | 0.658 → 0.682: +0.024 [+0.015, +0.034] helps | 0.433 → 0.495: +0.062 [+0.050, +0.065] helps | 0.500 → 0.530: +0.030 [+0.024, +0.036] helps |
| iSeg | gate on its cross-attention column | 0.705 → 0.717: +0.012 [+0.003, +0.020] helps | 0.401 → 0.419: +0.018 [+0.015, +0.021] helps | 0.476 → 0.485: +0.009 [+0.003, +0.014] helps |
| NERVE | gate on its CLIP map | 0.750 → 0.744: -0.005 [-0.017, +0.006] not resolved | 0.501 → 0.461: -0.039 [-0.044, -0.034] hurts | 0.502 → 0.435: -0.067 [-0.080, -0.055] hurts |
| NERVE | gate on its CLIP map, peak-matched | 0.750 → 0.783: +0.033 [+0.026, +0.041] helps | 0.501 → 0.512: +0.011 [+0.009, +0.014] helps | 0.502 → 0.511: +0.008 [+0.003, +0.012] helps |

## 2. Subsets (descriptive, gated − ungated)

| Method | Arm | Subset | items | ungated | gated | Δ [95%] |
|---|---|---|---:|---:|---:|---|
| DiffSegmenter | gate on its cross-attention map | PASCAL Context, 20 VOC classes | 7925 | 0.617 | 0.632 | +0.015 [+0.010, +0.020] |
| DiffSegmenter | gate on its cross-attention map | PASCAL Context, other classes | 14766 | 0.339 | 0.425 | +0.086 [+0.069, +0.091] |
| DiffSegmenter | gate on its cross-attention map | COCO-Object, 20 VOC classes | 5414 | 0.537 | 0.573 | +0.036 [+0.029, +0.044] |
| DiffSegmenter | gate on its cross-attention map | COCO-Object, other classes | 4402 | 0.488 | 0.516 | +0.028 [+0.019, +0.035] |
| iSeg | gate on its cross-attention column | PASCAL Context, 20 VOC classes | 7925 | 0.620 | 0.631 | +0.012 [+0.008, +0.016] |
| iSeg | gate on its cross-attention column | PASCAL Context, other classes | 14766 | 0.289 | 0.310 | +0.021 [+0.017, +0.026] |
| iSeg | gate on its cross-attention column | COCO-Object, 20 VOC classes | 5414 | 0.502 | 0.507 | +0.005 [-0.000, +0.011] |
| iSeg | gate on its cross-attention column | COCO-Object, other classes | 4402 | 0.468 | 0.478 | +0.010 [+0.003, +0.016] |
| NERVE | gate on its CLIP map | PASCAL Context, 20 VOC classes | 7925 | 0.632 | 0.640 | +0.008 [+0.001, +0.015] |
| NERVE | gate on its CLIP map | PASCAL Context, other classes | 14766 | 0.433 | 0.370 | -0.064 [-0.070, -0.057] |
| NERVE | gate on its CLIP map | COCO-Object, 20 VOC classes | 5414 | 0.533 | 0.460 | -0.073 [-0.084, -0.060] |
| NERVE | gate on its CLIP map | COCO-Object, other classes | 4402 | 0.492 | 0.427 | -0.065 [-0.082, -0.049] |
| NERVE | gate on its CLIP map, peak-matched | PASCAL Context, 20 VOC classes | 7925 | 0.632 | 0.670 | +0.037 [+0.034, +0.041] |
| NERVE | gate on its CLIP map, peak-matched | PASCAL Context, other classes | 14766 | 0.433 | 0.431 | -0.002 [-0.005, +0.001] |
| NERVE | gate on its CLIP map, peak-matched | COCO-Object, 20 VOC classes | 5414 | 0.533 | 0.528 | -0.005 [-0.012, +0.003] |
| NERVE | gate on its CLIP map, peak-matched | COCO-Object, other classes | 4402 | 0.492 | 0.505 | +0.013 [+0.006, +0.018] |

## 3. NERVE's walk from NEGATE's seeds (NEGATE's read-out: min-max, 0.55, edge-aware filter)

| Seed → propagation | voc | context | coco |
|---|---:|---:|---:|
| gated seed → NERVE's walk | 0.730 | 0.493 | 0.519 |
| gated seed → NERVE's walk, no filter | 0.737 | 0.494 | 0.524 |
| gated seed → our walk (NEGATE, run 66) | 0.753 | 0.507 | 0.532 |
| ungated seed → NERVE's walk | 0.628 | 0.362 | 0.470 |
| ungated seed → our walk (run 66) | 0.649 | 0.377 | 0.483 |
| NERVE's walk − our walk, gated seed | -0.022 [-0.029, -0.017] | -0.015 [-0.017, -0.012] | -0.013 [-0.017, -0.007] |
| gate gain under NERVE's walk | +0.102 [+0.089, +0.115] | +0.131 [+0.117, +0.135] | +0.050 [+0.042, +0.058] |
| gate gain under our walk | +0.104 [+0.091, +0.118] | +0.130 [+0.115, +0.135] | +0.049 [+0.040, +0.058] |

## 4. Checks

| Method | Column | ungated mIoU, this run | run 44 | photos with an identical label map |
|---|---|---:|---:|---:|
| DiffSegmenter | PASCAL VOC (20) | 0.658 | 0.658 | — |
| iSeg | PASCAL VOC (20) | 0.705 | 0.705 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | PASCAL VOC (20) | 0.750 | 0.750 | 0.045 (mean pixel agreement 0.9994) |

iSeg, PASCAL VOC (20): queried class among TagCLIP's labels for 0.769 of items (others: the gate cannot act).
| DiffSegmenter | PASCAL Context (59) | 0.433 | 0.433 | — |
| iSeg | PASCAL Context (59) | 0.401 | 0.401 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | PASCAL Context (59) | 0.501 | 0.501 | 0.670 (mean pixel agreement 0.9997) |

iSeg, PASCAL Context (59): queried class among TagCLIP's labels for 0.490 of items (others: the gate cannot act).
| DiffSegmenter | COCO-Object (80) | 0.500 | 0.500 | — |
| iSeg | COCO-Object (80) | 0.476 | 0.476 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | COCO-Object (80) | 0.502 | 0.502 | 0.060 (mean pixel agreement 0.9997) |

iSeg, COCO-Object (80): queried class among TagCLIP's labels for 0.527 of items (others: the gate cannot act).
