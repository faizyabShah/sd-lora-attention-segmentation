# Run 85: the gate inside DiffSegmenter, iSeg and NERVE, and NERVE's walk from NEGATE's seeds (`PLAN.md`)

Run 44's real items; class-macro mIoU; 95% paired photo bootstrap (2000). Gated and ungated come from the same passes. Each method keeps its released read-out (DiffSegmenter: min-max, 0.5; iSeg, NERVE: label map).

## 1. Gated − ungated

| Method | Arm | PASCAL VOC (20) | PASCAL Context (59) | COCO-Object (80) |
|---|---|---|---|---|
| DiffSegmenter | gate on its cross-attention map | 0.658 → 0.688: +0.030 [+0.021, +0.039] helps | 0.433 → 0.475: +0.042 [+0.030, +0.045] helps | 0.500 → 0.528: +0.028 [+0.022, +0.033] helps |
| iSeg | gate on its cross-attention column | 0.705 → 0.717: +0.011 [+0.003, +0.019] helps | 0.401 → 0.416: +0.015 [+0.012, +0.018] helps | 0.476 → 0.484: +0.008 [+0.002, +0.014] helps |
| NERVE | gate on its CLIP map | 0.750 → 0.721: -0.029 [-0.043, -0.015] hurts | 0.501 → 0.431: -0.070 [-0.075, -0.063] hurts | 0.502 → 0.403: -0.100 [-0.113, -0.087] hurts |
| NERVE | gate on its CLIP map, peak-matched | 0.750 → 0.782: +0.033 [+0.025, +0.040] helps | 0.501 → 0.512: +0.011 [+0.009, +0.014] helps | 0.502 → 0.508: +0.005 [+0.001, +0.009] helps |

## 2. Subsets (descriptive, gated − ungated)

| Method | Arm | Subset | items | ungated | gated | Δ [95%] |
|---|---|---|---:|---:|---:|---|
| DiffSegmenter | gate on its cross-attention map | PASCAL Context, 20 VOC classes | 7925 | 0.617 | 0.633 | +0.016 [+0.011, +0.021] |
| DiffSegmenter | gate on its cross-attention map | PASCAL Context, other classes | 14766 | 0.339 | 0.394 | +0.056 [+0.037, +0.060] |
| DiffSegmenter | gate on its cross-attention map | COCO-Object, 20 VOC classes | 5414 | 0.537 | 0.571 | +0.035 [+0.027, +0.042] |
| DiffSegmenter | gate on its cross-attention map | COCO-Object, other classes | 4402 | 0.488 | 0.514 | +0.026 [+0.018, +0.033] |
| iSeg | gate on its cross-attention column | PASCAL Context, 20 VOC classes | 7925 | 0.620 | 0.633 | +0.013 [+0.009, +0.017] |
| iSeg | gate on its cross-attention column | PASCAL Context, other classes | 14766 | 0.289 | 0.305 | +0.016 [+0.012, +0.021] |
| iSeg | gate on its cross-attention column | COCO-Object, 20 VOC classes | 5414 | 0.502 | 0.507 | +0.005 [-0.001, +0.011] |
| iSeg | gate on its cross-attention column | COCO-Object, other classes | 4402 | 0.468 | 0.477 | +0.009 [+0.002, +0.016] |
| NERVE | gate on its CLIP map | PASCAL Context, 20 VOC classes | 7925 | 0.632 | 0.628 | -0.004 [-0.012, +0.003] |
| NERVE | gate on its CLIP map | PASCAL Context, other classes | 14766 | 0.433 | 0.330 | -0.104 [-0.111, -0.094] |
| NERVE | gate on its CLIP map | COCO-Object, 20 VOC classes | 5414 | 0.533 | 0.416 | -0.117 [-0.130, -0.104] |
| NERVE | gate on its CLIP map | COCO-Object, other classes | 4402 | 0.492 | 0.399 | -0.094 [-0.111, -0.078] |
| NERVE | gate on its CLIP map, peak-matched | PASCAL Context, 20 VOC classes | 7925 | 0.632 | 0.670 | +0.038 [+0.035, +0.042] |
| NERVE | gate on its CLIP map, peak-matched | PASCAL Context, other classes | 14766 | 0.433 | 0.431 | -0.002 [-0.005, +0.000] |
| NERVE | gate on its CLIP map, peak-matched | COCO-Object, 20 VOC classes | 5414 | 0.533 | 0.526 | -0.007 [-0.014, +0.001] |
| NERVE | gate on its CLIP map, peak-matched | COCO-Object, other classes | 4402 | 0.492 | 0.502 | +0.009 [+0.004, +0.014] |

## 3. NERVE's walk from NEGATE's seeds (NEGATE's read-out: min-max, 0.55, edge-aware filter)

| Seed → propagation | voc | context | coco |
|---|---:|---:|---:|
| gated seed → NERVE's walk | 0.724 | 0.456 | 0.511 |
| gated seed → NERVE's walk, no filter | 0.730 | 0.456 | 0.515 |
| gated seed → our walk (NEGATE, run 66) | 0.749 | 0.472 | 0.528 |
| ungated seed → NERVE's walk | 0.628 | 0.362 | 0.470 |
| ungated seed → our walk (run 66) | 0.650 | 0.378 | 0.489 |
| NERVE's walk − our walk, gated seed | -0.025 [-0.032, -0.018] | -0.017 [-0.019, -0.014] | -0.018 [-0.022, -0.011] |
| gate gain under NERVE's walk | +0.096 [+0.083, +0.108] | +0.094 [+0.079, +0.098] | +0.041 [+0.033, +0.049] |
| gate gain under our walk | +0.099 [+0.085, +0.113] | +0.094 [+0.078, +0.099] | +0.040 [+0.031, +0.048] |

## 4. Checks

| Method | Column | ungated mIoU, this run | run 44 | photos with an identical label map |
|---|---|---:|---:|---:|
| DiffSegmenter | PASCAL VOC (20) | 0.658 | 0.658 | — |
| iSeg | PASCAL VOC (20) | 0.705 | 0.705 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | PASCAL VOC (20) | 0.750 | 0.750 | 1.000 (mean pixel agreement 1.0000) |

iSeg, PASCAL VOC (20): queried class among TagCLIP's labels for 0.769 of items (others: the gate cannot act).
| DiffSegmenter | PASCAL Context (59) | 0.433 | 0.433 | — |
| iSeg | PASCAL Context (59) | 0.401 | 0.401 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | PASCAL Context (59) | 0.501 | 0.501 | 1.000 (mean pixel agreement 1.0000) |

iSeg, PASCAL Context (59): queried class among TagCLIP's labels for 0.490 of items (others: the gate cannot act).
| DiffSegmenter | COCO-Object (80) | 0.500 | 0.500 | — |
| iSeg | COCO-Object (80) | 0.476 | 0.476 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | COCO-Object (80) | 0.502 | 0.502 | 1.000 (mean pixel agreement 1.0000) |

iSeg, COCO-Object (80): queried class among TagCLIP's labels for 0.527 of items (others: the gate cannot act).
