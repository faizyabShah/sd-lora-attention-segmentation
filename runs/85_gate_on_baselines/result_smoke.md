# Run 85: the gate inside DiffSegmenter, iSeg and NERVE, and NERVE's walk from NEGATE's seeds (`PLAN.md`)

Run 44's real items; class-macro mIoU; 95% paired photo bootstrap (50). Gated and ungated come from the same passes. Each method keeps its released read-out (DiffSegmenter: min-max, 0.5; iSeg, NERVE: label map).

## 1. Gated − ungated

| Method | Arm | PASCAL VOC (20) | PASCAL Context (59) | COCO-Object (80) |
|---|---|---|---|---|
| DiffSegmenter | gate on its cross-attention map | 0.789 → 0.894: +0.105 [-0.030, +0.239] not resolved | 0.377 → 0.105: -0.272 [-0.272, -0.272] hurts | 0.114 → 0.137: +0.023 [+0.023, +0.023] helps |
| iSeg | gate on its cross-attention column | 0.827 → 0.892: +0.065 [+0.059, +0.071] helps | 0.176 → 0.174: -0.002 [-0.008, +0.002] not resolved | 0.273 → 0.272: -0.001 [-0.001, +0.001] not resolved |
| NERVE | gate on its CLIP map | 0.872 → 0.449: -0.422 [-0.970, +0.125] not resolved | 0.132 → 0.175: +0.043 [+0.026, +0.056] helps | 0.377 → 0.022: -0.355 [-0.421, +0.000] not resolved |
| NERVE | gate on its CLIP map, peak-matched | 0.872 → 0.934: +0.062 [-0.001, +0.125] not resolved | 0.132 → 0.147: +0.015 [+0.012, +0.017] helps | 0.377 → 0.371: -0.005 [-0.011, +0.000] not resolved |

## 2. Subsets (descriptive, gated − ungated)

| Method | Arm | Subset | items | ungated | gated | Δ [95%] |
|---|---|---|---:|---:|---:|---|
| DiffSegmenter | gate on its cross-attention map | PASCAL Context, 20 VOC classes | 2 | 0.377 | 0.105 | -0.272 [-0.272, -0.272] |
| DiffSegmenter | gate on its cross-attention map | COCO-Object, 20 VOC classes | 2 | 0.114 | 0.137 | +0.023 [+0.023, +0.023] |
| iSeg | gate on its cross-attention column | PASCAL Context, 20 VOC classes | 3 | 0.411 | 0.406 | -0.005 [-0.012, +0.008] |
| iSeg | gate on its cross-attention column | PASCAL Context, other classes | 4 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| iSeg | gate on its cross-attention column | COCO-Object, 20 VOC classes | 3 | 0.150 | 0.149 | -0.001 [-0.001, -0.001] |
| iSeg | gate on its cross-attention column | COCO-Object, other classes | 2 | 0.456 | 0.457 | +0.001 [+0.000, +0.001] |
| NERVE | gate on its CLIP map | PASCAL Context, 20 VOC classes | 3 | 0.308 | 0.408 | +0.101 [+0.038, +0.225] |
| NERVE | gate on its CLIP map | PASCAL Context, other classes | 4 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| NERVE | gate on its CLIP map | COCO-Object, 20 VOC classes | 2 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| NERVE | gate on its CLIP map | COCO-Object, other classes | 3 | 0.565 | 0.033 | -0.532 [-0.631, +0.000] |
| NERVE | gate on its CLIP map, peak-matched | PASCAL Context, 20 VOC classes | 3 | 0.308 | 0.342 | +0.035 [+0.018, +0.067] |
| NERVE | gate on its CLIP map, peak-matched | PASCAL Context, other classes | 4 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| NERVE | gate on its CLIP map, peak-matched | COCO-Object, 20 VOC classes | 2 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| NERVE | gate on its CLIP map, peak-matched | COCO-Object, other classes | 3 | 0.565 | 0.557 | -0.008 [-0.017, +0.000] |

## 3. NERVE's walk from NEGATE's seeds (NEGATE's read-out: min-max, 0.55, edge-aware filter)

| Seed → propagation | voc | context | coco |
|---|---:|---:|---:|
| gated seed → NERVE's walk | 0.899 | 0.188 | 0.561 |
| gated seed → NERVE's walk, no filter | 0.909 | 0.193 | 0.581 |
| gated seed → our walk (NEGATE, run 66) | 0.895 | 0.201 | 0.574 |
| ungated seed → NERVE's walk | 0.884 | 0.224 | 0.497 |
| ungated seed → our walk (run 66) | 0.919 | 0.209 | 0.439 |
| NERVE's walk − our walk, gated seed | +0.004 [-0.000, +0.007] | -0.013 [-0.057, +0.045] | -0.013 [-0.015, +0.001] |
| gate gain under NERVE's walk | +0.015 [-0.024, +0.054] | -0.036 [-0.055, -0.021] | +0.064 [+0.032, +0.168] |
| gate gain under our walk | -0.024 [-0.033, -0.015] | -0.007 [-0.099, +0.061] | +0.134 [+0.134, +0.254] |

## 4. Checks

| Method | Column | ungated mIoU, this run | run 44 | photos with an identical label map |
|---|---|---:|---:|---:|
| DiffSegmenter | PASCAL VOC (20) | 0.789 | 0.789 | — |
| iSeg | PASCAL VOC (20) | 0.827 | 0.827 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | PASCAL VOC (20) | 0.872 | 0.872 | 1.000 (mean pixel agreement 1.0000) |

iSeg, PASCAL VOC (20): queried class among TagCLIP's labels for 1.000 of items (others: the gate cannot act).
| DiffSegmenter | PASCAL Context (59) | 0.377 | 0.377 | — |
| iSeg | PASCAL Context (59) | 0.176 | 0.176 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | PASCAL Context (59) | 0.132 | 0.132 | 1.000 (mean pixel agreement 1.0000) |

iSeg, PASCAL Context (59): queried class among TagCLIP's labels for 0.286 of items (others: the gate cannot act).
| DiffSegmenter | COCO-Object (80) | 0.114 | 0.114 | — |
| iSeg | COCO-Object (80) | 0.273 | 0.273 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | COCO-Object (80) | 0.377 | 0.377 | 1.000 (mean pixel agreement 1.0000) |

iSeg, COCO-Object (80): queried class among TagCLIP's labels for 0.400 of items (others: the gate cannot act).
