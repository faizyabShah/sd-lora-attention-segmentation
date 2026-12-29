# Run 85: the gate inside DiffSegmenter, iSeg and NERVE, and NERVE's walk from NEGATE's seeds (`PLAN.md`)

Run 44's real items; class-macro mIoU; 95% paired photo bootstrap (2000). Gated and ungated come from the same passes. Each method keeps its released read-out (DiffSegmenter: min-max, 0.5; iSeg, NERVE: label map).

## 1. Gated − ungated

| Method | Arm | PASCAL VOC (20) | PASCAL Context (59) | COCO-Object (80) |
|---|---|---|---|---|
| DiffSegmenter | gate on its cross-attention map | 0.658 → 0.676: +0.018 [+0.008, +0.028] helps | 0.433 → 0.492: +0.059 [+0.047, +0.062] helps | 0.500 → 0.531: +0.031 [+0.023, +0.037] helps |
| iSeg | gate on its cross-attention column | 0.705 → 0.718: +0.013 [+0.005, +0.020] helps | 0.401 → 0.416: +0.015 [+0.012, +0.019] helps | 0.476 → 0.486: +0.009 [+0.004, +0.014] helps |
| NERVE | gate on its CLIP map | 0.750 → 0.736: -0.013 [-0.029, +0.001] not resolved | 0.501 → 0.451: -0.050 [-0.055, -0.045] hurts | 0.502 → 0.440: -0.062 [-0.074, -0.051] hurts |
| NERVE | gate on its CLIP map, peak-matched | 0.750 → 0.787: +0.038 [+0.031, +0.045] helps | 0.501 → 0.512: +0.012 [+0.009, +0.014] helps | 0.502 → 0.514: +0.012 [+0.006, +0.016] helps |

## 2. Subsets (descriptive, gated − ungated)

| Method | Arm | Subset | items | ungated | gated | Δ [95%] |
|---|---|---|---:|---:|---:|---|
| DiffSegmenter | gate on its cross-attention map | PASCAL Context, 20 VOC classes | 7925 | 0.617 | 0.625 | +0.007 [+0.002, +0.013] |
| DiffSegmenter | gate on its cross-attention map | PASCAL Context, other classes | 14766 | 0.339 | 0.424 | +0.085 [+0.068, +0.090] |
| DiffSegmenter | gate on its cross-attention map | COCO-Object, 20 VOC classes | 5414 | 0.537 | 0.572 | +0.035 [+0.028, +0.042] |
| DiffSegmenter | gate on its cross-attention map | COCO-Object, other classes | 4402 | 0.488 | 0.517 | +0.029 [+0.019, +0.037] |
| iSeg | gate on its cross-attention column | PASCAL Context, 20 VOC classes | 7925 | 0.620 | 0.628 | +0.009 [+0.004, +0.013] |
| iSeg | gate on its cross-attention column | PASCAL Context, other classes | 14766 | 0.289 | 0.307 | +0.018 [+0.014, +0.023] |
| iSeg | gate on its cross-attention column | COCO-Object, 20 VOC classes | 5414 | 0.502 | 0.508 | +0.006 [+0.001, +0.012] |
| iSeg | gate on its cross-attention column | COCO-Object, other classes | 4402 | 0.468 | 0.478 | +0.010 [+0.004, +0.016] |
| NERVE | gate on its CLIP map | PASCAL Context, 20 VOC classes | 7925 | 0.632 | 0.639 | +0.006 [-0.001, +0.013] |
| NERVE | gate on its CLIP map | PASCAL Context, other classes | 14766 | 0.433 | 0.354 | -0.079 [-0.086, -0.071] |
| NERVE | gate on its CLIP map | COCO-Object, 20 VOC classes | 5414 | 0.533 | 0.458 | -0.075 [-0.087, -0.063] |
| NERVE | gate on its CLIP map | COCO-Object, other classes | 4402 | 0.492 | 0.435 | -0.058 [-0.073, -0.043] |
| NERVE | gate on its CLIP map, peak-matched | PASCAL Context, 20 VOC classes | 7925 | 0.632 | 0.672 | +0.040 [+0.036, +0.044] |
| NERVE | gate on its CLIP map, peak-matched | PASCAL Context, other classes | 14766 | 0.433 | 0.430 | -0.003 [-0.006, +0.000] |
| NERVE | gate on its CLIP map, peak-matched | COCO-Object, 20 VOC classes | 5414 | 0.533 | 0.527 | -0.006 [-0.014, +0.002] |
| NERVE | gate on its CLIP map, peak-matched | COCO-Object, other classes | 4402 | 0.492 | 0.510 | +0.018 [+0.011, +0.023] |

## 3. NERVE's walk from NEGATE's seeds (NEGATE's read-out: min-max, 0.55, edge-aware filter)

| Seed → propagation | voc | context | coco |
|---|---:|---:|---:|
| gated seed → NERVE's walk | 0.736 | 0.495 | 0.525 |
| gated seed → NERVE's walk, no filter | 0.741 | 0.496 | 0.530 |
| gated seed → our walk (NEGATE, run 66) | 0.758 | 0.511 | 0.538 |
| ungated seed → NERVE's walk | 0.628 | 0.362 | 0.470 |
| ungated seed → our walk (run 66) | 0.649 | 0.377 | 0.483 |
| NERVE's walk − our walk, gated seed | -0.021 [-0.028, -0.015] | -0.016 [-0.019, -0.013] | -0.013 [-0.017, -0.007] |
| gate gain under NERVE's walk | +0.108 [+0.095, +0.121] | +0.134 [+0.119, +0.138] | +0.055 [+0.047, +0.062] |
| gate gain under our walk | +0.109 [+0.095, +0.123] | +0.134 [+0.119, +0.139] | +0.055 [+0.045, +0.063] |

## 4. Checks

| Method | Column | ungated mIoU, this run | run 44 | photos with an identical label map |
|---|---|---:|---:|---:|
| DiffSegmenter | PASCAL VOC (20) | 0.658 | 0.658 | — |
| iSeg | PASCAL VOC (20) | 0.705 | 0.705 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | PASCAL VOC (20) | 0.750 | 0.750 | 0.045 (mean pixel agreement 0.9994) |

iSeg, PASCAL VOC (20): queried class among TagCLIP's labels for 0.769 of items (others: the gate cannot act).
| DiffSegmenter | PASCAL Context (59) | 0.433 | 0.433 | — |
| iSeg | PASCAL Context (59) | 0.401 | 0.401 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | PASCAL Context (59) | 0.501 | 0.501 | 1.000 (mean pixel agreement 1.0000) |

iSeg, PASCAL Context (59): queried class among TagCLIP's labels for 0.490 of items (others: the gate cannot act).
| DiffSegmenter | COCO-Object (80) | 0.500 | 0.500 | — |
| iSeg | COCO-Object (80) | 0.476 | 0.476 | 1.000 (mean pixel agreement 1.0000) |
| NERVE | COCO-Object (80) | 0.502 | 0.502 | 0.060 (mean pixel agreement 0.9997) |

iSeg, COCO-Object (80): queried class among TagCLIP's labels for 0.527 of items (others: the gate cannot act).
