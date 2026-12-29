# Run 120: one method list across the paper's tables (`PLAN.md`)

Class-macro mIoU (%); paired image / photo bootstrap (2000). Ground truth only here.

## A. Generated benchmarks (run 118 images; NEGATE = `ours|R2|g` at 0.55 from the same captures)

| Method | VOC-Sim | COCO-Cap | in prompt | not in prompt |
|---|---:|---:|---:|---:|
| DiffSegmenter | 69.8 | 65.2 | 66.1 | 61.7 |
| iSeg | 78.7 | 65.8 | 68.6 | 60.5 |
| SCLIP | 71.9 | 58.5 | 61.8 | 51.3 |
| ClearCLIP | 62.6 | 51.2 | 55.2 | 42.0 |
| NACLIP | 76.3 | 65.1 | 70.1 | 54.9 |
| ProxyCLIP | 73.0 | 60.1 | 65.5 | 49.1 |
| NERVE | 80.5 | 70.5 | 74.2 | 61.6 |
| OVDiff | 81.8 | 69.7 | 71.0 | 65.1 |
| No gate (ablation) | 71.5 | 66.1 | 66.7 | 63.2 |
| **NEGATE** | 80.6 | 74.7 | 75.6 | 70.5 |

NEGATE − method [95%]:

| Method | VOC-Sim | COCO-Cap | in prompt | not in prompt |
|---|---|---|---|---|
| DiffSegmenter | +10.8 [+9.1, +12.4] | +9.5 [+8.0, +11.1] | +9.5 [+7.3, +11.6] | +8.8 [+7.2, +11.4] |
| iSeg | +1.9 [+0.4, +3.6] | +9.0 [+6.6, +11.4] | +7.0 [+3.8, +10.4] | +10.0 [+6.0, +14.7] |
| SCLIP | +8.7 [+6.9, +10.7] | +16.3 [+13.9, +18.8] | +13.8 [+11.1, +17.2] | +19.3 [+15.5, +25.4] |
| ClearCLIP | +18.0 [+16.0, +20.2] | +23.5 [+21.3, +26.1] | +20.4 [+17.6, +24.0] | +28.5 [+24.8, +33.5] |
| NACLIP | +4.3 [+2.5, +6.3] | +9.7 [+7.3, +12.2] | +5.4 [+2.8, +8.8] | +15.6 [+11.1, +20.4] |
| ProxyCLIP | +7.6 [+5.8, +9.5] | +14.6 [+12.3, +17.1] | +10.0 [+7.2, +13.2] | +21.4 [+15.5, +26.4] |
| NERVE | +0.0 [-1.6, +1.6] | +4.2 [+2.1, +6.6] | +1.4 [-1.2, +4.7] | +8.9 [+5.6, +13.8] |
| OVDiff | -1.2 [-2.8, +0.6] | +5.0 [+3.0, +7.5] | +4.6 [+2.1, +7.8] | +5.5 [+2.5, +15.0] |

Coverage: VOC-Sim 490 items, missing none; COCO-Cap 707 items, missing none

## B. Plug-in: gate on DAAM and OVAM (run 44 maps x run 119 gate, each method's own read-out)

| Pipeline | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---|---|---|
| DAAM | 41.7 → 54.8 (+13.1 [+12.2, +14.0]) | 23.4 → 37.7 (+14.3 [+13.3, +14.7]) | 35.3 → 42.8 (+7.5 [+6.9, +8.0]) |
| OVAM (no token opt.) | 46.0 → 55.2 (+9.3 [+8.1, +10.4]) | 26.0 → 38.3 (+12.3 [+11.2, +12.7]) | 30.9 → 41.4 (+10.5 [+9.7, +11.1]) |

Ungated arms reproduce run 44's DAAM / OVAM rows when the read-out matches (check: voc DAAM 41.7, OVAM 46.0; context DAAM 23.4, OVAM 26.0; coco DAAM 35.3, OVAM 30.9).
