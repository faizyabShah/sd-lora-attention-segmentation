# Run 106: NEGATE's gate on Flux, classes-given setting (`PLAN.md`)

Flux arms `s0.5|tn|s0-18|jq.d0-18|tau0.8|ours|none` / `s0.5|tn|s0-18|jq.d0-18|tau0.8|ours|g105` (one pass per item, same capture). Same photos for every row as run 100 part B (VOC all, Context and COCO-Object 1,000 random photos each); every present class given; per-pixel argmax, background below the threshold; semantic mIoU incl. background, void excluded; photo bootstrap (50). Items without a fitted profile (gate not applied): voc 0, coco 0.

| | PASCAL VOC (2) | COCO-Object (1) |
|---|---:|---:|
| SD 1.5, no gate, 0.55 | 90.2 | 45.0 |
| SD 1.5, no gate, best threshold (uses labels) | 90.7 (0.6) | 49.6 (0.8) |
| SD 1.5, NEGATE, 0.55 | 93.6 | 42.1 |
| SD 1.5, NEGATE, best threshold (uses labels) | 94.0 (0.6) | 42.6 (0.4) |
| Flux, no gate, 0.55 | 37.4 | 69.8 |
| Flux, no gate, best threshold (uses labels) | 43.0 (0.8) | 70.3 (0.6) |
| Flux, NEGATE, 0.55 | 47.0 | 71.0 |
| Flux, NEGATE, best threshold (uses labels) | 53.1 (0.8) | 71.0 (0.55) |
| GoCA SD 1.5 (their paper and protocol) | 60.7 | 39.2 |
| GoCA SDXL (their paper and protocol) | 65.6 | 44.3 |
| GoCA Flux (their paper and protocol) | 70.7 | 48.1 |

## Differences at 0.55 (mIoU points)

| | PASCAL VOC | COCO-Object | Mean [95%] |
|---|---:|---:|---:|
| Flux NEGATE − SD 1.5 NEGATE (primary) | -46.6 | +28.9 | -8.8 [-15.5, +0.9] |
| Flux NEGATE − Flux no gate (secondary) | +9.6 | +1.2 | +5.4 [+4.7, +6.4] |
| Flux − SD 1.5, both no gate | -52.8 | +24.8 | -14.0 [-16.0, -7.6] |
| SD 1.5 NEGATE − no gate | +3.4 | -2.9 | +0.3 [-2.2, +4.2] |

**Primary: FAILED** (lower bound must be > 0). **Secondary: PASSED.**


## Descriptive: our usual scoring on the same photos

Each item whose class covers ≥ 1% of the photo scored alone as a binary mask at 0.55 (truth from the label map); class-macro mIoU (pixels summed per class). Approximate: paper 2's tables use the run 42 / 44 masks.

| | PASCAL VOC | COCO-Object |
|---|---:|---:|
| SD 1.5, no gate | 89.1 | 36.6 |
| SD 1.5, NEGATE | 92.1 | 46.5 |
| Flux, no gate | 30.2 | 62.4 |
| Flux, NEGATE | 39.1 | 62.6 |

| | PASCAL VOC | COCO-Object | Mean [95%] |
|---|---:|---:|---:|
| Flux NEGATE − SD 1.5 NEGATE | -53.0 | +16.1 | -18.5 [-26.7, -10.2] |
| Flux NEGATE − Flux no gate | +8.9 | +0.2 | +4.6 [+3.4, +5.7] |
| Flux − SD 1.5, both no gate | -58.9 | +25.8 | -16.6 [-20.9, -12.2] |

## Descriptive: run 106 − run 105 (separate captures, A100 vs V100)

| Set | photos | 105 no gate | 106 no gate | 105 NEGATE | 106 NEGATE | Δ no gate | Δ NEGATE |
|---|---:|---:|---:|---:|---:|---:|---:|
| voc | 2 | 38.2 | 37.4 | 46.8 | 47.0 | -0.9 | +0.2 |
| coco | 1 | 68.9 | 69.8 | 70.4 | 71.0 | +0.9 | +0.7 |
