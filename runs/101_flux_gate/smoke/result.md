# Run 101: NEGATE's gate on Flux, classes-given setting (`PLAN.md`)

Flux arms `s0.5|tn|s0-18|jq.d0-18|tau0.8|none` / `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k4.g1` (one pass per item, same capture). Same photos for every row as run 100 part B (VOC all, Context and COCO-Object 1,000 random photos each); every present class given; per-pixel argmax, background below the threshold; semantic mIoU incl. background, void excluded; photo bootstrap (50). Items without a fitted profile (gate not applied): voc 2, coco 3.

| | PASCAL VOC (3) | COCO-Object (1) |
|---|---:|---:|
| SD 1.5, no gate, 0.55 | 77.3 | 45.0 |
| SD 1.5, no gate, best threshold (uses labels) | 77.3 (0.6) | 49.6 (0.8) |
| SD 1.5, NEGATE, 0.55 | 79.3 | 42.1 |
| SD 1.5, NEGATE, best threshold (uses labels) | 79.3 (0.6) | 42.6 (0.4) |
| Flux, no gate, 0.55 | 50.8 | 68.9 |
| Flux, no gate, best threshold (uses labels) | 54.1 (0.7) | 69.2 (0.6) |
| Flux, NEGATE, 0.55 | 50.7 | 68.9 |
| Flux, NEGATE, best threshold (uses labels) | 54.7 (0.7) | 69.2 (0.6) |
| GoCA SD 1.5 (their paper and protocol) | 60.7 | 39.2 |
| GoCA SDXL (their paper and protocol) | 65.6 | 44.3 |
| GoCA Flux (their paper and protocol) | 70.7 | 48.1 |

## Differences at 0.55 (mIoU points)

| | PASCAL VOC | COCO-Object | Mean [95%] |
|---|---:|---:|---:|
| Flux NEGATE − SD 1.5 NEGATE (primary) | -28.6 | +26.8 | -0.9 [-19.5, +10.4] |
| Flux NEGATE − Flux no gate (secondary) | -0.1 | +0.0 | -0.0 [-0.1, +1.1] |
| Flux − SD 1.5, both no gate | -26.5 | +23.9 | -1.3 [-16.4, +8.5] |
| SD 1.5 NEGATE − no gate | +2.0 | -2.9 | -0.4 [-2.2, +4.2] |

**Primary: FAILED** (lower bound must be > 0). **Secondary: FAILED.**


## Descriptive: our usual scoring on the same photos

Each item whose class covers ≥ 1% of the photo scored alone as a binary mask at 0.55 (truth from the label map); class-macro mIoU (pixels summed per class). Approximate: paper 2's tables use the run 42 / 44 masks.

| | PASCAL VOC | COCO-Object |
|---|---:|---:|
| SD 1.5, no gate | 71.9 | 36.6 |
| SD 1.5, NEGATE | 73.9 | 46.5 |
| Flux, no gate | 44.8 | 62.3 |
| Flux, NEGATE | 44.1 | 62.3 |

| | PASCAL VOC | COCO-Object | Mean [95%] |
|---|---:|---:|---:|
| Flux NEGATE − SD 1.5 NEGATE | -29.7 | +15.9 | -6.9 [-31.1, +5.2] |
| Flux NEGATE − Flux no gate | -0.7 | +0.0 | -0.4 [-1.1, +0.0] |
| Flux − SD 1.5, both no gate | -27.1 | +25.7 | -0.7 [-20.8, +9.4] |
