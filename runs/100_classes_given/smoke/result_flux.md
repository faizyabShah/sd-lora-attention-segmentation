# Run 100, part B: Flux vs SD 1.5 in the scaling paper's setting (`PLAN.md`)

Flux arm `s0.3|jt|s0-18|jq.d10-18|tau0.8`. Same photos for every row (VOC all, Context and COCO-Object 1,000 random photos each); every present class given; per-pixel argmax, background below the threshold; semantic mIoU incl. background, void excluded; photo bootstrap (50).

| | PASCAL VOC (3) | COCO-Object (1) |
|---|---:|---:|
| SD 1.5, no gate, 0.55 | 77.3 | 45.0 |
| SD 1.5, no gate, best threshold (uses labels) | 77.3 (0.6) | 49.6 (0.8) |
| SD 1.5, NEGATE, 0.55 | 79.3 | 42.1 |
| SD 1.5, NEGATE, best threshold (uses labels) | 79.3 (0.6) | 42.6 (0.4) |
| Flux, no gate, 0.55 | 67.8 | 47.7 |
| Flux, no gate, best threshold (uses labels) | 68.1 (0.6) | 51.8 (0.3) |
| GoCA SD 1.5 (their paper and protocol) | 60.7 | 39.2 |
| GoCA SDXL (their paper and protocol) | 65.6 | 44.3 |
| GoCA Flux (their paper and protocol) | 70.7 | 48.1 |

## Differences at 0.55 (mIoU points)

| | PASCAL VOC | COCO-Object | Mean [95%] |
|---|---:|---:|---:|
| Flux − SD 1.5, both no gate (primary) | -9.5 | +2.7 | -3.4 [-24.5, +9.3] |
| Flux no gate − SD 1.5 NEGATE (secondary) | -11.5 | +5.6 | -3.0 [-27.9, +11.2] |
| SD 1.5 NEGATE − no gate | +2.0 | -2.9 | -0.4 [-1.9, +3.5] |

**Primary: FAILED** (lower bound must be > 0). **Secondary: FAILED.**

