# Run 100, part B: Flux vs SD 1.5 in the scaling paper's setting (`PLAN.md`)

Flux arm `s0.5|tn|s0-18|jq.d0-18|tau0.8`. Same photos for every row (VOC all, Context and COCO-Object 1,000 random photos each); every present class given; per-pixel argmax, background below the threshold; semantic mIoU incl. background, void excluded; photo bootstrap (1000).

| | PASCAL VOC (1449) | PASCAL Context (1000) | COCO-Object (1000) |
|---|---:|---:|---:|
| SD 1.5, no gate, 0.55 | 64.0 | 28.2 | 36.4 |
| SD 1.5, no gate, best threshold (uses labels) | 64.4 (0.45) | 30.3 (0.3) | 36.4 (0.5) |
| SD 1.5, NEGATE, 0.55 | 73.8 | 36.8 | 39.0 |
| SD 1.5, NEGATE, best threshold (uses labels) | 73.8 (0.55) | 38.1 (0.3) | 39.0 (0.55) |
| Flux, no gate, 0.55 | 62.4 | 35.8 | 40.2 |
| Flux, no gate, best threshold (uses labels) | 62.4 (0.55) | 38.2 (0.3) | 40.2 (0.55) |
| GoCA SD 1.5 (their paper and protocol) | 60.7 | 40.4 | 39.2 |
| GoCA SDXL (their paper and protocol) | 65.6 | 42.3 | 44.3 |
| GoCA Flux (their paper and protocol) | 70.7 | 51.1 | 48.1 |

## Differences at 0.55 (mIoU points)

| | PASCAL VOC | PASCAL Context | COCO-Object | Mean [95%] |
|---|---:|---:|---:|---:|
| Flux − SD 1.5, both no gate (primary) | -1.6 | +7.6 | +3.8 | +3.3 [+2.2, +4.3] |
| Flux no gate − SD 1.5 NEGATE (secondary) | -11.4 | -1.1 | +1.2 | -3.7 [-4.8, -2.7] |
| SD 1.5 NEGATE − no gate | +9.8 | +8.6 | +2.5 | +7.0 [+6.1, +7.9] |

**Primary: PASSED** (lower bound must be > 0). **Secondary: FAILED.**

