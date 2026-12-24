# Run 105: NEGATE's gate on Flux, classes-given setting (`PLAN.md`)

Flux arms `s0.5|tn|s0-18|jq.d0-18|tau0.8|none` / `s0.5|tn|s0-18|jq.d0-18|tau0.8|s0.o.ctx.F.k2.g0.5` (one pass per item, same capture). Same photos for every row as run 100 part B (VOC all, Context and COCO-Object 1,000 random photos each); every present class given; per-pixel argmax, background below the threshold; semantic mIoU incl. background, void excluded; photo bootstrap (1000). Items without a fitted profile (gate not applied): voc 0, context 0, coco 0.

| | PASCAL VOC (1449) | PASCAL Context (1000) | COCO-Object (1000) |
|---|---:|---:|---:|
| SD 1.5, no gate, 0.55 | 64.0 | 28.2 | 36.4 |
| SD 1.5, no gate, best threshold (uses labels) | 64.4 (0.45) | 30.3 (0.3) | 36.4 (0.5) |
| SD 1.5, NEGATE, 0.55 | 73.8 | 36.8 | 39.0 |
| SD 1.5, NEGATE, best threshold (uses labels) | 73.8 (0.55) | 38.1 (0.3) | 39.0 (0.55) |
| Flux, no gate, 0.55 | 62.4 | 35.8 | 40.2 |
| Flux, no gate, best threshold (uses labels) | 62.4 (0.55) | 38.2 (0.3) | 40.2 (0.55) |
| Flux, NEGATE, 0.55 | 62.5 | 36.9 | 40.7 |
| Flux, NEGATE, best threshold (uses labels) | 62.7 (0.5) | 39.7 (0.3) | 40.8 (0.5) |
| GoCA SD 1.5 (their paper and protocol) | 60.7 | 40.4 | 39.2 |
| GoCA SDXL (their paper and protocol) | 65.6 | 42.3 | 44.3 |
| GoCA Flux (their paper and protocol) | 70.7 | 51.1 | 48.1 |

## Differences at 0.55 (mIoU points)

| | PASCAL VOC | PASCAL Context | COCO-Object | Mean [95%] |
|---|---:|---:|---:|---:|
| Flux NEGATE − SD 1.5 NEGATE (secondary) | -11.3 | +0.1 | +1.7 | -3.2 [-4.2, -2.1] |
| Flux NEGATE − Flux no gate (primary) | +0.1 | +1.1 | +0.5 | +0.6 [+0.2, +1.0] |
| Flux − SD 1.5, both no gate | -1.6 | +7.6 | +3.8 | +3.3 [+2.3, +4.3] |
| SD 1.5 NEGATE − no gate | +9.8 | +8.6 | +2.5 | +7.0 [+6.1, +7.9] |

**Primary (vs Flux no gate): PASSED** (lower bound must be > 0). **Secondary (vs SD 1.5 NEGATE): FAILED.**


## Descriptive: our usual scoring on the same photos

Each item whose class covers ≥ 1% of the photo scored alone as a binary mask at 0.55 (truth from the label map); class-macro mIoU (pixels summed per class). Approximate: paper 2's tables use the run 42 / 44 masks.

| | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|
| SD 1.5, no gate | 64.9 | 39.5 | 43.9 |
| SD 1.5, NEGATE | 75.3 | 50.9 | 49.6 |
| Flux, no gate | 62.8 | 43.8 | 46.9 |
| Flux, NEGATE | 63.2 | 45.3 | 48.2 |

| | PASCAL VOC | PASCAL Context | COCO-Object | Mean [95%] |
|---|---:|---:|---:|---:|
| Flux NEGATE − SD 1.5 NEGATE | -12.1 | -5.7 | -1.4 | -6.4 [-7.7, -5.7] |
| Flux NEGATE − Flux no gate | +0.4 | +1.4 | +1.4 | +1.1 [+0.8, +1.3] |
| Flux − SD 1.5, both no gate | -2.0 | +4.3 | +2.9 | +1.7 [+0.6, +2.4] |

## Descriptive: run 105 Flux NEGATE − run 103 Flux NEGATE (separate captures)

| Set | photos | run 103 | run 105 | difference |
|---|---:|---:|---:|---:|
| voc | 1449 | 62.3 | 62.5 | +0.2 |
| context | 1000 | 36.8 | 36.9 | +0.1 |
| coco | 1000 | 38.5 | 40.7 | +2.2 |
| mean | | | | +0.8 [+0.2, +1.4] |

## Reading (written after the numbers, 2026-12-24)

- **Primary PASSED, but the gain is small:** Flux NEGATE − Flux no gate = +0.6 [+0.2, +1.0] (VOC +0.1, Context +1.1,
  COCO +0.5). Run 103's gate gave −0.2 [−0.9, +0.4] on the same test. **Secondary FAILED:** −3.2 [−4.2, −2.1] vs SD 1.5
  NEGATE (VOC −11.3). SD 1.5's gate adds +7.0.
- **The gain comes from a soft gate, not from the new negatives working well.** At gain 4, γ 1, all 32 label-free arms
  were below the ungated arm on dev (best −0.007). Only the softer stage 4 setting (gain 2, γ 0.5) got above it (+0.007).
  On dev, run 103's absent-word gate in the same pass scored higher (0.551 vs 0.541).
- **The AUC check and mIoU disagree.** With the new negatives the gate map separates object from false hits much better
  than with absent words (`auc.md`: e.g. s0 q F 0.784 ctx vs 0.697 aw; d14 q 0.75 vs 0.52), yet that does not turn into
  more mIoU than run 103's gate. The pre-registered reading row 1 applies formally ("label-free negatives fix the gate on
  Flux"), but the effect is +0.6 points and the AUC measure alone does not predict mIoU on Flux.
- Descriptive vs run 103 Flux NEGATE (separate captures): +0.8 [+0.2, +1.4], almost all on COCO (+2.2).
