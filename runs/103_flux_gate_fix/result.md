# Run 103: NEGATE's gate on Flux, classes-given setting (`PLAN.md`)

Flux arms `s0.5|tn|s0-18|jq.d0-18|tau0.8|none` / `s0.5|tn|s0-18|jq.d0-18|tau0.8|s0.q.walk.F.k4.g1` (one pass per item, same capture). Same photos for every row as run 100 part B (VOC all, Context and COCO-Object 1,000 random photos each); every present class given; per-pixel argmax, background below the threshold; semantic mIoU incl. background, void excluded; photo bootstrap (1000). Items without a fitted profile (gate not applied): voc 0, context 0, coco 0.

| | PASCAL VOC (1449) | PASCAL Context (1000) | COCO-Object (1000) |
|---|---:|---:|---:|
| SD 1.5, no gate, 0.55 | 64.0 | 28.2 | 36.4 |
| SD 1.5, no gate, best threshold (uses labels) | 64.4 (0.45) | 30.3 (0.3) | 36.4 (0.5) |
| SD 1.5, NEGATE, 0.55 | 73.8 | 36.8 | 39.0 |
| SD 1.5, NEGATE, best threshold (uses labels) | 73.8 (0.55) | 38.1 (0.3) | 39.0 (0.55) |
| Flux, no gate, 0.55 | 62.4 | 35.8 | 40.2 |
| Flux, no gate, best threshold (uses labels) | 62.4 (0.55) | 38.2 (0.3) | 40.2 (0.55) |
| Flux, NEGATE, 0.55 | 62.3 | 36.8 | 38.5 |
| Flux, NEGATE, best threshold (uses labels) | 62.8 (0.45) | 39.4 (0.3) | 38.6 (0.5) |
| GoCA SD 1.5 (their paper and protocol) | 60.7 | 40.4 | 39.2 |
| GoCA SDXL (their paper and protocol) | 65.6 | 42.3 | 44.3 |
| GoCA Flux (their paper and protocol) | 70.7 | 51.1 | 48.1 |

## Differences at 0.55 (mIoU points)

| | PASCAL VOC | PASCAL Context | COCO-Object | Mean [95%] |
|---|---:|---:|---:|---:|
| Flux NEGATE − SD 1.5 NEGATE (primary) | -11.5 | -0.0 | -0.5 | -4.0 [-5.1, -3.0] |
| Flux NEGATE − Flux no gate (secondary) | -0.1 | +1.0 | -1.7 | -0.2 [-0.9, +0.4] |
| Flux − SD 1.5, both no gate | -1.6 | +7.6 | +3.8 | +3.3 [+2.3, +4.3] |
| SD 1.5 NEGATE − no gate | +9.8 | +8.6 | +2.5 | +7.0 [+6.1, +7.9] |

**Primary: FAILED** (lower bound must be > 0). **Secondary: FAILED.**


## Descriptive: our usual scoring on the same photos

Each item whose class covers ≥ 1% of the photo scored alone as a binary mask at 0.55 (truth from the label map); class-macro mIoU (pixels summed per class). Approximate: paper 2's tables use the run 42 / 44 masks.

| | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|
| SD 1.5, no gate | 64.9 | 39.5 | 43.9 |
| SD 1.5, NEGATE | 75.3 | 50.9 | 49.6 |
| Flux, no gate | 62.8 | 43.8 | 46.9 |
| Flux, NEGATE | 63.0 | 44.9 | 46.5 |

| | PASCAL VOC | PASCAL Context | COCO-Object | Mean [95%] |
|---|---:|---:|---:|---:|
| Flux NEGATE − SD 1.5 NEGATE | -12.3 | -6.0 | -3.1 | -7.1 [-8.2, -6.3] |
| Flux NEGATE − Flux no gate | +0.2 | +1.1 | -0.3 | +0.3 [-0.3, +1.1] |
| Flux − SD 1.5, both no gate | -2.0 | +4.3 | +2.9 | +1.7 [+0.6, +2.4] |

## Descriptive: run 103 Flux NEGATE − run 101 Flux NEGATE (separate captures)

| Set | photos | run 101 | run 103 | difference |
|---|---:|---:|---:|---:|
| voc | 1449 | 61.9 | 62.3 | +0.4 |
| context | 1000 | 37.0 | 36.8 | -0.1 |
| coco | 1000 | 39.8 | 38.5 | -1.3 |
| mean | | | | -0.4 [-1.1, +0.3] |

## Reading (written after the numbers)

- **Primary FAILED** (−4.0 [−5.1, −3.0]) and **secondary FAILED** (−0.2 [−0.9, +0.4]). The fixed gate does not help Flux on the eval sets.
- **On dev the fixes did not beat run 101's gate either.** The winner `s0.q.walk.F` scored 0.5510; run 101's gate in the same pass scored 0.5501.
  Of the 32 new arms, 18 are at or below the ungated arm. So the better layers from run 102 did not translate into a better
  label-free gate. Note that the scan picked these layers with label prototypes on the same dev items.
- **Pattern:** walk positives beat seed positives in 11 of 16 pairs. No d18 or d arm has a bootstrap lower bound above 0. s0 with q and walk positives
  is the only arm clearly above zero, and it does not transfer.
- **What remains untested:** run 102's prototypes used true object tokens and *real false activations* (high-seed off-object tokens)
  as negatives. The gate uses absent-word maps on other photos. Run 103 changed the positives and the layers but kept the
  absent-word negatives. The likely gap is that, on Flux, absent-word maps do not look like the real false activations.
