# Run 106: NEGATE's gate on Flux, classes-given setting (`PLAN.md`)

Flux arms `s0.5|tn|s0-18|jq.d0-18|tau0.8|gunif|none` / `s0.5|tn|s0-18|jq.d0-18|tau0.8|gunif|g103` (one pass per item, same capture). Same photos for every row as run 100 part B (VOC all, Context and COCO-Object 1,000 random photos each); every present class given; per-pixel argmax, background below the threshold; semantic mIoU incl. background, void excluded; photo bootstrap (1000). Items without a fitted profile (gate not applied): voc 0, context 0, coco 0.

| | PASCAL VOC (1449) | PASCAL Context (1000) | COCO-Object (1000) |
|---|---:|---:|---:|
| SD 1.5, no gate, 0.55 | 64.0 | 28.2 | 36.4 |
| SD 1.5, no gate, best threshold (uses labels) | 64.4 (0.45) | 30.3 (0.3) | 36.4 (0.5) |
| SD 1.5, NEGATE, 0.55 | 73.8 | 36.8 | 39.0 |
| SD 1.5, NEGATE, best threshold (uses labels) | 73.8 (0.55) | 38.1 (0.3) | 39.0 (0.55) |
| Flux, no gate, 0.55 | 61.4 | 31.8 | 36.8 |
| Flux, no gate, best threshold (uses labels) | 61.6 (0.6) | 33.7 (0.3) | 36.8 (0.6) |
| Flux, NEGATE, 0.55 | 63.0 | 33.8 | 35.8 |
| Flux, NEGATE, best threshold (uses labels) | 63.1 (0.5) | 35.9 (0.3) | 35.9 (0.5) |
| GoCA SD 1.5 (their paper and protocol) | 60.7 | 40.4 | 39.2 |
| GoCA SDXL (their paper and protocol) | 65.6 | 42.3 | 44.3 |
| GoCA Flux (their paper and protocol) | 70.7 | 51.1 | 48.1 |

## Differences at 0.55 (mIoU points)

| | PASCAL VOC | PASCAL Context | COCO-Object | Mean [95%] |
|---|---:|---:|---:|---:|
| Flux NEGATE − SD 1.5 NEGATE (primary) | -10.7 | -3.0 | -3.2 | -5.6 [-6.7, -4.7] |
| Flux NEGATE − Flux no gate (secondary) | +1.6 | +2.0 | -1.0 | +0.9 [+0.3, +1.5] |
| Flux − SD 1.5, both no gate | -2.6 | +3.6 | +0.4 | +0.5 [-0.5, +1.4] |
| SD 1.5 NEGATE − no gate | +9.8 | +8.6 | +2.5 | +7.0 [+6.1, +7.9] |

**Primary: FAILED** (lower bound must be > 0). **Secondary: PASSED.**


## Descriptive: our usual scoring on the same photos

Each item whose class covers ≥ 1% of the photo scored alone as a binary mask at 0.55 (truth from the label map); class-macro mIoU (pixels summed per class). Approximate: paper 2's tables use the run 42 / 44 masks.

| | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|
| SD 1.5, no gate | 64.9 | 39.5 | 43.9 |
| SD 1.5, NEGATE | 75.3 | 50.9 | 49.6 |
| Flux, no gate | 62.6 | 41.3 | 45.9 |
| Flux, NEGATE | 64.5 | 42.8 | 46.0 |

| | PASCAL VOC | PASCAL Context | COCO-Object | Mean [95%] |
|---|---:|---:|---:|---:|
| Flux NEGATE − SD 1.5 NEGATE | -10.8 | -8.1 | -3.6 | -7.5 [-8.4, -6.5] |
| Flux NEGATE − Flux no gate | +1.8 | +1.5 | +0.1 | +1.2 [+0.7, +1.8] |
| Flux − SD 1.5, both no gate | -2.2 | +1.8 | +1.9 | +0.5 [-0.4, +1.3] |

## Descriptive: run 106 − run 105 (separate captures, A100 vs V100)

| Set | photos | 105 no gate | 106 no gate | 105 NEGATE | 106 NEGATE | Δ no gate | Δ NEGATE |
|---|---:|---:|---:|---:|---:|---:|---:|
| voc | 1449 | 62.4 | 61.4 | 62.5 | 63.0 | -1.0 | +0.5 |
| context | 1000 | 35.8 | 31.8 | 36.9 | 33.8 | -4.0 | -3.1 |
| coco | 1000 | 40.2 | 36.8 | 40.7 | 35.8 | -3.4 | -4.9 |

## Reading (written after the numbers)

- **Primary FAILED:** Flux NEGATE − SD 1.5 NEGATE = −5.6 [−6.7, −4.7] (VOC −10.7). Non-inferiority (LB > −1.0) also fails.
  Worse than run 105 (−3.2).
- **Pre-registered reading, row 3:** no GoCA read-out beats `ours` ungated on dev (gfull −0.008, gunif −0.006,
  gnores −0.009). GoCA's read-out does not explain the gap in our setting. Their numbers likely come from what we
  did not port: GPT-4o caption prompts that name extra background words, VOC train photos, and a label-tuned
  background threshold.
- GoCA's timestep (σ 0.15) is much worse than ours (σ 0.5): −0.09 on dev, every read-out and gate.
- The model-derived block weights (gfull) score no better than equal weights (gunif). Special-token rescaling
  (gfull vs gnores) adds about +0.001, as the read-out check predicted (special tokens hold ~97% of the text mass).
- Stage 3 chose `gunif + g103` by +0.005 over `ours + g103` on dev, inside noise. It did not hold on the evaluation
  sets: against run 105 (descriptive, separate capture), Context −3.1 and COCO −4.9 for Flux NEGATE, and −4.0 / −3.4
  ungated. Context and COCO were captured mostly on renyi's A100, as in run 105, so the GPU change does not explain
  this drop. The 57-block read-out generalises worse than our s0–18 text-only seed.
- Secondary PASSED (+0.9 [+0.3, +1.5]): run 103's gate still adds a little on Flux, as in run 105 (+0.6).
