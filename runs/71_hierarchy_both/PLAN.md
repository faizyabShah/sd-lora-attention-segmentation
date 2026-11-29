# Run 71: BRACE's hierarchy with the gate, in one capture, on all five benchmarks (owner request, 2026-11-29)

This is a descriptive run. It is fixed here before any score, and nothing is tuned on these sets. BRACE itself stays frozen; nothing here is a promotion.

## Question
Run 70's ladder showed BRACE + gate at 0.845 / 0.753 on VOC-Sim / COCO-Cap, against 0.819 / 0.753 for the current method. That comparison was unpaired: run 43's regeneration against run 66's. BRACE was never run on the real benchmarks.

This run measures the BRACE hierarchy (V3: capped 16→32→64 self-attention, cap at 16→32 only) next to the current method's walk and re-seeding. Every arm comes from the same capture, in both domains.

## Capture (one per item)
- **Real (VOC val 1,947 / Context val 22,691 / COCO-Object val 9,816 items):** run 66's items, word, profiles and one t = 100 pass.
- **Generated (VOC-Sim 490 / COCO-Cap 707):** a new regeneration with run 66's procedure (split, half-split profiles H). The generation-time SA (11 calls at 16/32/64) gives V3gen. Then one t = 100 pass over that same generated image, with run 70's recipe, gives the one-pass SA and graph.
- **Seeds:**

  | Seed | Weights | Gate |
  |---|---|---|
  | u- | uniform | none |
  | uL | uniform | MK4-LR, γ 1 (current) |
  | w- | A3 SA-guided (BRACE) | none |
  | wL | A3 SA-guided | MK4-LR, γ 1 |

- **Maps per seed:**

  | Map | Definition |
  |---|---|
  | D1 | one walk |
  | R2 | re-seeding (run 66 / 70 definitions) |
  | V3 | one-pass SA at 16/32/64 (jc_realvoc.propagate) |
  | V3gen | generated only: generation-time SA over 11 calls (BRACE as published; G38.propagate) |

- **Read-outs:** run 66's scorer:
  - raw at 0.55;
  - guided filter on D1 / R2 / V3 / V3gen;
  - DenseCRF on R2 / V3 / V3gen for the seeds uL, w- and wL.

## Reported
Class-macro mIoU at 0.55, with paired photo / image bootstrap (2000).

| # | Contrast | Sets |
|---|---|---|
| 1 | BRACE + gate − current: wL\|V3gen + crf − uL\|R2 + g | generated |
| 1 | BRACE + gate − current: wL\|V3 + crf − uL\|R2 + g | real |
| 2 | BRACE − current: w-\|V3gen + crf (generated) or w-\|V3 + crf (real) − uL\|R2 + g | all five |
| 3 | hierarchy vs our propagation, same seed uL: V3 − D1 raw, V3 − R2 raw, V3 + crf − R2 + g | all five |
| 3 | V3gen − V3 (raw) | generated |
| 4 | SA-guided weights: wL\|R2 + g − uL\|R2 + g | all five |
| 5 | DenseCRF vs filter on the hierarchy: uL\|V3 + crf − uL\|V3 + g | all five |

Small (< 5%) and not small are reported for contrast 1.

No pass/fail rule is attached. A component counts as general here only if it is ≥ 0 on all five sets; this is read descriptively, not as a promotion rule.

## Compute
erdos / wald / neumann V100s; Context is sharded. Driver: `scripts/jc_d171.py`. The scorer is `scripts/jc_d166.py score` with the read-out lists set by environment (defaults unchanged). Smoke: 2 VOC val items and 2 VOC-Sim images; its numbers are not used.
