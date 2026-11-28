# Run 58 pre-registration: D1 on the generated benchmarks (paper 2, Table 2)

Committed before any full-run score is computed.

## 1. Why

On 2026-11-28 the owner replaced paper 2's two-step fine propagation (V0) by D1. D1 is run 54's walk, confirmed in run 56 on fresh train photos and in run 57 on the real benchmarks.
Table 2 (VOC-Sim, COCO-Cap) still holds run 43's V0 rows. This run produces D1's rows from the same images, with nothing changed except the propagation.

## 2. What is fixed

- **Images, split, profiles, gate:** run 43's split (`jc_eval43/split.json`) and half-split profiles H (`fit.pt`, other half of each set). MK4-LR, γ 1, uniform cross-attention seed.
  - Run 43's regeneration window: calls 10–20.
  - Fixed threshold 0.55 and run 43's DenseCRF.
- **V0:** run 43's two head-wise steps on up_blocks.3.attentions.2 attn1, averaged over the 11 calls (`jc_gen38.propagate`).
- **D1:**
  - G = mean over the 11 calls and the 3 decoder 64×64 layers (up_blocks.3.attentions.{0,1,2} attn1) of softmax(q kᵀ / (0.6 √d)), per head.
  - r = Σ_{n=1..60} 0.9ⁿ Gⁿ s, head-wise, then the head mean.
  - This is the real-photo D1 with the generation calls averaged into the graph. This is the only adaptation, and it is fixed here before any score.
- **Maps from one regeneration:** {no gate, gated} × {seed, V0, D1}.
- **DenseCRF** on the no-gate and gated V0 and D1 maps.
- **NERVE and SCLIP rows:** run 43's, on run 43's regeneration. The smoke test regenerates the same PNG (mean pixel difference 0.00) and V0 to within 9e-4, so the regeneration is effectively the same.

## 3. Scoring

- Class-macro mIoU at 0.55.
- 95% paired image bootstrap, 2,000 samples.
- Sets: VOC-Sim 490 images; COCO-Cap 707 images (465 with the word in the prompt, 242 without).

## 4. Contrasts and reading

- **Primary, descriptive (no gate on promotion):** D1 − V0, gated, raw, on VOC-Sim and on COCO-Cap.
  - D1 is already adopted on the basis of runs 54, 56 and 57. This run decides nothing about the method; it fills Table 2 and reports the contrast.
  - Reading of each interval: helps (above zero), hurts (below zero) or not resolved.
  - If D1 hurts on either set, that is reported in the paper's text and to the owner.
- **Also reported:**
  - D1 − V0 after DenseCRF;
  - D1 − V0 without the gate;
  - the gate's effect with D1;
  - D1 − run 43's NERVE;
  - the word-in-prompt / not-in-prompt split;
  - V0 here vs run 43's V0.
- **Status of the sets:**
  - VOC-Sim is the development set of the earlier pipeline.
  - COCO-Cap is untuned transfer; D1 was designed on real train photos only.
  - Nothing is tuned on either set.

## 5. Driver and smoke

- **Driver:** `scripts/jc_d158.py` (capture / score / report).
- **Smoke:** 3 images per set in `jc_eval43/d158_smoke`. Its numbers are not used.
