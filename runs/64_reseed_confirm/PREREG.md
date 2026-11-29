# Run 64: re-seeding walk vs paper 2's propagation (pre-registration)

Committed before any score of the candidate on the sets below. Paper 2's method stays V0 (protocol section 141) unless the owner decides otherwise after this run.

## 1. Why

- **The search:** runs 62–63 looked for one propagation rule for both real photos and generated images, without a size switch. The owner judged run 61's size switch hacky.
- **The lead:** a re-seeding walk. It was the only rule that gained on real photos and matched V0 on generated images. In-sample results, on run 59's 240 real development photos and run 60's 140-image generated H1 subset:
  - real photos: +0.039 [+0.029, +0.048] vs V0 (+0.017 vs D1; small items +0.034);
  - VOC-Sim: +0.002 vs V0;
  - COCO-Cap: −0.002 vs V0.
- **Robustness:**
  - 2 rounds is on the plateau: 2–4 rounds are equal on real photos, and COCO-Cap declines slowly with more rounds.
  - The re-seed threshold must equal the read-out threshold of 0.55, so it adds no new threshold.

## 2. Candidate R2 (fixed here)

- **Graph:** G = mean of softmax(q kᵀ / (0.6 √d)), per head, over up_blocks.3.attentions.{0,1,2} attn1. On generated images it is also averaged over the 11 calls of run 43's window. This is D1's graph.
- **Walk:** w(x) = Σ_{n=1..60} 0.9ⁿ Gⁿ x, head-wise, then the head mean.
- **Rounds:** s = our gated seed (uniform cross-attention seed × MK4-LR, γ 1), min-maxed.
  - r₀ = mm(w(s)).
  - Then twice: r ← mm(w(max(s, [r ≥ 0.55]))).
- **Read-out:** R2 = the last r, upsampled and thresholded at 0.55. No DenseCRF in the tests.

## 3. Sets (neither has been scored with R2)

- **Real: conf4**
  - 80 fresh train photos (27 VOC, 27 Context, 26 COCO train2017).
  - Drawn with run 54's procedure, continuing each shuffle after conf3, with the same exclusions.
  - Captured with run 54's capture.
- **Generated: run 43's half H2** (VOC-Sim 237, COCO-Cap 351).
  - Regenerated with run 43's window, using run 43's half-split profiles H.
  - Runs 58 and 61 scored D1, V0, run 61's size switch and temperature 1.0 on H2, never R2. The labs used only H1.
- **Compute:** all confirmation compute runs on one node (renyi, A100). Every map compared in a test comes from the same capture.

## 4. Tests

### Test R: real gain over V0 (conf4)

- **Contrast:** R2 − V0, class-macro mIoU at 0.55.
- **Bootstrap:** 2,000 paired photo samples (Board, seed 0).
- **Pass if:** the one-sided p (share of bootstrap Δ ≤ 0) is below 0.025.

### Test G: generated non-inferiority to V0 (H2)

- **Contrast:** R2 − V0 on VOC-Sim and on COCO-Cap, class-macro at 0.55.
- **Bootstrap:** 2,000 paired image samples (jc_realvoc.Boot).
- **Pass if:** on both sets, the one-sided 95% lower bound (5th percentile) is above −0.010.

### Overall

- **R2 is confirmed** only if R and G both pass.
- **What a confirmation means:** R2 becomes a candidate to replace V0 in paper 2. The owner decides. Using it on the real benchmarks would be their third use and needs its own pre-registered run.
- **If either test fails:** it is reported as failed. No round count or threshold is re-tuned on these sets.

## 5. Also reported (descriptive)

- **R2 − D1** on all sets.
- **D1 − V0** on conf4.
- **Splits:**
  - small and not-small items, and the real columns;
  - COCO-Cap with the word in / not in the prompt.
- **How much the rounds change the mask:** the share of pixels added after round 0.
- **Regeneration check:** D1 on H2 here vs run 61's saved D1 maps.

## 6. Drivers and smoke

- **Real:** `scripts/jc_lab54.py items|capture --set conf4`, then `runs/64_reseed_confirm/score_conf4.py`.
- **Generated:** `scripts/jc_d164.py capture|report`.
- **Smoke:**
  - 6 dev items for the real scorer;
  - 3 H1 images per set in `jc_eval43/d164_smoke` for the generated driver;
  - their numbers are not used.

## Note added 2026-11-29: terminated by the owner before any score

The owner stopped run 64 to test the re-seeding walk directly on the full generated and real benchmarks instead.
- **Nothing was scored.**
- **conf4:** items were drawn, but no capture was made, so it stays fresh.
- **H2:** 11 images were captured to `jc_eval43/d164` and never scored.
