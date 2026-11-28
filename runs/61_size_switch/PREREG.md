# Run 61: size-switched walk temperature (pre-registration)

Committed before any score of the candidate on the sets below. Nothing here changes paper 2's method, which is V0 (protocol section 141).

## 1. Why

- **Run 58:** D1 loses to V0 on the generated benchmarks (VOC-Sim −0.020).
- **Run 60 (exploratory, in-sample):**
  - **Cause:** on generated images the seed fires on the object's most telling part (cat face, bottle neck). D1's sharpened graph (temperature 0.6) keeps the mask there, so the object's extent is lost.
  - **Temperature 1.0** recovers V0 on generated images but costs real photos −0.014 (small items −0.049).
  - **A switch on D1's own mask size** recovered most of the generated loss and was level on the real development photos, with a plateau for the switch point from 0.10 to 0.30.
    - Lab subset of run 43's half H1: VOC-Sim +0.016, COCO-Cap +0.007 vs D1.
    - Real development photos: +0.001 vs D1.

## 2. Candidate S (fixed here)

- **Graph:** G_τ = mean of softmax(q kᵀ / (τ √d)), per head, over up_blocks.3.attentions.{0,1,2} attn1. On generated images it is also averaged over the 11 calls of run 43's window (calls 10–20), exactly as run 58's D1.
- **Walk:** r_τ = Σ_{n=1..60} 0.9ⁿ G_τⁿ s, head-wise, then the head mean. s is our gated seed (uniform cross-attention seed × MK4-LR, γ 1). m_τ = min-max of r_τ on the 64×64 grid.
- **Switch:** a = fraction of the 64×64 grid where m_0.6 ≥ 0.55.
  - S = m_0.6 if a < 0.20, else m_1.0.
  - 0.20 is the centre of the lab plateau, not its maximum.
- **Read-out:** as for every map, upsampled to full resolution and thresholded at 0.55. No DenseCRF in the tests.
- **Label-free:** the switch uses only the map.

## 3. Sets (both untouched by any candidate score)

- **Real: conf3**
  - 80 fresh train photos (27 VOC, 27 Context, 26 COCO), 201 items; drawn and captured under run 59's PREREG.
  - None of its maps has been computed or scored.
  - Run 61 uses conf3. Run 59's lab candidates would therefore need another fresh set to be confirmed; this is stated in run 59's notes.
- **Generated: half H2 of run 43's split**
  - VOC-Sim 237 images, COCO-Cap 351 images.
  - Regenerated with run 43's window. Run 43's half-split profiles H come from the other half (H1).
  - Run 60's lab used only H1 images. Run 58 scored D1 and V0 on H2, but never S or temperature 1.0.

## 4. Tests

### Test R: real non-inferiority (conf3)

- **Contrast:** S − D1, class-macro mIoU at 0.55.
- **Bootstrap:** 2,000 paired photo samples (Board, seed 0).
- **Pass if:** the one-sided 95% lower bound (5th percentile) is greater than −0.010.

### Test G: generated gain (H2)

- **Contrast:** S − D1 on each set, class-macro at 0.55.
- **Bootstrap:** 2,000 paired image samples (jc_realvoc.Boot).
- **Pass if both hold:**
  1. on VOC-Sim, the one-sided p (share of bootstrap Δ ≤ 0) is below 0.025;
  2. on COCO-Cap, the point Δ is at least 0.

### Overall

- **S is confirmed** only if R and G both pass.
- **What a confirmation means:** S is a candidate the owner may adopt. Using it on the real benchmarks would be their third use and needs its own pre-registered run.
- **If either test fails:** it is reported as failed. No switch point or temperature is re-tuned on these sets.

## 5. Also reported (descriptive)

- **S − V0** on both sets:
  - on generated images, S remains "below V0" if the interval is under zero;
  - on real photos, compared with V0.
- **Temperature 1.0 − D1** on both.
- **How often the switch fires:** the share of items or images with a ≥ 0.20, by column and set.
- **Splits:** small and not-small, and the real columns.
- **COCO-Cap** split by word in / not in the prompt.
- **Regeneration check:** D1 on H2 here vs run 58's saved D1 maps (maximum difference of the min-max maps).

## 6. Drivers and smoke

- **Real:** `runs/61_size_switch/score_conf3.py` (lab59_lib; D1, temperature 1.0, S and V0 on conf3).
- **Generated:** `scripts/jc_d161.py` (capture of H2 with D1, temperature 1.0, S and V0 maps; score; report).
- **Smoke:** 3 H1 images per set in `jc_eval43/d161_smoke`, checked against run 58's D1. Its numbers are not used, and conf3 is not touched by the smoke.
