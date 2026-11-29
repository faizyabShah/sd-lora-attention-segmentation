# Run 70: one graph recipe on the full generated benchmarks (owner request, 2026-11-29)

This is a descriptive run. It is fixed here before any score, and nothing is tuned on these sets.

## Question
Generated images currently build the self-attention graph from generation, as the mean of 33 maps from denoising steps 10–20. Real photos build it from one pass over the noised photo.

Run 69's lab 28 gave every image the real-photo recipe and found a tie on the 140-image lab subset: VOC-Sim −0.007, COCO-Cap +0.016, both intervals spanning 0. This run measures that recipe on all of VOC-Sim (490) and COCO-Cap (707).

## Fixed setup
- **Inputs:** run 66's captures (`/home/shafa/sg_comp/jc_d166/cap_gen_{voc,coco}`), which hold the generated image, the truth mask, and the no-gate and gated (MK4-LR, γ 1) seeds. Seeds and gate are unchanged; only the graph changes.
- **Graph:**
  - VAE-encode the generated image at 512 px.
  - Noise it to t = 100 with noise seed 0.
  - Run one UNet pass with "A photograph of a ⟨class word⟩".
  - Take the mean over up_blocks.3.attentions.{0,1,2} attn1 of softmax(qkᵀ / (0.6 √d)) per head.

  This is exactly the real-photo graph of runs 57/66. The lab constants are t = 100, the layer set and τ 0.6, all already used on real photos; none is chosen here.
- **Maps:**
  - U-D1: one walk.
  - U-R2: two re-seeding rounds from max(s, [r ≥ 0.55]).
  - Both use α 0.9 and 60 steps, as in run 66.
- **Read-outs:** run 66's scorer (`jc_d166.py score`) unchanged:
  - raw at 0.55;
  - guided filter (gray guide, radius 2%, eps 1e-3);
  - DenseCRF on the gated U-R2.
- **Reported:** class-macro mIoU at 0.55, with paired image bootstrap (2000) against run 66's rows on the same images.

  | Contrast | What it shows |
  |---|---|
  | U-R2 + g − R2 + g | the recipe against paper 2's method |
  | U-R2 − U-D1 | re-seeding on the unified graph |
  | U-R2 + g − U-R2 | the filter on it |
  | U-D1 − D1 | the walk |
  | U-R2 + g − V0 | against the earlier method |
  | U-R2 + crf − R2 + crf | the DenseCRF read-out |
  | no gate: U-R2 + g − R2 + g | the same contrast without the gate |

  Small (< 5%) and not small are reported for the first contrast.

  No pass/fail rule is attached; the results are read descriptively.
- **Compute:** erdos / wald / neumann V100s. Driver: `scripts/jc_d170.py`. Smoke: 2 VOC-Sim images; its numbers are not used.
