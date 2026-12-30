# Run 122b: presence check for absent classes (plan fixed before the confirmation set is scored, 2026-12-30)

Exploratory TRDP work. Pseudo ground truth: SegFormer-B5 Cityscapes. It is used for scoring only, never by the method.

## Rule (chosen on two development sets)

- Development sets:
  - `sdev2`: 48 images, old rank-8/64 LoRA at 0.5.
  - `s_ldev`: 16 images, light LoRA at 0.7.
  - Both had all 18 words queried.
- **Presence check:**
  1. For every queried word, take NEGATE's gated mask (map ≥ 0.55).
  2. CLIP ViT-L/14 classifies two views of the masked region among the 18 class names (3 prompt templates):
     - (a) the bounding-box crop with outside-mask pixels set to the region's mean colour;
     - (b) the mean logits of up to 4 patches of 96 or 64 px lying ≥ 90% inside the mask.
  3. Presence score = the larger of the two softmax probabilities of the word.
  4. Keep the word if the score is ≥ 0.2.
  - CLIP was trained on image-text pairs only, with no masks or boxes.
- **Merge:** stuff masks are painted largest first. Thing masks are painted on top, largest first, so the smallest ends up on top.
- **Development results** (dataset mIoU, 18 classes; base = keep all words, things-first merge):

| Set | all 18, base | all 18, check | prompt words, base | prompt words, check | oracle presence |
|---|---:|---:|---:|---:|---:|
| sdev2 | 11.9 | 22.3 | 18.7 | 24.3 | about 30 |
| s_ldev | 11.5 | 22.2 | 18.6 | 24.5 | about 29–33 |

- **Tried on development and not adopted:**
  - gate retention as the presence score (AUC 0.71, no mIoU gain);
  - grey-masked crop alone (AUC 0.77–0.79);
  - plain box crop;
  - CLIP rank rules;
  - CLIP relabelling of connected regions (+0.5 to +2 on top of the grey-crop check, noisy);
  - SLIC superpixel majority vote (150/400/1000 segments; at best about −1 below the plain merge, so no gain).

## Confirmation set (fresh, not looked at)

- `s_lconf`: light LoRA at 0.7, prompts p1–p8, seeds 300–305, 48 images, all 18 words queried.
  - Generated and segmented before the rule was fixed. Its scores have not been read.
- **Primary:** all-18 query mode, NEGATE with check vs NEGATE base. Image bootstrap with 2,000 resamples, 95% CI.
  - Passes if the CI is above 0.
- **Secondary (descriptive):**
  - prompt-word mode, check vs base;
  - NEGATE with check vs no gate with the same check;
  - all-18 with check vs prompt words base (the earlier report's setting).
- **Code:** `code/confirm.py`, `code/pres.py`, `code/clipfeat.py`.
