# Run 81: does the gate improve a CLIP seed? (owner request, 2026-12-02)

Several training-free segmentors start from a CLIP map: NERVE, NACLIP, SCLIP. Paper 2's conclusion says the gate applies to any model whose attention can be read for an arbitrary word, but it has only been tested on diffusion models.

This lab asks two questions:

1. **A. Plug-in:** does our diffusion gate improve a CLIP seed?
2. **B. Transfer:** does a gate built the same way in CLIP's own feature space improve it?

This is a **descriptive development lab** on 100 fresh train photos. Nothing is promoted here. A benchmark measurement would be a separate registered run.

## Set (`dev81`)

- **Photos:** 100 fresh train photos.
  - 50 from VOC train (segmentation list);
  - 50 from COCO train2017.
- **Drawing:** run 54's code and pool order, continuing after dev–conf4, dev76 and dev78. It excludes every val item, every profile photo and every earlier lab set.
- **Items:** every class with ≥ 1% of the photo.

## CLIP seeds

| Setting | Value |
|---|---|
| Backbones | NACLIP and SCLIP, as released: their modified ViT-B/16 (NACLIP: reduced architecture, neighbourhood attention, Gaussian std 5; SCLIP: correlative self-attention) |
| Input | photo resized to 448 × 448, one forward pass. This is a fixed read-out, not the released slide / multi-class inference. |
| Features | patch tokens, ℓ2-normalised: 28 × 28 × 512 |
| Word embedding | mean of the repo's ImageNet templates for the prompt word (the same word as our SD prompt) |
| Seed | cosine of each patch to the word's embedding, bilinear to 64 × 64, min-max. One word only; no other class names. |

## Gates

| Arm | Map |
|---|---|
| `-` | the CLIP seed, no gate |
| **A** | `mm(seed × G_SD)`, where `G_SD` is paper 2's SD 1.5 low-resolution consensus gate, bilinear to 64 × 64 |
| **B** | `mm(seed × G_CLIP)`, where `G_CLIP` is the gate (Eq. 1, β 4, γ 1, nearest of 4 centroids) computed on the CLIP patch features, bilinear to 64 × 64 |
| AB | both gates |

Both gates multiply the min-maxed seed once, because a CLIP seed has no modules to gate separately.

**G_CLIP profiles** follow run 42's recipe in CLIP's feature space:

- **Photos:** the same 1,600 reference photos (20 per class), each with its list of negative words.
- **Object profile:** mean of the top 5% patches by the photo's own word, over its 20 photos.
- **False activations:** the top 1% patches by each negative word on every photo whose captions do not mention it, clustered with spherical k-means (K = 4) using run 42's cluster rule.

## Read-out

Every seed goes through the same propagation:

- **Walk:** R2 on SD 1.5's last decoder self-attention (τ 0.6, α 0.9, 60 steps, two re-seeding rounds). The SD pass is the same one that gives `G_SD`.
- **Scoring:** class-macro mIoU at 0.55 on the 64 × 64 map, no filter, for the VOC and COCO columns. The seed alone is also scored.
- **Reference:** SD 1.5 without the gate (`u-`) and NEGATE (`ours`, per-module gate), from the same pass.

## Reported

- mIoU of every arm, seed and R2.
- Gate − no gate on the same seed, with 95% paired photo-bootstrap intervals (2,000).
- Each gated CLIP arm − NEGATE.

**Lead (registered):** a CLIP gate arm is a lead if:

- its mean R2 Δ over the two columns is ≥ +0.020 vs the same seed without a gate; and
- neither column's 95% upper bound is below 0.

A lead only qualifies the arm for a separately registered benchmark run.

## Not in this lab

- NERVE's own seed. Its pipeline is multi-class with dataset class lists and SD 2.1.
- PASCAL Context. Both can follow if there is a lead.

## Checks

- **Smoke** (40 profile photos, 3 dev81 items, both backbones), in a separate work directory.

## Compute

| Step | Resource |
|---|---|
| CLIP profiles (1,600 photos × 2 backbones) | about 0.5 GPU-hour |
| CLIP seeds | minutes |
| SD 1.5 pass + walk on dev81 | about 0.2 GPU-hour |
| Fit and scoring | CPU |

Any GPU node (owner, 2026-12-02). All arms of an item come from one pass on one node, so comparisons stay within one capture; shards may land on V100 or A100.
