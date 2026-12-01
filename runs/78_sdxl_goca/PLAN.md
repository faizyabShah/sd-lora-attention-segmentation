# Run 78: GoCA's fixes on SDXL (owner request, 2026-12-01)

GoCA (CVPR 2026, arXiv 2603.06178) reports that training-free cross-attention segmentors fail to scale to SDXL. It traces this to two gaps and fixes both:

1. **Head and layer aggregation.** Heads are weighted per pixel by how much each head's output agrees with the module's total output. Modules are weighted by how well their self-attention agrees with a reference query affinity.
2. **Per-pixel rescaling.** The word's score is divided by the summed score of the content-word tokens, then blurred (5 × 5) and min-maxed.

Runs 76 and 77 left SDXL well below SD 1.5 and SD 2.1. This lab tests whether GoCA's fixes improve SDXL's seed and read-out, with and without our gate.

This is a **descriptive** development lab on 100 fresh train photos. Nothing is promoted here. A benchmark run would be a separate, registered step on the owner's decision.

## Set (`dev78`)

- **Photos:** 100 fresh train photos.
  - 50 from VOC train (segmentation list);
  - 50 from COCO train2017.
- **Drawing:** run 54's code and pool order, continuing after dev–conf4 and after dev76. It excludes every val item, every profile photo and every earlier lab set.
- **Items:** every class with ≥ 1% of the photo: 172 items (69 VOC in 18 classes, 103 COCO in 48 classes).

## Fixed

| Setting | Value |
|---|---|
| Model and pass | SDXL base 1.0, t = 100, 1024 px, fixed noise, "A photograph of a {word}", no guidance (runs 76/77) |
| Walk | graph = first block of up_blocks.1.attentions.{0,1,2} attn1; R2 (τ 0.6, α 0.9, 60 steps, two re-seeding rounds) |
| Gate | run 77's chosen consensus gate: T5, profiles from run 77's fit. It multiplies the min-maxed seed at 64 × 64, followed by min-max. |
| Scoring | class-macro mIoU at 0.55 on the 64 × 64 map, no filter, for the VOC and COCO columns |

## Seeds (each without the gate and with it)

| Arm | Seed |
|---|---|
| U60 | run 77's seed: mean over the 60 low-level blocks, head mean, raw word probability |
| U60-Rc | U60 + GoCA rescaling over the content-word tokens ("photograph" + the word) |
| U60-Rt | U60 + the same rescaling over all text tokens (start, end and padding tokens excluded) |
| H60 | GoCA head weights only, mean over the 60 low-level blocks, raw |
| G70 | GoCA head + layer aggregation over all 70 blocks, raw |
| G70-Rc | **GoCA's own SDXL configuration**: head + layer aggregation over 70 blocks, rescaling over content words |
| G70-Rt | G70 + rescaling over all text tokens |
| G60-Rc | GoCA aggregation over the 60 low-level blocks + rescaling over content words |

The implementation follows GoCA's released code (`other repositories/goca/src-main/components/cross_attn_dispatch.py`), using its SDXL settings:

- **Head weights:** `dot-product w/o clamp`.
- **Layer weights:** `dot-product similarity`. The reference is up_blocks.1.attentions.0.transformer_blocks.0's cross-attention query affinity; each module's head-mean self-attention is resized with the key side bilinear and the query side nearest.
- **Rescaling:** `sum-1 rescaling + per-token renorm+`.

GoCA's prompts list several objects. Ours has one word, so content-word rescaling only compares it with "photograph". U60-Rt is our variant for that reason.

## Reported

`result.md` reports, per arm and gate state:

- seed and R2 mIoU, VOC and COCO;
- R2 Δ vs U60 in the same gate state, with 95% paired photo-bootstrap intervals (2,000).

No pass/fail rule is attached. A benchmark measurement of any arm would need its own registration.

## Checks

- **Smoke:** 3 dev78 items. It confirmed 70 blocks (60 low), the gate on 5 of 5 blocks, content tokens at positions 2 and 5, text tokens 1–5, and near-uniform layer weights (top 0.022).
- **U60 without the gate** is run 76's SDXL seed by construction.

## Compute

About 5 GPU-minutes on a V100 (erdos or wald), then CPU scoring.
