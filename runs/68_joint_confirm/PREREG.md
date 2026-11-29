# Run 68: joint-prompt seed, confirmation on fresh real photos, plus generated images (pre-registration)

Committed before any score of JT on the sets below. Paper 2's method stays re-seeding + guided filter (R2g, protocol section 142) unless the owner decides otherwise.

## 1. Why

- **Run 67 finding:** iSeg's real-photo edge comes from putting the photo's true classes in one prompt. iSeg with the queried class only scores −0.050 below ours on the dev photos; with all classes, +0.018.
- **The lead:** a joint prompt in our pipeline (lab 18, JT): +0.013 [+0.003, +0.026] on run 59's 240 dev photos (in-sample). Small items +0.027, not-small +0.001.
- **Information used:** the photo's other classes, i.e. image-level labels. This is the same information as iSeg's "class given" row. JT is therefore a **classes-given** setting, not label-free, and will be reported as such.

## 2. Candidate JT (fixed here; as lab 18)

- **Prompt:** "A photograph of a w1 and a w2 … and a wn".
  - The words are the photo's items in `items.json` order, from run 44's keyword map.
  - One pass per photo, with the same model, noise, timestep and resolution as the item passes (scripts/jc_cap67.py, mode joint).
- **Seed:** for each cross-attention module, the joint pass's head-mean attention on the item's word tokens, times the item's own MK4-LR gate (γ 1, from its own pass). Upsample to 64 × 64, sum over modules, min-max.
- **Then, unchanged:** the item's own D1 graph, two re-seeding rounds at 0.55, the guided filter (r 2%, eps 1e-3), and threshold 0.55.
- **Reference:** R2g from the same item pass.

## 3. Test J: real photos (conf4)

- **Set:** conf4, 80 fresh train photos (27 VOC, 27 Context, 26 COCO train2017; 199 items, 171 in photos with ≥ 2 items).
  - Drawn earlier with run 54's procedure.
  - Not captured or scored before this commit.
  - Captured now with jc_lab54 capture; the joint passes run on the same node.
- **Contrast:** JT − R2g, class-macro mIoU at 0.55, with 2,000 paired photo bootstrap samples (Board).
- **Pass if both hold:**
  1. the one-sided p (share of bootstrap Δ ≤ 0) is below 0.05;
  2. the not-small Δ is ≥ −0.005.
- **Power:** limited. Only multi-item photos can change, and the dev effect was +0.013. A fail is reported as a fail, and nothing is re-tuned on conf4.

## 4. Generated images (descriptive, label-free)

- **Competitors:** on generated images the competing words come from the generation caption, which is an input. That makes this label-free.
- **Set:** all COCO-Cap images (both halves) whose caption mentions another of the 20 VOC classes (run 43's split `mention`): 208 of 707.
  - **Joint attribution text:** "<class> and <c2> and … and <cn>".
  - **Capture:** regenerated once (scripts/jc_d168.py). JT and R2 come from the same regeneration and the same recorded queries; only the attribution keys differ.
- **Other images:** JT = R2 by construction, for the other 499 COCO-Cap images and all of VOC-Sim. For the overall COCO-Cap number, both arms use run 66's counts for those images, so every image's pair comes from one capture.
- **Reported:**
  - COCO-Cap overall;
  - the 208-image subset;
  - word in / not in prompt;
  - VOC-Sim (Δ = 0 by construction).
- **Rule:** none; descriptive only. This is a further use of COCO-Cap.

## 5. Compute

Renyi is occupied by another user, so the run uses the V100 nodes:
- conf4 item and joint passes: one node;
- generated: erdos / neumann.
