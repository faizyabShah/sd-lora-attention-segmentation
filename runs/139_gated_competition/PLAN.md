# Run 139: gated competition. Multi-class with the true class list, vs iSeg. Plan frozen before any fresh-set or real-set scoring

## Why (Context dev diagnosis, run 139a)

- On 200 Context *train* images, the run 131/138 system scores 37.2 with the bgc decoder and 42.4 with iSeg's decoder (isg); iSeg scores 48.1. This matches val (41.1 / 46.0 vs 50.8).
- **Where we lose:** pairs that share pixels (cow / sheep / horse vs grass, train vs track, food vs plate).
- **Cause:** each word gets its own prompt, so its map is normalised alone and nothing makes the words compete for a pixel. iSeg's joint prompt does (one shared softmax).

## Method "gm10" (selected on dev)

For each listed word w (true primary list, as run 131):
1. **Our single-prompt gated seed** B_w, unchanged (NEGATE gate, 8+up16 consensus, cross-attention r8-16-64).
2. **The joint-prompt column** for w, gated per module with w's own gate, giving JG_w. iSeg's text is used: "a photograph of w1 and … and other object and background, ".
3. **Mean seed:** M_w = mm((B_w + JG_w) / 2).
4. **Gated competition** (ours): S_w = softmax_over_listed_words(G_w · M_w / 0.1) · M_w, where G_w is w's 64-res gate.
5. **Walk and decode:** iSeg's walk (8 iterations, entropy 0.015) on w's single-prompt graph; iSeg's decoder (foreground where max > (1 − max)²); argmax over words.

One noise draw (K = 1).

## Dev results (true list, mIoU classes + background), see dev.txt

- **Sets:** Context train dev (200), VOC train 100–300, COCO train2017 dev (200).
- **Selection rule:** the arm with the largest worst-case margin over iSeg across the three sets.

| | Context | VOC | COCO |
|---|---:|---:|---:|
| iSeg (released, per-dataset config) | 48.1 | 77.0 | 52.2 |
| current (base, isg decoder) | 42.3 | 78.4 | 48.1 |
| **gm10** | 50.0 | 79.0 | 53.4 |

## Frozen confirmation (fresh train images, never scored)

- **Sets:** Context train [200:400] (`conf`), VOC train [1300:1464] (`vconf`, 164 images), COCO train2017 `coco_conf` (200). iSeg is run on the same images.
- **Arms:** captured with xj3.py (all arms in one pass). Only gm10, base and iSeg are tested.
- **PASS** requires both:
  - gm10 − iSeg > 0 (point estimate) on all three sets;
  - gm10 − base, 95% paired bootstrap lower bound > 0 on Context.
- **Reported:** every Δ with its 95% CI.

## Then the full real sets, frozen now

- **Sets:** run 131's items, VOC val (1,409), COCO val2017 (4,571), Context val (5,104). gm10 and base are captured by xr3.py in one pass; iSeg = run 131's iSeg-given maps.
- **PRIMARY:** gm10 − iSeg per set, paired bootstrap. Ours passes iSeg on a set if the 95% lower bound > 0.
- **Overall claim "better than iSeg everywhere":** all three lower bounds > 0.
- **Also reported:** gm10 − base; Task 1.
- The full run is submitted whatever the fresh result is (owner instruction); the fresh result is reported alongside it.
