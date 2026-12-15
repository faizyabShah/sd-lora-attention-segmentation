# Run 93: make NEGATE on SD 2.1 at least as good as on SD 1.5

Owner request (2026-12-15), after run 92 failed: SD 2.1 is the stronger backbone and must not be worse than SD 1.5.
Find why, fix it, search broadly; overnight compute on the cluster is fine. Code: `scripts/jc_sd93.py`.

## What we know before this run

- Ungated, the two backbones tie (run 92 eval, R2 walk, threshold 0.55): VOC 0.646 vs 0.650, Context 0.362 vs 0.378,
  COCO-Object 0.514 vs 0.489. The gap is in the gate: gate gain on VOC +0.065 (SD 2.1, run 76) vs +0.099 (SD 1.5).
- Run 92's search (dev set: VOC classes and Context only) raised VOC +0.027 and Context +0.029 but lost 0.072 on COCO's
  60 other classes. The dev set had none of them.
- Query geometry (scratch diagnostic `tmp/r93/diag_q.py`, 150 profile photos, stored top queries): SD 2.1 splits the
  same widths into 64-wide heads (5 / 10 / 20 heads vs SD 1.5's 8). Its 8 x 8 mid-block queries collapse: effective rank
  10–11 vs 61–62, mean cosine 0.71–0.74 vs 0.38–0.40. The 16 x 16 decoder queries have lower rank (77–80 vs 117–125).
  Other modules are similar. Cosine gates in a collapsed space separate object and background poorly.

## Dev set (dev93)

Fresh photos (none from earlier labs, run 92's dev92, the profile photos or the test sets):
- VOC train 100 photos (all VOC classes); COCO train 110 photos (VOC-class items); Context train 50 photos (every
  Context class except the held-out 30 below).
- **coco60d**: COCO train photos (120) of 30 of COCO's 60 other classes. The 60 are split 30 / 30 with
  `random.Random(93).sample(sorted(UNSEEN), 30)` (owner yes, 2026-12-15). The other 30 (H30) are never used for
  development: no dev item, no Context item. The split is written to `<W>/dev93/split30.json` and copied here.

Score = mean over the four columns of the class-macro mIoU (guided filter, threshold 0.55), photo bootstrap 2,000.

## Search (each backbone; SD 1.5 gets the same search as a control)

Greedy stages, each starting from the previous winner (stage 1 starts from run 76 / paper settings):

1. noise step t ∈ {50, 100, 200} × seed modules (7 families) × gate source (none + 6), raw gate (run 92 stage 1).
2. gate feature space ∈ {raw, head, cg, hcg, ci, hci} × {p5q1N, p5q1F}:
   - head: each head's query unit-normalised, concatenated / √H;
   - cg / hcg: minus the global mean query of the 2,260 profile photos (raw / head), renormalised;
   - ci / hci: minus the photo's own mean query (the profile photo for profiles, the test image at inference).
   All are label-free; the mean queries come from a pass over the same unlabelled profile photos.
3. profile / negative fractions p ∈ {2.5, 5, 10}% × q ∈ {0.5, 1, 2}% × F (run 90 filter) in the chosen feature space.
4. gate source (6) × sigmoid gain ∈ {2, 4, 8} (run 42: 4) × gate power γ ∈ {0.5, 1, 2}.
5. walk graph ∈ {up3 (as before), all64 (+ down_blocks.0 64 x 64 self-attention), up3up2 (+ up_blocks.2 32 x 32,
   head-mean operators), up2 (32 x 32 only)} × τ ∈ {0.4, 0.5, 0.6, 0.8, 1.0} × α ∈ {0.8, 0.9, 0.95}.
6. noise draws averaged ∈ {1, 2}; then the threshold (0.45–0.65).

**Stage rule.** Among gated arms with no dev column more than 0.010 below the incumbent, the best mean replaces the
incumbent only if it is ≥ 0.005 better. Threshold: the best replaces 0.55 only if ≥ 0.005 better.

## Evaluation (once, after both searches are fixed)

PASCAL VOC val, PASCAL Context val, COCO-Object val2017 (split into 20 VOC / 30 dev / 30 held-out classes), VOC-Sim,
COCO-Cap. Each backbone runs its old settings (SD 2.1: run 76; SD 1.5: paper) and its run 93 settings, ungated and gated,
in one capture. Old-settings maps are checked against run 92's captures.

- **Primary:** mean over VOC, Context and COCO-Object of SD 2.1 (run 93, NEGATE) − SD 1.5 (paper, NEGATE);
  pass if the 95% lower bound > 0.
- Secondary (descriptive): the same against SD 1.5 with its own run 93 settings; every set and COCO group; the 30
  held-out classes; generated sets; gate gains.
- Adoption for the paper is the owner's call. If SD 1.5's own search also improves it, the paper must say both
  backbones were searched the same way.
