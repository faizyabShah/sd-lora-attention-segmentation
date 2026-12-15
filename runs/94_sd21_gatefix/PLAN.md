# Run 94: fix the gate on SD 2.1 (pre-registered 2026-12-15, before any run 94 map is scored)

## Why

Run 93 failed its primary test. SD 2.1 with NEGATE ended up 0.018 below SD 1.5 (paper settings), averaged over VOC, Context and COCO-Object. The VOC gap alone is −0.036.

The gate is where SD 2.1 loses:

- **Without the gate, SD 2.1 already ties or beats SD 1.5:** VOC +0.008, COCO +0.006, Context −0.005.
- **The gate adds much less on SD 2.1.** On VOC it adds +0.055 for SD 2.1, against +0.099 for SD 1.5.
- **SD 2.1's gate features are poorly spread.** The 8×8 queries have an effective rank of about 10, against about 61 for SD 1.5. The 16×16 up-block queries have about 78, against about 120.

The gate scores each token by its distance to a class profile and to its nearest negative centroid. When a few directions dominate the features, this distance mostly measures those directions.

Run 93 also showed that its development set was too small. On its 100 VOC photos the chosen SD 2.1 settings scored +0.06 above run 76, but on VOC val they were only +0.002 above.

## What changes

Only the gate changes. Everything else is fixed at each backbone's run 93 choice:

- SD 2.1: `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head`, threshold 0.55.
- SD 1.5 (control, given the same search): `t100|r8-16-64|S8-16|p5q1F|g1|tau0.8|a0.8|head`, threshold 0.55.

Profiles come from the same 2260 reference photos (run 92's stored queries, top 5% positive and top 1% negative tokens, with the F filter). The fits use the photos' labels, as always. Inference stays label-free beyond the queried word.

**Gate designs, stage 1:**

1. **Incumbent (`mk4`).** The run 93 head-normalised MK4 gate. Its fits are reused from run 93 at the seed step.
2. **Whitened MK4 (`wh`, λ ∈ {0.01, 0.1, 1}).** For each module, estimate the mean μ and covariance Σ of the pooled profile tokens (positive and negative, all words, head features). Map each feature to `normalize(A(h − μ))`, where `A = (Σ + λ·mean eig(Σ)·I)^{-1/2}`. Then fit MK4 the same way in that space. This undoes the collapse: directions with little variance count as much as the dominant ones.
3. **Logistic gate (`lr`, L2 weight ∈ {1e-3, 1e-2}).** For each word and module, fit a balanced logistic regression on head features: positive tokens against F-filtered negative tokens. The gate is `sigmoid((w·h + b) · gain/4)`.
4. **Gate from several noise steps (`tg`).** Average each module's gate over noise steps before the consensus. The seed stays at its own step.
   - SD 2.1 (seed t200): {100}, {50}, {50, 100, 200}.
   - SD 1.5 (seed t100): {50}, {200}, {50, 100, 200}.
   - Profiles exist for t50, t100 and t200.
5. **Combinations.** `wh` at each λ and `lr` at each weight, all with tg = {50, 100, 200}.
6. **Gate modules.** Groups of modules: `up16` (up_blocks.1 only), `dn16` (down_blocks.2 only), `8+up16`, and `8+dn16`.
7. **Diagnostics only (not eligible).** Each of the 11 low-res modules used alone as the gate source.

**Stage 2:** on the stage 1 winner's gate, search gate source {S8, S16, S8-16, S16-32, S8-16-32} × sigmoid gain {2, 4, 8} × gate power γ {0.5, 1, 2}. Then pick the threshold from {0.45 … 0.65}; it moves only if the gain is ≥ +0.005.

## Development set (dev94)

The dev set is fresh and about three times run 93's size. No photo from earlier labs, dev76, dev92, dev93 or the profile photos is reused.

| Column | Photos |
|---|---|
| VOC train | 300 |
| COCO train (VOC-class items) | 200 |
| Context train | 120 (no held-out-30 class) |
| COCO train, dev30 classes | 200 |

The 30 held-out COCO classes are never developed on.

## Selection rule (each stage)

An arm replaces the incumbent only if all of these hold:

- **Score:** the mean over the 4 columns of class-macro mIoU (guided filter, 0.55) is ≥ +0.005 above the incumbent.
- **Guard:** no column is more than 0.010 below the incumbent.
- **Confidence (new in run 94):** the photo-bootstrap 95% lower bound of (arm − incumbent) is > 0.
- **Gated:** the arm uses a gate.

Diagnostic arms are not eligible.

## Evaluation (once, after selection)

Test sets: VOC val, Context val, COCO-Object val2017, VOC-Sim, COCO-Cap. Context and COCO-Object are each split into 20 VOC / 30 dev / 30 held-out classes.

| Backbone | Arms captured, each without and with the gate |
|---|---|
| SD 2.1 | run 93 settings; run 94 settings |
| SD 1.5 | paper settings; run 94 settings |

All arms of a backbone come from the same capture.

**Primary test:** SD 2.1 run 94 − SD 1.5 paper (NEGATE), mean over VOC / Context / COCO-Object. It passes if the photo-bootstrap 95% lower bound is > 0.

**Secondary, descriptive:**
- SD 2.1 run 94 − SD 1.5 run 94.
- SD 2.1 run 94 − run 93 (the gate fix alone).
- The held-out-30 column.
- Gate gains.
- The stage 1 single-module table.

Adopting any setting is the owner's call. If SD 1.5's own run 94 search also improves it, the paper must say that both backbones were searched the same way.
