# Run 110: SD 2.1 gate on richer UNet features (pre-registered before any number)

Code: `scripts/jc_sd110.py`. Work: `/home/shafa/sg_comp/jc_sd110`. Logs: `/home/shafa/sg_comp/tmp/r110`.

## Why

- **Without the gate, SD 2.1 already matches SD 1.5** on the three real sets (run 94 and run 109 test captures). The difference over VOC, Context and COCO averages +0.006.
- **SD 2.1 NEGATE is −0.030 below SD 1.5 NEGATE.** All of that gap is the gate: SD 2.1's gate adds +0.059, SD 1.5's adds +0.094.
- Most of the loss is on objects covering more than 10% of the image.
- **Run 109 failed.** Smoothing the gate (pooling, walking it along the graph, adding a floor) changed nothing on dev. So the problem is not spatial noise. The gate's *features* separate true from false activations less well.
- **What the gate reads now:** SD 2.1's gate reads the cross-attention queries of `up_blocks.1` at 16 × 16. Its 8 × 8 queries collapse (run 94 measured an effective rank of about 10 vs 61 on SD 1.5).
- **What the literature says about SD 2.1:** DIFT (Tang et al. 2023) found that SD 2.1's most semantic features are the *output* of `up_blocks.1` at t ≈ 261, averaged over noise draws. The query projection is a narrow subspace tuned to match text, not to separate objects.

## What changes

Only the gate's feature source changes, and only on SD 2.1.

**Fixed (SD 2.1 run 94 choice):** seed `t200|r16`, graph walk (τ 0.6, α 0.9), the MK4 profile gate recipe, gain 4, power 1, and the threshold rule.

**Gate recipe, unchanged:**
- positive profile = mean of the top 5% word-attention tokens on profile photos where the word is present;
- negatives = the top 1% on photos where the word is absent, with the F filter, then 4 spherical k-means clusters;
- profile photos = run 90's 2260 photos.

**Feature points.** The word attention used to choose profile tokens is taken at the same resolution as the feature.

| Point | What | Side | Word attention from |
|---|---|---:|---|
| Q16 | `up_blocks.1` cross-attention queries (incumbent features, refitted as a check) | 16 | the same module |
| X16 | input of those cross-attentions (normed hidden state, before the query projection) | 16 | the same module |
| R16 | output of the three `up_blocks.1` transformers (residual stream) | 16 | the same module |
| D32 | output of `up_blocks.1` after its upsampler (DIFT's feature) | 32 | mean of the 3 `up_blocks.2` cross-attentions |
| M8 | mid-block output (residual stream; its queries collapse) | 8 | mid-block cross-attention |

**Sources** (gates averaged across points, as the incumbent's consensus): Q16, X16, R16, D32, M8, R16+D32, X16+M8, Q16+D32.

**Settings crossed with each source:**
- normalisation g (each 64-channel group unit-normalised, as the incumbent's head features) or c (global profile mean subtracted first);
- gate step 200 (the seed step) or 261 (DIFT's step).

That gives 8 × 2 × 2 = 32 arms. On top, 6 arms average the gate over 4 noise draws: Q16, D32 and R16+D32, normalisation g, step 200 or 261. The incumbent and the ungated map make 40 arms in all.

## Selection (dev94, 1460 items; run 94 / 109 rule)

1. **Arm.** An eligible gated arm replaces the incumbent only if:
   - it is ≥ 0.005 better on the mean of the four dev columns (class-macro mIoU at 0.55, guided filter);
   - its bootstrap 95% lower bound vs the incumbent is > 0;
   - no column is more than 0.010 below the incumbent's.

   If several arms qualify, the highest score wins.
2. **Threshold.** Then the threshold: the best of 0.45–0.65 replaces 0.55 only if it is ≥ 0.005 better.

**Incumbent checks:** the incumbent must reproduce the stored run 94 dev maps (max |diff| < 0.05). The refitted Q16|g|t200 arm is also compared with the incumbent; this check is descriptive.

## Evaluation (once)

- **If an arm is adopted:** SD 2.1 inc-n, inc-g and new-g go into one capture on PASCAL VOC, PASCAL Context, COCO-Object, VOC-Sim and COCO-Cap, with the run 44/66 items. inc-g is checked against the stored run 94 capture.
- **If the incumbent is kept:** there is no capture, and the report uses run 94's saved SD 2.1 capture.
- **Reference:** SD 1.5 NEGATE, run 94 settings, from its saved capture of the same items.

## Tests

**Primary:** SD 2.1 run 110 NEGATE − SD 1.5 run 94 NEGATE, mean over VOC, Context and COCO. Photo bootstrap (2000). Non-inferiority: the 95% lower bound must be > −0.010.

**Secondary:**
1. SD 2.1 run 110 − run 94 NEGATE, same capture, mean over the three real sets: lower bound > 0.
2. SD 2.1 run 110 NEGATE − SD 1.5 NEGATE on VOC-Sim and COCO-Cap (mean): lower bound > −0.010.

**Descriptive:**
- gate gain by object size;
- the Context and COCO 20 / 30-dev / 30-held-out class splits;
- the full dev table.

## Readings, fixed in advance

| Outcome | Reading |
|---|---|
| Primary passes | A better-read gate brings SD 2.1 NEGATE level with SD 1.5. Next: a descriptive SD 1.5 control with the same feature source, and Faiz's call on the paper. |
| Arm adopted, secondary 1 passes, primary fails | The feature source helps but does not close the gap. Report how much of the −0.030 is recovered. |
| Arm adopted, secondary 1 fails | The dev gain did not transfer to test, as run 92's coco60d gain did not. |
| Incumbent kept | Richer feature points do not improve SD 2.1's MK4 gate. The bottleneck is the profile recipe or SD 2.1's representation, not where the gate reads. |

## Order

1. prof: 4 GPU shards.
2. fit: CPU.
3. dev: 4 GPU shards.
4. score + select.
5. eval: voc 2, context 10, coco 5, gvoc 1, gcoco 2 shards.
6. score.
7. report.

A smoke test on a few items runs first, with its numbers treated as plumbing only.
