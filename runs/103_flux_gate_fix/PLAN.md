# Run 103: fixing NEGATE's gate on FLUX.1-dev (pre-registered 2026-12-22, before any run 103 map exists)

## Why

Run 101 failed both tests: the gate added +0.1 [−0.5, +0.8] on Flux. Run 102 then diagnosed why (exploratory, label-using,
dev94[::2]). These are its findings:

1. **There is room to gain.** A perfect gate lifts both backbones from 53 to 78.
2. **The gate map is poor on Flux.** Among high-seed tokens it separates object from not-object at AUC 0.59, vs 0.83 on SD 1.5.
3. **Some gate layers are wrong.** Four of run 101's six gate blocks (d3, d8, d13, s28) are at chance. With label
   prototypes, the best layers are d12–d18 and s0–s4 (0.80–0.83, as good as SD 1.5). Attention outputs (o) beat queries (q)
   at most blocks.
4. **The label-free profiles capture much less than the features allow.** At the same block: d13 0.52 vs 0.77, d18 0.66 vs 0.80.
   One candidate is impure "object" tokens: run 101 took the top 5% of the word's raw map at each block.

The owner said "Yes, run 103" on 2026-12-22.

**Honesty note.** The candidate blocks and the o feature were picked from run 102's scan, which used dev94[::2] labels. The
dev gains below are therefore optimistic. The evaluation photos (VOC, Context, COCO-Object) were not used by run 102.

## What is fixed (not re-tuned)

**The ungated pipeline** is run 100 part B's arm `s0.5|tn|s0-18|jq.d0-18|tau0.8`:

- 1024 px input, σ 0.5;
- seed = text-only T5 softmax, single blocks 0–18;
- walk graph = image–image attention of the double blocks 0–18, τ 0.8;
- R2 walk (α 0.8, re-seed 0.55), guided filter, threshold 0.55.

**The gate machinery is run 101's** (`scripts/jc_flux101.py`):

- MK4 (object profile vs the nearest of K = 4 negative centroids, sigmoid, gain k);
- the block gates of a group are averaged and clamped;
- the result multiplies the min-maxed seed to the power γ, then min-max and the same walk;
- run 90's 2,260 COCO profile photos, own word plus up to 8 absent words (same seeded sample);
- negatives are the top 1% of each absent word's map at that block;
- fits N (all negatives) or F (drop negatives above the median object similarity of the positives);
- if a word has no profile, no gate is applied, and the count is reported.

## What changes (`scripts/jc_flux103.py`)

- **Gate candidate blocks:** d14, d16, d18 and s0. These replace d3, d8, d13, d18, s9 and s28.
- **Feature**, unit concat over the 24 heads:
  - q, the image query after qk-norm and before the rotary embedding (as run 101);
  - o, the image part of the attention output, before the output projection.
- **Positive ("object") tokens**, the top 5% of the photo's own word:
  - `seed`: that word's text-only map at the same block (run 101's way);
  - `walk`: the word's final ungated map after the R2 walk, the same tokens for every block.

## Search on dev94[::2] (730 items, as runs 100–102)

Score: class-macro mIoU at 0.55, mean over the dev columns (run 101's scorer).

**Stage 3.**

- Arms: gate group {`d` = d14 d16 d18, `all` = d14 d16 d18 s0, `d18`, `s0`} × feature {q, o} × positives {seed, walk} × {N, F},
  with gain 4 and γ 1. That is 32 gated arms.
- References (not eligible): the ungated arm, and run 101's chosen gate `all.raw.N.k8.g0.5` (run 101's fits), in the same pass.
- Winner: the best gated arm (run 101's rule). Its dev gain over the ungated arm and over run 101's gate is reported.

**Stage 4.**

- Arms: gain {2, 4, 8} × γ {0.5, 1, 2} around the stage 3 winner.
- Rule (run 101's): an arm replaces the incumbent only if all of these hold:
  - it is ≥ +0.005 better;
  - the bootstrap lower bound is > 0;
  - no column is more than 0.010 below.

## Evaluation (once, run 101's protocol and code)

**Photos and scoring.**

- The same photos: VOC all; Context and COCO-Object 1,000 photos each.
- The ungated and gated arms come from one pass per item. The ungated map is checked against run 100's capture.
- SD 1.5 rows come from run 100 part A.
- Scoring is the classes-given (GoCA) setting: per-pixel argmax over the photo's classes, background below the threshold,
  semantic mIoU incl. background, void excluded.

**Primary test:** Flux NEGATE (run 103) − SD 1.5 NEGATE, at 0.55, mean of the three sets. Photo bootstrap (1000).
It passes if the 95% lower bound is > 0.

**Secondary test:** Flux NEGATE (run 103) − Flux no gate (same capture), same rule.

**Descriptive only.**

- Run 103's Flux NEGATE − run 101's Flux NEGATE. This uses run 101's capture: same code and GPU type, and the ungated maps
  match to about 2e-4.
- Our usual scoring for all rows, as in run 101.

## What the result means

| Outcome | Reading |
|---|---|
| Primary passes | Flux + the fixed gate beats our SD 1.5 paper method in this setting. Moving to Flux is the owner's call. |
| Secondary only | Run 102's diagnosis is right: the fixed gate helps Flux, but not enough to beat SD 1.5. |
| Both fail | Better layers and cleaner positives are not enough. The profile construction on Flux needs a different idea, or the gate does not transfer. |

## Compute

- Profiles: about 19,300 Flux passes plus one walk per photo, 2 shards on renyi's A100s, about 6 h.
- Profile dump: about 80 GB (4 blocks × 2 features × 2 positive sets, float16). /home has 378 GB free. The dump is deleted
  only after the owner says yes.
