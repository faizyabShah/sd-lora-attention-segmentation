# Run 105: label-free negatives for NEGATE's gate on Flux (pre-registered 2026-12-23, before any run 105 map exists)

## Why

Run 104 (exploratory, label-using, dev94[::2]) found the cause of runs 101 and 103's failure. It measured the gate's AUC
among high-seed tokens (object vs not):

- On Flux, the gate's absent-word negatives make it worse than having no negatives at all: profile only 0.765, profile +
  absent-word negatives 0.697 (run 103's gate). On SD 1.5 the same negatives help: 0.678 → 0.754.
- On Flux, the profile plus the photo's real false activations (high seed, off the object) reaches 0.783, close to the
  label upper bound of 0.798. So the profiles are fine; the negatives must look like real false activations.

The owner chose "Label-free only" on 2026-12-23: no masks, at fitting or at inference.

## What is fixed (run 103's, not re-tuned)

- The ungated pipeline: run 100 part B's arm `s0.5|tn|s0-18|jq.d0-18|tau0.8` (σ 0.5, text-only T5 seed over single blocks
  0–18, d0–18 image–image graph with τ 0.8, R2 walk, guided filter, threshold 0.55).
- The gate machinery: MK4 (object profile vs the nearest of K = 4 negative centroids, sigmoid, gain k), block gates of a
  group averaged and clamped, multiplying the min-maxed seed to the power γ, then min-max and the same walk. No profile
  for a word → no gate, counted and reported.
- Run 90's 2,260 COCO profile photos and their own words (photo tags, as NEGATE already uses them).
- Gate candidate blocks d14, d16, d18 and s0; features q (pre-RoPE query) and o (attention output).
- **Positives:** run 103's `walk` (top 5% of the own word's ungated R2 map), chosen by run 103. Fixed here.

## What changes: the negatives (`scripts/jc_flux105.py`)

Both come from the same profile photo and the same pass as the positives, using only the model's own maps:

- **`wr` (walk-rejected):** tokens where the own word's min-maxed seed is ≥ 0.4 but its ungated R2 map is < 0.55, i.e.
  high-seed tokens that the method itself calls background (on the 64 × 64 grid, before the guided filter). At most 5% of
  the tokens, highest seed first. This is the label-free counterpart of run 104's real false activations (seed ≥ 0.4,
  off the object).
- **`ctx` (context):** 1% of the tokens with R2 < 0.55, seeded random sample (predicted background, any seed).

Fits N (all negatives) or F (drop negatives above the median object similarity of the positives), K = 4 centroids.
A word with fewer than 4 negative tokens gets no fit (counted).

No absent-word passes are needed, so the profile pass is one forward per photo.

## Search on dev94[::2] (730 items, as runs 100–104)

Score: class-macro mIoU at 0.55, mean over the dev columns (run 101's scorer).

**Stage 3.**

- Arms: gate group {`d` = d14 d16 d18, `all` = d14 d16 d18 s0, `d18`, `s0`} × feature {q, o} × negatives {wr, ctx} × {N, F},
  gain 4, γ 1. That is 32 gated arms.
- References (not eligible), same pass: the ungated arm, and run 103's chosen gate `s0.q.walk.F.k4.g1` (run 103's fits,
  absent-word negatives).
- Winner: the best gated arm (run 101's rule). Its dev gain over the ungated arm and over run 103's gate is reported.

**Stage 4.** Gain {2, 4, 8} × γ {0.5, 1, 2} around the winner, run 101's replacement rule (≥ +0.005, bootstrap lower
bound > 0, no column more than 0.010 below).

## Evaluation (once, run 101's protocol and code)

- Same photos: VOC all; Context and COCO-Object 1,000 photos each. Ungated and gated arms from one pass per item.
- Classes-given (GoCA) setting: per-pixel argmax over the photo's classes, background below the threshold, semantic mIoU
  incl. background, void excluded. SD 1.5 rows from run 100 part A. Photo bootstrap (1000).

**Primary test (changed from runs 101/103, decided now):** Flux NEGATE (run 105) − Flux no gate, at 0.55, mean of the three
sets. It passes if the 95% lower bound is > 0. Reason: run 105 asks whether the gate now works on Flux at all.

**Secondary test:** Flux NEGATE (run 105) − SD 1.5 NEGATE, same rule.

**Descriptive:** run 105 Flux NEGATE − run 103 Flux NEGATE (separate captures); our usual per-item scoring.

## Descriptive diagnostic (label-using, not used for any choice)

Run 104's high-seed AUC on dev94[::2] with run 105's fits: P, P + FA, P + wr, P + ctx, next to run 104's P + aw, and
cos(FA, nearest centroid) for each negative type. It runs in parallel with stage 3 and does not feed the search.

## Readings, fixed now

| Outcome | Reading |
|---|---|
| Primary passes | Label-free negatives fix the gate on Flux. |
| Primary fails, but P + wr (or ctx) AUC ≥ P + aw + 0.05 | Better gate map, but it does not turn into mIoU; look at how the gate is applied. |
| Primary fails and P + wr / ctx AUC is not better than P + aw | These negatives are not close enough to real false activations. |

## Compute

- Profiles: renyi A100, 2 shards, one forward per photo (about 2–3 s), ≈ 1 h; about 50 GB of temporary features under
  `/home/shafa/sg_comp/jc_flux105/prof` (deleted only after the owner's yes).
- Fits, AUC, dev stages, capture, counts and report: as run 103 (about 9 h end to end).
