# Run 101: NEGATE's gate on FLUX.1-dev, classes-given setting (pre-registered 2026-12-21, before any run 101 map exists)

## Why

Run 100 part B. In the classes-given (GoCA) setting, Flux without a gate beats SD 1.5 without a gate: +3.3 [+2.2, +4.3], so the primary passed. It does not beat SD 1.5 NEGATE: −3.7 [−4.8, −2.7], so the secondary failed.

The pre-registered consequence was "refitting the gate on Flux is the next test". The owner said yes on 2026-12-21.

Known risk: on SD 3.5 (run 95, also an MMDiT), the same gate added only +0.009.

## What is fixed (from run 100 part B, not re-tuned)

The ungated pipeline is part B's chosen arm `s0.5|tn|s0-18|jq.d0-18|tau0.8`:

- 1024 px input, σ 0.5;
- seed = text-only softmax attention of the word's T5 tokens, single blocks 0–18;
- walk graph = image–image attention of the double blocks 0–18, τ 0.8;
- R2 walk with α 0.8 and re-seed 0.55;
- guided filter, threshold 0.55.

## The gate (`scripts/jc_flux101.py`)

**Formula.** Paper 2's MK4: the object profile plus the nearest of K = 4 false-activation centroids, a sigmoid with gain k (`jc_sd93.g_multi`). It is computed on the image queries of each gate block.

**Query features.** Taken after Flux's qk-norm and before the rotary embedding (rotary embedding would make them depend on position). They are concatenated over the 24 heads and unit-normalised, either raw or head-normalised.

**Combination.** The block gates of a group are averaged and clamped to [0, 1]. The result multiplies the min-maxed seed to the power γ (seed-level, as SDXL run 79 and SD 3.5 run 95). The product is min-maxed again and goes through the same walk.

**Missing profiles.** If a word has no fitted profile, the gate is not applied, and the count of such items is reported.

**Profiles.** From run 90's 2,260 COCO train2017 profile photos, at 1024 px and σ 0.5:

- One pass per word with "A photograph of a ⟨word⟩": the photo's own word, plus up to 8 absent words (a seeded sample, seed 101 + image id, as run 95).
- Kept per pass: the top 5% (own word) or top 1% (absent word) of image tokens of that word's text-only map, at each gate candidate block.
- Fit per block, as runs 90/93/95: the object profile is the mean of the positives. K = 4 centroids of the negatives, either all of them (N) or only those below the median object similarity of the positives (F).

**Gate candidate blocks:** d3, d8, d13, d18, s9, s28.

## Search on dev94[::2] (730 items, the dev used in part B)

Score: class-macro mIoU at 0.55, mean over the dev columns (the part B scorer).

**Stage 3.**

- Arms: gate group {dA = d3 d8, dB = d13 d18, s = s9 s28, d = the four double blocks, all six} × feature {raw, head} × {N, F}, with gain 4 and γ 1. That is 20 gated arms plus the ungated reference.
- Winner: the best gated arm, since NEGATE needs a gate (the run 95 rule).
- The winner's dev gain over the ungated arm is reported, not required.

**Stage 4.**

- Arms: gain {2, 4, 8} × γ {0.5, 1, 2} around the stage 3 winner.
- Rule: an arm replaces the incumbent only if all of these hold:
  - it is ≥ +0.005 better;
  - the photo-bootstrap 95% lower bound is > 0;
  - no column is more than 0.010 below.

## Evaluation (once)

**Photos and capture.** The same eval photos as part B: VOC all; Context and COCO-Object 1,000 random photos each, seed 100. Every item of these photos is captured once, with both the ungated and the gated arm from the same pass. The ungated map is checked against part B's capture on 3 items.

**SD 1.5 rows.** Ungated and NEGATE come from run 100 part A, on the same photos.

**Primary scoring.** The classes-given (GoCA) setting of run 100:

- per-pixel argmax over the photo's classes, background below the threshold;
- semantic mIoU incl. background, void excluded, at 0.55;
- the best threshold is also shown, marked as label-using.

**Primary test:** Flux NEGATE − SD 1.5 NEGATE, mean over VOC / Context / COCO-Object. Photo bootstrap (1000). It passes if the 95% lower bound is > 0.

**Secondary test:** Flux NEGATE − Flux no gate (same capture), same rule.

**Descriptive only.** Our usual scoring on the same photos:

- items whose class covers ≥ 1%, each scored alone as a binary mask at 0.55;
- class-macro mIoU, with truth from the label map (approximate: paper 2 uses the run 42/44 masks);
- reported for all four rows.

## What the result means

| Outcome | Reading |
|---|---|
| Primary passes | Flux + gate beats our SD 1.5 paper method in this setting. Whether to move to Flux is the owner's call. |
| Secondary only | The gate helps Flux but not enough. Flux NEGATE stays below SD 1.5 NEGATE. |
| Both fail | The gate does not transfer to Flux (as on SD 3.5); SD 1.5 stays. |

## Compute

- Profiles: about 19,300 Flux passes, 4 shards. All Flux work runs on renyi's A100s.
- The profile dump (about 45 GB, float16) is deleted only after the owner says yes.
