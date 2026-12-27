# Run 112: self-positive gate + in-object coverage (pre-registered before any number)

Code: `scripts/jc_sd112.py`. Work: `/home/shafa/sg_comp/jc_sd112`. Logs: `/home/shafa/sg_comp/tmp/r112`.
Owner chose this run on 2026-12-27 ("Both in one run"), after run 111.

## Why

- **The gate's object example is weak (run 111).** The gate compares each pixel with a profile mean built from other photos.
  - Swapping in the photo's own object features (oracle) added +0.089 on SD 2.1 and +0.134 on SD 1.5.
  - Oracle negatives added much less: +0.045 and +0.033.
- **SD 2.1's map covers less of each object.** With a perfect gate, SD 2.1 still trails SD 1.5 on dev: 0.778 vs 0.829.
- **This run tests one label-free lever for each problem, in the same capture:**
  - a photo-specific positive for the gate;
  - seed and walk options that fill the object.
- **Both backbones run.** The self positive should help SD 1.5 too, so the run also reports SD 1.5's change.

## Arms (dev94, 1460 items, each backbone's run 94 choice otherwise)

**Gate. Only the positive changes;** the negatives, MK4 formula, modules and consensus stay as they are.

| Gate | Positive |
|---|---|
| `inc` | profile mean (the method) |
| `sp-<r>-q<q>-b<b>` | (1 − b) × profile mean + b × mean feature of the photo's top-q tokens of region r |

- r = `cg`: cross-attention × method gate, at the module.
- r = `w`: the method's final map (R2 walk), area-pooled to the module side.
- q ∈ {5 %, 10 %}; b ∈ {0.5, 1.0}.
- 8 self-positive gates in all.
- Label-free: the photo's own strongest gate-approved tokens stand in for run 111's oracle in-mask tokens.

**Coverage. Every gate is run under all 9 options.**

| Option | Change |
|---|---|
| `c0` | the run 94 seed and walk |
| `p05`, `p07` | seed ** 0.5 / 0.7 (flatter inside objects) |
| `fill` | seed + 0.5 × consensus gate where the ungated seed ≥ 0.05, re-normalised |
| `famA`, `famB` | other seed resolutions: SD 2.1 r16-32 / r16-64; SD 1.5 r8-16-32-64 / r16-64 |
| `a+` | walk restart alpha + 0.05 |
| `rs45` | re-seeding threshold 0.45 (run 94: 0.55) |
| `rd3` | 3 re-seeding rounds (run 94: 2) |

**Diagnostics, never eligible:** no gate and the perfect gate (mask fraction), each under every coverage option.
- They show whether a coverage option narrows SD 2.1's perfect-gate gap.

**Check:** `inc|c0` must reproduce the stored run 94 dev maps (≤ 0.05).

## Selection, per backbone (dev94; run 94 scoring: class-macro mIoU at 0.55, guided filter, mean of the dev columns)

A candidate replaces the reference only if all three hold:
- it scores at least 0.005 higher;
- the bootstrap 95 % lower bound of the difference is above 0;
- no dev column falls more than 0.010 below the reference.

1. **Stage 1, gate:** the 8 self-positive gates under `c0` vs `inc|c0`. The best adoptable one wins; otherwise keep `inc`.
2. **Stage 2, coverage:** the 8 non-`c0` options on the stage-1 gate vs that gate under `c0`. Same rule.
3. **Threshold:** the best threshold replaces 0.55 only if it is at least 0.005 higher on dev.

## Evaluation

- **Only for a backbone whose choice changed.** One capture per item holds no gate, run 94 NEGATE and run 112 NEGATE.
- **Sets:** PASCAL VOC val, PASCAL Context val, COCO-Object val2017, VOC-Sim and COCO-Cap. These are the items of runs 94–110.
- **If nothing changes,** the report uses run 94's capture.

## Tests (photo / image bootstrap, 2000)

- **Primary.** SD 2.1 run 112 NEGATE − SD 1.5 run 94 NEGATE (the paper's), mean over the three real sets.
  - Non-inferiority: lower bound > −0.010. This is the same test as runs 109–110.
- **Secondary 1.** SD 2.1 run 112 − run 94 NEGATE, same capture, real sets: lower bound > 0.
- **Secondary 2.** SD 2.1 run 112 − SD 1.5 run 94, mean over VOC-Sim and COCO-Cap: lower bound > −0.010.
- **If SD 1.5's choice changes:**
  - **Secondary 3.** SD 1.5 run 112 − run 94, same capture: real sets lower bound > 0; generated sets lower bound > −0.010.
  - **Secondary 4.** SD 2.1 run 112 − SD 1.5 run 112, real sets: lower bound > −0.010.
  - Changing the paper's method is Faiz's call.
- **Descriptive:**
  - subsets (COCO and Context: 20 VOC, 30 dev and 30 held-out classes);
  - change by object size;
  - the dev gate × coverage table.

The held-out COCO-30 classes are used only in this final evaluation, never in selection. A smoke test on a few items runs first; its numbers are plumbing only.
