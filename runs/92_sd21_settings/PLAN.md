# Run 92: settings for SD 2.1 searched on SD 2.1 (owner request after the 9 Dec JC meeting)

**Question.** NEGATE on SD 2.1-base is below SD 1.5 (run 76: VOC 0.711 vs 0.749, COCO-VOC 0.586 vs 0.600,
other 60 0.521 vs 0.505). Run 76 searched only the noise step, the ungated seed modules and the graph on SD 2.1; the
gate recipe (gate modules, profile fraction, negative fraction, power, walk temperature and decay, threshold) came from
SD 1.5. The SD 2.1 gate gain is smaller (+0.065 vs +0.099 on VOC). Does a search on SD 2.1 itself close the gap?

Code: `scripts/jc_sd92.py`. Work: `/home/shafa/sg_comp/jc_sd92`. Logs: `/home/shafa/sg_comp/tmp/r92/`.
Inference stays label-free; ground truth is used only to score. Profile photos and caption rules are those of runs
42 / 44 / 90 (run 90's 2,260 photos, 80 COCO words + 33 Context words), unchanged.

## Development set (dev92, fixed before any score)

Fresh train photos, chosen by seeded shuffles (seed 92) after removing every photo used by earlier labs (run 54 dev /
conf–conf4, run 76 dev76), every test photo and every profile photo:

- VOC train (segmentation list): 100 photos, all items (20 VOC classes);
- COCO train2017: 110 photos with at least one item of a VOC class; only VOC-class items;
- PASCAL Context train: 50 photos (none from the VOC column); items of every Context class except the 7 that are
  held-out COCO classes (bed, bench, book, cup, keyboard, mouse, truck). Stuff classes are included.

No held-out-60 class enters development. Items have area ≥ 1% (run 54 rule). Context train photos were used by
run 91 (a different question); they are still training photos, not test photos.

## Score

Every dev map is the R2 walk map (re-seeding twice at 0.55), upsampled, guided filter (run 66), thresholded.
Score = mean over the three columns of the class-macro mIoU at 0.55. **Rule at each stage: the best arm replaces the
incumbent only if its score is at least 0.005 higher; otherwise the incumbent stays.** Ties go to the incumbent.

## Stages (each on the stage before; SD 2.1 is the target, SD 1.5 gets the same search as a control)

Incumbents: SD 2.1 = run 76 (t 50, seed 8+16, gate from the 8/16/32 modules, p 5%, q 1%, no F, γ 1, τ 0.6, α 0.9,
0.55). SD 1.5 = paper 2 without F (t 100, seed 8+16+64, gate from 8+16, same rest).

1. **Noise step × seed modules × gate source.** t ∈ {50, 100, 200}; seed modules {16, 8+16, 16+32, 8+16+32, 16+64,
   8+16+64, 8+16+32+64}; gate source {none, 8, 16, 32, 8+16, 16+32, 8+16+32} (consensus of the gates of those
   modules, as runs 36/76). Profiles are refit at every t with the base recipe (p 5%, q 1%, no F). 147 arms.
2. **Profiles.** Profile fraction p ∈ {2.5, 5, 10}% × negative fraction q ∈ {0.5, 1, 2}% × F (run 90) off/on, K = 4.
   18 arms + ungated.
3. **Gate power and walk.** γ ∈ {0.5, 1, 2} × τ ∈ {0.4, 0.5, 0.6, 0.8, 1.0} × α ∈ {0.8, 0.9, 0.95}. 45 arms + ungated.
4. **Threshold** of the final read-out ∈ {0.45, 0.475, …, 0.65} on the stage-3 choice (the re-seeding threshold
   inside the walk stays 0.55).

Profiles at each t come from one pass over the 2,260 profile photos storing, per photo and 8/16/32 module, the top-10%
positive and top-2% negative queries sorted by attention (smaller fractions are prefixes). Check: the base recipe at
t 50 (SD 2.1) must reproduce run 76's profiles, and at t 100 (SD 1.5) runs 42 / 44's (reported as max |diff|).

Many arms are compared on one dev set, so the dev winner is optimistic; that is why the test sets below are scored
only once, after all four stages are fixed.

## Evaluation (once, after stage 4)

PASCAL VOC val, PASCAL Context val, COCO-Object val2017 (also split 20 VOC classes / 60 other), VOC-Sim and COCO-Cap
images (processed as photos, as runs 75 / 87). Per backbone, one capture holds old and new settings, each ungated and
gated (same items, same GPU). Scored with run 66's scorer (guided filter; old settings at 0.55, new at their chosen
threshold). Checks: SD 2.1 old reproduces run 76's VOC maps; SD 1.5 old reproduces run 66's.

- **Primary:** mean over the three real sets of SD 2.1 new − old (NEGATE), photo bootstrap; passes if the 95% lower
  bound is > 0.
- **Secondary (descriptive):** SD 2.1 new vs SD 1.5 paper settings per set; SD 2.1 gate gain new vs old; SD 1.5
  searched vs paper.

Whether any new setting goes into the paper is the owner's decision. Nothing about SD 1.5's paper settings changes
in this run.
