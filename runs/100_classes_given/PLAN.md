# Run 100: our pipeline in the scaling paper's setting (pre-registered 2026-12-20, before any run 100 map is scored)

## Why

The scaling paper (GoCA, CVPR 2026, `relevant literature/2603.06178v3.pdf`, code in `other repositories/goca`) reports that
newer backbones segment better once layers are weighted automatically and special tokens are rescaled:
VOC / Context / COCO-Object = SD 1.5 60.7 / 40.4 / 39.2, SDXL 65.6 / 42.3 / 44.3, Flux 70.7 / 51.1 / 48.1.

Its released code works in a different setting from ours:

- the classes present in each photo are read from the label map and put in the prompt (`captioner.py`, `existent_objects_gt`);
- each pixel takes the highest-scoring present class, with a background channel set by a threshold;
- mIoU is computed over a sweep of background thresholds and includes the background class.

Our usual protocol also queries only classes that are present, but scores each class's binary mask on its own
(class-macro mIoU over (photo, class) items with area ≥ 1%). The owner asked to run our pipeline in GoCA's setting,
on SD 1.5 and, if possible, Flux (not SD 3.5).

## Part A: SD 1.5 (no search, no new settings)

- **Method:** paper 2's adopted SD 1.5 settings (run 94 `new`, protocol 144), without the gate and with it (NEGATE).
  Nothing is tuned in this run.
- **Maps:** run 94's eval capture already holds every primary item (class area ≥ 1%). This run captures the remaining
  non-primary items of the same photos with the same code and settings (VOC 201, Context 3,277, COCO-Object 4,196 items),
  so every present class of every photo has a map. Shard 0 of each set first recomputes 3 run 94 items and prints the
  difference (check only; GPUs may differ slightly).
- **Combination:** per photo, each class map → bilinear to photo size, min-max, guided filter (as run 94 scoring);
  per pixel, the class with the highest value; background where that value is below the threshold.
- **Metric:** semantic mIoU over the dataset's classes plus background (VOC 21, Context 60 with label 0 as background,
  COCO-Object 81), intersections and unions summed over all photos of the set, void excluded (VOC 255, COCO crowd).
  Photo bootstrap (1,000) for intervals.
- **Photos:** VOC val 1,449; Context val 5,104; COCO val2017 photos with at least one annotated object (4,752 of 5,000).
- **Thresholds:** 0.55 (our fixed threshold) is the main number. The best threshold per set from {0.30 … 0.80} is also
  shown, labelled as using the labels, because GoCA's code reports a threshold sweep.

**Reported (descriptive, no pass/fail):** NEGATE and no-gate mIoU at 0.55 and at the best threshold; gate − no gate
(same capture); foreground-only mIoU; GoCA's published numbers alongside, marked as a different paper's photos and
protocol (so not a paired comparison).

## Part B: Flux (FLUX.1-dev; added 2026-12-20 after the licence was accepted, before any Flux map is scored)

**Pipeline (`scripts/jc_flux100.py`), our SD 1.5 pipeline ported, no gate:**
- One pass per class word, prompt "A photograph of a {word}" (T5 max length 512, guidance 3.5), photo resized to
  1024 × 1024, so the image tokens form a 64 × 64 grid, the same grid as SD 1.5's walk. Flow-matching noise at level σ
  (fixed noise seed).
- Seed: the word's T5 tokens' attention from image queries, averaged over heads and a block group, either softmax over
  the text keys only (`tn`) or the joint softmax over text and image keys (`jt`).
- Walk graph: per-head image-to-image attention (`jq`) or per-head attention-output cosine (`of`, run 99's winner on
  SD 3.5), averaged over a block group.
- R2 re-seeding walk with SD 1.5's adopted alpha 0.8 and re-seeding threshold 0.55; guided filter; threshold 0.55.

**Development (dev94, every second item: 730 items; held-out-30 classes never used):**
- Stage 1, 36 arms: σ ∈ {0.15, 0.3, 0.5} × seed type {tn, jt} × seed blocks {double 0–9, double 10–18, single 0–18,
  single 19–37, double 0–18, all 57}, graph fixed at `jq` double 0–18, τ 0.8. The best arm is taken (no incumbent:
  first port).
- Stage 2, 17 arms: on the stage 1 seed, graph source {jq, of} × blocks {double 0–9, double 10–18, single 0–18,
  single 19–37} × τ {0.4, 0.8}, plus the stage 1 graph as incumbent. An arm replaces it only if ≥ +0.005 on the dev
  score (mean over columns of class-macro mIoU at 0.55), bootstrap lower bound > 0, and no column down by more than 0.010.

**Evaluation (classes-given setting, exactly as part A):** VOC val all 1,449 photos; Context val and COCO-Object val
1,000 random photos each (seed 100, fixed in code); every item of each chosen photo. SD 1.5 rows are part A's counts on
the same photos (no new SD 1.5 capture).

**Primary test:** Flux (no gate) − SD 1.5 (no gate), semantic mIoU incl. background at 0.55, mean over VOC / Context /
COCO-Object; passes if the photo-bootstrap 95% lower bound is > 0.
**Secondary:** Flux (no gate) − SD 1.5 NEGATE, same rule.
**Descriptive:** best-threshold rows (use labels), foreground-only numbers, GoCA's published numbers.

**Pre-registered recommendation (owner decides):**
- Primary and secondary pass → Flux without a gate already beats our paper method in this setting; port the gate to
  Flux next.
- Primary passes only → Flux's maps are better than SD 1.5's before the gate; refitting the gate on Flux is the next test.
- Primary fails → in our pipeline Flux is not better than SD 1.5 even with the classes given; report it as a limitation.

## Not changed

BRACE untouched. Inference stays label-free beyond the class words, which this setting gives, as GoCA's does.
Held-out COCO-30 classes are not developed on (nothing is developed in part A).
