# Run 89: co-occurrence negatives for the gate (owner request, 2026-12-05)

Written and committed before any run 89 output is produced. It is not edited after that; amendments go in a dated section at the end.

## Motivation (run 84)

- On COCO's 60 held-out classes, an oracle gate would add 28.0 points, but the gate realises 8% of that (VOC classes of COCO: 37%).
- For the held-out classes, 35% of the ungated seed's off-object mass lies on **other annotated objects** (VOC classes of COCO: 25%; PASCAL VOC: 14%), such as a tie on a person or a fork on a table.
- The gate gives those neighbouring objects almost the same value as background (0.36–0.39 vs 0.32–0.34).

The current negatives are false activations: where the word attends in reference photos **without** its object. They do not specifically describe objects that appear **next to** the object.

**Idea:** find the words that co-occur with the class in the captions of its own reference photos, and add their profiles to the gate's negative centroids. Inference stays label-free: only the class word and captioned reference photos are used, as now.

## Co-occurring words (`cooc`, fixed rule)

- **Reference photos:** the class's 20 caption-matched profile photos (run 42, `items_prof.json`, rank < 20). These are the photos behind the method's object profile.
- **Vocabulary:** the 80 COCO class words with run 42's caption rules (`jc_ov42.mentions`). Excluded: the class itself, and any word whose rule matches inside the class name or vice versa ("dog" matches "hot dog"; without this, "hot dog" would get its own object as a negative).
- **Count:** for each other word v, the number of the 20 photos whose captions mention v.
- **Selection:** the top M words by count, ties broken by name, keeping only words mentioned in at least 3 of the 20 photos. M ∈ {1, 3}.

## Negative profiles for a co-occurring word v (per module m)

| Arm | Extra negative centroid per v |
|---|---|
| `P` (profile) | v's own object profile, from run 42's fit (`fit.pt`, 20 photos), i.e. what v looks like in its own photos. No new pass. |
| `A` (in context) | In the class's reference photos whose captions mention v: the top 5% of queries by v's attention (`TOP_OBJ`, as the object profile), summed and divided by their count (run 42's object-profile construction). This is what v looks like next to the class. |

- **Gate:** the method's gate, with the extra centroids appended to the 4 false-activation centroids: `M.g_multi(q, mo, cat(C4, extras))`. Everything else is unchanged: low-resolution consensus, γ = 1, uniform module weights, R2 walk, edge-aware filter, threshold 0.55.
- A class with no co-occurring word (none mentioned in 3 photos) keeps the method's gate unchanged.

## Stage 1: development (COCO train2017, VOC classes only)

- **Photos:** 1,500 COCO train2017 photos (random, seed 1) outside every fit set (run 40's fit photos and run 42's profile photos). A trial build with 600 photos gave only 655 items (449 photos), so the size was raised before any capture.
- **Items:** the 20 VOC classes present with area ≥ 1%. Other classes in these photos are not scored. No val2017 photo, and no held-out class, is used in development.
- **Arms (one capture per item):** `u-` (no gate), `L` (the method), `P1`, `P3`, `A1`, `A3`.
- **Scoring:** run 66's scorer, generated-image path (ground-truth mask stored with the capture; crowd regions are not ignored). Class-macro mIoU at 0.55 after R2 + filter; paired photo bootstrap (2,000).
- **Selection rule:** the candidate (`P1`, `P3`, `A1`, `A3`) with the largest Δ vs `L`.
- **Stage 1 passes** if that Δ ≥ +0.010 **and** its 95% interval's lower bound > 0. Otherwise run 89 stops: FAILED at development, and stage 2 is not run.
- Also reported (descriptive): every candidate's Δ vs `L`; the co-occurring words per class; for `A` arms the number of photos behind each extra centroid.

## Stage 2: confirmation (only if stage 1 passes)

- **Items:** run 66's real items: PASCAL VOC val (1,947) and COCO val2017 (9,816: 20 VOC classes / 60 held-out classes). These have not been used in this run's development.
- **Arms (one capture per item):** `u-`, `L`, and the selected candidate `X`. No other candidate is captured.
- **Scoring:** run 66's scorer (real path). Paired photo bootstrap (2,000).
- **Primary endpoint:** COCO, 60 held-out classes: Δ(X − L) with 95% lower bound > 0.
- **Secondary (non-inferiority):** PASCAL VOC val and COCO VOC classes: Δ(X − L) with 95% lower bound > −0.010.
- **CONFIRMED** only if the primary and both secondary endpoints hold. Otherwise FAILED; partial results are reported as they are.
- **Check:** `L` reproduces run 66 / Table 3 (0.749 / 0.600 / 0.505) within 3e-3 on the set level (V100: within 1e-2, as run 73).

A confirmed result does **not** by itself change the method. Adoption is the owner's decision, after Context and the generated benchmarks are checked in a later run.

## Checks

- **Smoke:** cooc on all classes; dump of 2 classes; fit; dev capture of 4 photos; scoring; stage 1 report with tag `_smoke`. Stage 2 capture of 2 items per set.
- **Code path:** on the first item of each capture, `L` must equal the method's gate path (`R37.g_mk4` with the same fit): max |diff| of the seed ≤ 1e-6.

## Steps

1. `cooc` (CPU) → `W/cooc.json`.
2. `dump` (GPU, the 80 × 20 profile photos; same pass and prompt as run 42's dump) → per photo, the top-5% query sum of each co-occurring word.
3. `fit` (CPU) → `W/fit89.pt` (extra centroids per arm, class and module).
4. `dev-items` (CPU), `capture-dev` (GPU), scoring, `report-dev` → `result_dev.md`.
5. Stage 2 if stage 1 passes: `capture-real --arm X` for VOC and COCO, scoring, `report` → `result.md`.
