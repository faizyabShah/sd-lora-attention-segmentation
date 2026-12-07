# Run 91: fixes for the co-occurring-object error (owner request, 2026-12-07)

## Question

Run 84 found that on the 60 held-out COCO classes, 35% of the off-object attention lands on another annotated object that co-occurs with the word (tie → person, fork → plate / table). For VOC classes the figure is 14%. The gate does not suppress those neighbours more than background: it realises 8% of the oracle headroom there, against 50% on VOC val.

Run 89 added the neighbours' own profiles as extra negative centroids. It failed (+0.006 < +0.010).

This run tests three label-free fixes. Two of them compete **inside the test image**, which is where run 84 located the error. All other parts of the method are unchanged (R2 + edge-aware filter, 0.55, run 66's scorer).

## Competitors (fixed before any capture)

- **Competitor vocabulary (90 words):**
  - the COCO words except "dining table", which "table" covers;
  - run 44's object words: bag, cabinet, computer, door, flower, light, plate, shelves, sign, table, window.

  Stuff words are excluded: run 90 showed their gates are weaker.
- **Competitors of a word:** the top 3 vocabulary words by the number of the word's 20 profile photos whose captions mention them.
  - Profile photos: run 42's for COCO words, run 44's for its words.
  - Caption rules: run 42's, and SYN44 for run 44's words.
  - A competitor needs at least 3 photos.
  - A competitor is skipped if its name and the word's match each other's caption rule (e.g. "dog" / "hot dog").
  - Among competitors whose names overlap (e.g. "light" / "traffic light"), only the more frequent is kept.
  - → `cooc.json`, printed in full.
- No ground truth of any evaluation image is used. The held-out 60 words can appear as competitors: their profiles come from run 42, and none of their segmentations is scored here.

## Arms

| Arm | What changes |
|---|---|
| `u-` | no gate |
| `L` | the method (run 42 / 44 profiles, MK4-LR consensus gate, γ 1) |
| **C1: seed competition** | Each competitor's seed is built from its attention in the same pass (key from the word alone, as the gate's negatives), gated with its own `L` gate, then min-max normalised. The word's normalised `L` seed s becomes s · s / (s + max_p s_p + 1e-6), then min-max, then the walk. |
| **C2: walk competition** | The `L` seed and the competitors' seeds (as in C1) are each walked (R2) on the same graph. Pixels where the strongest competitor's map is ≥ 0.55 **and** higher than the word's map are set to 0 in the word's R2 map. |
| **C3: partner-photo negatives** | The word's negatives are refit from only those of its negative photos whose captions mention one of its competitors. Same top-1% queries (run 90's all-word pass), same order, 4 centroids. The word keeps `L`'s negatives if fewer than 20 such photos exist. |

Words without competitors keep `L` in every arm.

## Development set (owner choice: Context words + VOC)

- **Images:** PASCAL Context **train**, run 90's items (`jc_neg90/items_train.json`, primary, area ≥ 1%).
- **Classes (30):** the 20 VOC classes (Context's "dining table" uses the key "table", as run 44), plus run 44's object words bag, cabinet, computer, door, flower, light, plate, shelves, sign, window.
- No stuff words, and none of the held-out 60 COCO classes, so Context's bed, bench, book, cup, keyboard, mouse and truck are left out.
- **Size:** 9,439 items, 4,867 photos.
- Context val, VOC val and COCO val2017 are not touched in stage 1.

## Stage 1 rule (development)

- **Metric:** class-macro mIoU at 0.55 after R2 + edge-aware filter, Δ vs `L`, paired photo bootstrap (2,000).
- **Selection:** the arm with the largest Δ. It **passes** if Δ ≥ +0.010 and its 95% lower bound > 0; otherwise run 91 **FAILED** and stage 2 is not run.
- **Descriptive:** Δ for the VOC classes and run 44's words separately; Δ per class with its competitors.

## Stage 2 (only if an arm passes; code added in an amendment and committed before it runs)

- **Arms:** `u-`, `L` and the selected arm on run 66's real items.
- **Primary:** COCO val2017, 60 held-out classes: Δ lower bound > 0.
- **Non-inferiority (lower bound > −0.010):** COCO val2017 VOC classes, PASCAL VOC val, PASCAL Context val.
- **CONFIRMED** only if all four hold. Adoption stays the owner's decision.

## Checks

- **C3 fit:** refitting each word's full negative set from run 90's pass reproduces the method's centroids (first and last module, max |diff| printed).
- **Capture:** the `L` seed of the first item of each shard vs run 90's development capture of the same item (float16, printed).
- **Smoke:** a limited `cooc`, `fit`, 8 items through capture, scoring and the report. Its numbers are not used.

## Steps

`scripts/jc_cooc91.py`: `cooc` → `fit` → `capture` (GPU, shards) → `score` → `report` → `result_dev.md`.

## Smoke notes (before committing; its numbers are not used)

- `cooc.json`: 28 of the 30 development classes have competitors. "person" and "bird" have none (as in run 89), so they keep `L` in every arm.
- Checks: the C3 refit of the full negative set equals the method's centroids (max |diff| 0.0); the `L` seed vs run 90's capture is 2.4e-4.
- On the 8 smoke items, C2 lost heavily (e.g. horse). The design is **not** changed after seeing this: all three arms run as written above.
