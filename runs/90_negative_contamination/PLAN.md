# Run 90: are the gate's negatives contaminated by the word's own region? (owner request, 2026-12-06)

Written and committed before any run 90 output is produced. It is not edited after that; amendments go in a dated section at the end.

## Motivation

- The gate's negatives for a word are its false activations: the top 1% of queries by the word's attention in COCO train photos whose captions do **not** mention the word (runs 42 / 44).
- Stuff (sky, wall, floor, ground, road…) is often visible but not mentioned in captions. So a "no sky" photo may contain sky, and the word's top-1% queries there may sit on sky itself. The gate would then learn part of the word's own region as a negative.
- On PASCAL Context we are 2.9 points behind NERVE (Table 3), and the paper says stuff words are the weak point. Contaminated negatives are one possible cause. This run measures it (Part 1) and tests whether it costs accuracy (Part 2).

Ground truth (COCO-Stuff, PASCAL Context train) is used **only** for measurement and for the oracle arms. The label-free arm `F` uses no labels.

## Data

- **COCO-Stuff 164k** pixel maps for train2017 (`stuffthingmaps_trainval2017.zip`, downloaded 2026-12-06 to `datasets/cocostuff/`; 91 stuff + 80 thing classes, value = label id − 1, 255 = unlabeled). Not committed.
- **Photos:** the 2,260 photos behind the method's profiles: run 42's 1,600 size-20 profile photos (80 classes × 20) and run 44's 660 new-word positives. Every negative of the 59 PASCAL Context words comes from these photos.
- **PASCAL Context train:** the 4,999 images with Context labels that are not in the 5,104-image val list (`datasets/pascal_context/SegmentationClass`; VOC2012 JPEGs). Items: every (photo, class) with area ≥ 1%, as Table 3's val items. Context val is not used in this run.

## Word → COCO-Stuff region (fixed before any measurement)

- **The 80 COCO words:** their own COCO thing class (COCO-Stuff ids 1–90; VOC names mapped back: aeroplane → airplane, motorbike → motorcycle, sofa → couch).
- **Run 44's 33 new words** (label ids, 1-based as in `labels.txt`):

| Word | COCO-Stuff classes |
|---|---|
| bag | backpack 27, handbag 31 |
| bedclothes | blanket 93 |
| building | building-other 96, house 128, skyscraper 158 |
| cabinet | cabinet 98, cupboard 108 |
| ceiling | ceiling-other 102, ceiling-tile 103 |
| cloth | cloth 104, towel 168 |
| computer | laptop 73 |
| curtain | curtain 109 |
| door | door-stuff 112 |
| fence | fence 113, railing 146 |
| floor | floor-marble 114, floor-other 115, floor-stone 116, floor-tile 117, floor-wood 118 |
| flower | flower 119 |
| food | food-other 121, fruit 122, salad 153, vegetable 170, things 52–61 (banana … cake) |
| grass | grass 124 |
| ground | dirt 111, gravel 125, ground-other 126, mud 136, sand 154 |
| light | light 130 |
| mountain | hill 127, mountain 135 |
| plate | — (COCO-Stuff has no plate annotations; not measurable, oracle arms unchanged) |
| platform | platform 144 |
| road | road 149 |
| rock | rock 150, stone 162 |
| shelves | shelf 156 |
| sidewalk | pavement 140 |
| sign | stop sign 13 |
| sky | clouds 106, sky-other 157 |
| snow | snow 159 |
| table | dining table 67, desk-stuff 110, table 165 |
| track | railroad 147 |
| tree | tree 169 |
| wall | wall-brick 171 … wall-wood 177 (7 classes) |
| water | river 148, sea 155, water-other 178 |
| window | window-blind 180, window-other 181 |
| wood | wood 182 |

- **Query on region:** the photo is resized to the pass's square input without cropping, so a query cell at resolution r covers the matching cell of the full photo. A query is **on region** if the region covers ≥ 50% of its cell (area-averaged mask; unlabeled counts as not region).
- **Photo contains region:** region ≥ 1% of the photo.

## Pass (GPU)

- One SD 1.5 pass per photo with the photo's own word, exactly as runs 42 / 44 (same prompt, noise, t = 100).
- Per photo, for each word with that photo as a negative (run 42's and run 44's assignments): the **indices** of its top-1% queries per module, and their features (float16, as stored by runs 42 / 44) for the 59 Context words. For each positive photo: the indices and features of the word's top-5% queries.
- **Check:** the recomputed negative features equal runs 42 / 44's dumps (max |diff| reported on the first photos); the refit `N` below equals the method's centroids.

## Part 1: measurement (descriptive)

Per word (the 59 Context words; the 80 COCO words as a control):

1. **Photo contamination:** share of its negative photos that contain its region.
2. **Query contamination:** share of its top-1% negative queries on its region, and the **chance** level (share of all cells on its region in the same photos and modules). Ratio = contamination / chance.
3. **Positive hit rate:** share of its top-5% positive queries on its region (how pure the object profile is).

Reported per word, and pooled for run 44's 33 words and the 26 COCO-word Context classes. There is no pass/fail.

## Part 2: does it cost accuracy? (pre-registered)

**Arms** (one capture per item; everything except the negative centroids is the method's: object profile, K = 4 spherical k-means, low-resolution consensus, γ = 1, R2 walk, edge-aware filter, threshold 0.55):

| Arm | Negative queries clustered |
|---|---|
| `u-` | no gate |
| `L` | the method (fit.pt "20" + fit44.pt) |
| `N` | refit from this run's pass, all queries (check: = `L`) |
| `OQ` | oracle: queries on the word's own region removed |
| `OP` | oracle: negative photos containing the word's region removed |
| `F` | label-free: queries with cosine to the word's object profile ≥ τ removed; τ (per word and module) = the median cosine of the word's own top-5% positive queries to its object profile |

The cleaning applies to all 59 Context words (for `plate`, `OQ` and `OP` equal `N`).

**Development set:** PASCAL Context **train**, all 59 classes, class-macro mIoU at 0.55 after R2 + edge-aware filter, paired photo bootstrap (2,000). Context val is untouched.

**Rules:**

1. **Check:** Δ(`N` − `L`) within ±0.003.
2. **Does contamination cost accuracy?** O* = the better of `OQ` and `OP` by Δ vs `L`. If Δ(O*) < +0.010, contamination does **not** cost measurable accuracy: run 90 closes and `F` is not taken further (reported descriptively).
3. **Label-free fix:** only if rule 2 finds a cost of at least +0.010. `F` passes development if Δ(`F` − `L`) ≥ +0.010 and its 95% lower bound > 0. Otherwise FAILED.
4. **Confirmation (only if `F` passes; code added in an amendment and committed before it runs):** `u-`, `L`, `F` on PASCAL Context val (primary: Δ(`F` − `L`) lower bound > 0), PASCAL VOC val and COCO val2017 (VOC classes and the 60 held-out classes: non-inferiority, lower bound > −0.010). `F` is then applied to all 80 COCO words as well. CONFIRMED only if all hold. Adoption stays the owner's decision.

Also reported (descriptive): every arm's Δ vs `L` for run 44's 33 words and the 26 COCO-word classes separately; per-class Δ of `OQ`; for `F`, the share of removed queries that were on region (precision) and the share of on-region queries it removed (recall).

## Steps

1. `jobs` (CPU): the 2,260 photos with their negative and positive assignments → `W/jobs.json`.
2. `pass` (GPU) → `W/pass/<img>.npz`.
3. `measure` (CPU) → Part 1 table, `W/part1.json`.
4. `fit` (CPU) → `W/fit90.pt` (arms N, OQ, OP, F).
5. `items` (CPU) → `W/items_train.json`; `capture` (GPU, shards); `score` (CPU, run 66's real scorer); `report` → `result.md`.

Checks in the smoke: 2 photos per source through `pass`, `measure`, `fit` on those (limited), 4 Context train items through capture and scoring; `N` vs `L` seed difference printed on the first item.

## Amendment 1 (2026-12-06, after the development result; owner: "Yes, confirm F")

Development result (`result.md`, committed 102bcb19d): rule 1 holds, oracle +0.017, `F` +0.023 [+0.020, +0.025] → `F` passes. This amendment adds the confirmation code for rule 4; the rule itself is unchanged.

- **F for all words:** `F` is refit for every word (80 COCO words from run 42's photos, 33 words from run 44's) with the same τ rule. This needs a second pass over the same 2,260 photos that stores features for all words (`pass --all`; the first pass stored them for the 59 Context words only). Check: for the 59 Context words, the refit `F` centroids equal `fit90.pt`'s (max |diff| reported).
- **Items:** run 66's real items (`jc_real44/items.json`, primary): PASCAL Context val (22,691), PASCAL VOC val (1,947), COCO val2017 (9,816; 20 VOC classes / 60 held-out classes).
- **Arms:** `u-`, `L`, `F`, one capture per item, run 66's real path (R2 + edge-aware filter, 0.55), scored with run 66's scorer; paired photo bootstrap (2,000).
- **Endpoints (rule 4):** primary, PASCAL Context val: Δ(`F` − `L`) lower bound > 0. Secondary (non-inferiority), PASCAL VOC val, COCO VOC classes, COCO held-out 60: lower bound > −0.010 each. **CONFIRMED** only if all four hold.
- **Check:** `L` reproduces run 66 / Table 3 (Context 0.472, VOC 0.749, COCO VOC classes 0.600, held-out 0.505) within 3e-3 (within 1e-2 on a V100, as run 73).
- Not part of this confirmation: the generated benchmarks (VOC-Sim, COCO-Cap). They are reported later if the owner considers adoption.

## Amendment 2 (2026-12-06, after the confirmation; owner: "Yes, run generated")

Confirmation result (`result_conf.md`, committed 314b26e06): CONFIRMED on all four real columns. This amendment measures `F` on the generated benchmarks before the owner decides on adoption. It is fixed here before any score.

- **Profiles:** on the generated benchmarks, the gate uses run 43's half-split profiles H. These are fit on the other half of the same generated set, not on real photos; that is paper 2's generated protocol and stays unchanged here. `F` applies the same τ rule to H: for each (set, half, word, module), keep the H negatives (same images, same order) whose cosine to the H object profile is below τ, the median cosine of the pool's own-class top-5% queries to that profile; then 4 centroids, as before.
- **Extra pass:** run 43's dumps store only the sum of the positive queries, so each VOC-Sim and COCO-Cap image is regenerated once to store its own word's top-5% queries (`gen-pass`). Check: their sum equals the run 43 dump (relative difference printed for the first 3 images per shard).
- **Check on the refit:** the unfiltered refit of the H negatives must equal run 43's H centroids (max |diff| printed).
- **Arms:** `u-`, `L` (run 43's H), `F`, one regeneration per image (`capture-gen`), run 66's generated path: R2 + edge-aware filter, 0.55, run 66's scorer. Paired image bootstrap (2,000).
- **Items:** all of VOC-Sim (490) and COCO-Cap (707).
- **Endpoints (non-inferiority, as for the real secondary sets):** Δ(`F` − `L`) lower bound > −0.010 on VOC-Sim and on COCO-Cap. **PASSED** only if both hold. Descriptive: COCO-Cap split by word in prompt / not in prompt.
- **Check:** `L` reproduces run 66's R2 + filter (VOC-Sim 0.813, COCO-Cap 0.744) within 3e-3 (1e-2 on a V100); the `L` seed vs run 66's capture is printed for the first image of each shard.
- Adoption stays the owner's decision.
- **GPU note (from the smoke, before any score):** run 43 / 66 generated on renyi's A100s, which are busy, so these jobs run on any GPU. On a V100 (erdos) the regenerated images differ slightly: the positive sums differ from run 43's dumps by up to 3.5e-2 relative, and the `L` seed from run 66's capture by up to 2.1e-2. The refit of the unfiltered H negatives equals run 43's H centroids exactly. `F` − `L` stays paired, since both arms come from the same regeneration; τ is computed from regenerated positives against run 43's stored negatives and profiles. The check on `L` vs run 66 uses the V100 tolerance of 1e-2.
