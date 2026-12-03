# Run 82: our gate on the released CLIP segmentors (owner request, 2026-12-03)

Run 81 (development, fixed read-out + our walk) showed that the SD 1.5 gate improves NACLIP and SCLIP word maps. This run asks the paper's question directly: **does the gate improve SCLIP, ClearCLIP, NACLIP and ProxyCLIP when each runs exactly as released, with only the gate added?**

This is a **benchmark measurement of a plug-in**, at the owner's request. Nothing is promoted into NEGATE. The gating design below is fixed before any scoring, and no other variant is scored.

## Sets

The run 44 real-photo items: every primary (photo, class) item, where the class covers ≥ 1% of the photo.

| Set | Photos | Items |
|---|---:|---:|
| PASCAL VOC 2012 val | 1,409 | 1,947 |
| PASCAL Context val (59 classes) | 5,104 | 22,691 |
| COCO val2017, COCO-Object (80 classes) | 4,571 | 9,816 |

The generated benchmarks are not included.

## Baselines: as released (unchanged from run 44)

- **Methods:** SCLIP, ClearCLIP, NACLIP, ProxyCLIP (`scripts/jc_clip44.py`).
- **Configuration:** each repo's own config per column (`cfg_voc21`, `cfg_context60`, `cfg_coco_object`), with
  - its class-name file, including background words;
  - its sliding window, resize, `prob_thd` and (SCLIP) `area_thd`;
  - ClearCLIP's paper attention, as in run 44.
- **Item mask:** the pixels labelled with the item's class (index found by name, `jc_names44`).

## The gate

- **Pass:** one SD 1.5 pass per item, exactly as NEGATE (Table 2): t = 100, prompt "A photograph of a ⟨word⟩", the word as in `jc_ours44.keyword`.
- **Gate:** for each module below 64 × 64, the negative-contrast gate (Eq. 1, β 4, γ 1, nearest of 4 centroids), computed from the pass's queries; the six gates are bilinearly upsampled to 64 × 64 and averaged into the consensus gate G ∈ [0, 1]. These are the same profiles as Table 2: run 42's size-20 profiles for the 80 COCO words, and run 44's for the 33 other Context words.
- **Missing profile:** if a word has no profile (no module gate), G = 1. The count is reported.

## Gated prediction

For an item (photo, class c), each released pipeline runs unchanged up to its per-class probabilities, i.e. after softmax and the max over each class's synonyms, at the photo's size. Then:

1. Only class c's probability map is multiplied by G, upsampled bilinearly to the photo's size.
2. The rest of the released post-processing runs unchanged on the result: SCLIP's `area_thd`, argmax over all classes, and `prob_thd` to background.
3. The item mask is the pixels predicted as c.

Other classes are not gated. The gated and ungated predictions come from the same forward pass, so the comparison is within one capture.

## Checks

- **Exactness, on every photo:** the ungated prediction, recomputed from the intercepted logits, must equal the released post-processing's own output pixel for pixel. Otherwise the run stops.
- **Reproduction:** the ungated mIoU and the fraction of identical item masks are reported next to run 44's numbers. These can differ slightly across GPU types, and the comparison is descriptive.
- **Smoke:** 5 photos per column, all four methods, in a separate work directory.

## Reported

For each method and column:

- ungated and gated class-macro mIoU;
- gated − ungated, with 95% paired photo bootstrap intervals (2,000 resamples), labelled "helps" (lower bound > 0), "hurts" (upper bound < 0) or "not resolved";
- descriptive subsets: COCO split into the 20 VOC classes and the other 60; Context split into the 20 VOC classes and the other 39;
- the NEGATE numbers of Table 2, quoted for reference only (a different capture).

## Compute

| Step | Resource |
|---|---|
| SD gate pass | about 34,000 items × 0.4–1 s, about 4–10 GPU-hours in 8 shards |
| CLIP | about 1 GPU-hour for all four methods |
| Scoring | CPU |

Any GPU node (owner, 2026-12-02).
