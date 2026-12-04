# Run 84: why the gate adds more on the 20 VOC classes than on the other 60 (owner request, 2026-12-04)

JC's comment 3 notes that the gate adds +9.3 on the COCO VOC classes but only +2.4 on the other 60 COCO classes (Table 3 / `tab:ablation`), and asks why. This run is a **descriptive diagnosis**. Nothing is tuned or promoted. Every quantity below is fixed here, before any score, and reported whatever it shows.

## Items

- PASCAL VOC val (1,947 items), as a reference column.
- COCO val2017 (9,816 items), split into the 20 VOC classes (5,414) and the other 60 (4,402).
- The run 44 / 66 primary items, run 66's words and run 42's profiles.

## Capture (`scripts/jc_d184.py`, one SD 1.5 pass per item)

| Arm | Seed | Propagation |
|---|---|---|
| `u-` | ungated seed | R2 |
| `uL` | the method's gated seed (low-resolution consensus, γ = 1) | R2 |
| `or` | **oracle gate:** the ungated seed × the ground-truth object fraction of each 64 × 64 cell, dilated by one cell (3 × 3 max) | R2 |

- Also saved: the consensus gate at 64 × 64.
- **The oracle arm reads the ground truth.** It measures how much a perfect gate could add given the same seed, walk and read-out. It is never a method.
- **Read-out:** R2 + edge-aware filter at 0.55 (the method's), scored by run 66's scorer.

## Hypotheses and the measurement that answers each

| # | Hypothesis | Measurement (class-macro means per column) |
|---|---|---|
| H1 | Less to remove: the ungated seed of the other 60 already puts less mass off the object. | Share of the ungated seed's mass on the object, on other annotated objects, and on background. |
| H2 | The gate separates worse on the other 60. | Gate AUROC (object vs everything else; object vs background beyond 10% of the short side). Gate mean on the object, on other annotated objects, and on background. Share of the off-object seed mass that the gate removes. |
| H3 | Smaller objects: the other 60 have more small items, where the gate gains less. | Gate − no gate in three area bins (< 5%, 5–20%, ≥ 20% of the image), with the share of items in each bin. |
| H4 | Little headroom: even a perfect gate adds little on the other 60, so the limit is elsewhere (seed, walk, threshold). | Oracle − no gate, gate − no gate, and the share of the oracle headroom the gate realises. |
| H5 | Co-occurring objects: on the other 60, the false mass sits on other annotated objects that co-occur with the class. The negatives come from photos *without* the class, so they may not cover these. | Share of the ungated off-object mass on other annotated objects; gate mean on those objects vs on background. |
| H6 | Profile geometry: the object profile is closer to its negative centroids for the other 60. | Per class, the maximum cosine between the object profile and the negative centroids, averaged over modules (run 42 fit). |

- **Per class (COCO, 80 classes):** gate gain, oracle gain, ungated IoU, median area, off-object mass split, and gate AUROC.
- **Correlation:** the Spearman correlation of the gate gain with each diagnostic, across all 80 classes and within the other 60.

**No pass/fail rule.** A hypothesis is called *consistent* when its measurement differs between the VOC-class and other-60 columns in the stated direction. This is descriptive language only. The paper text will state measured differences, not causes.

## Steps

1. **capture-real (GPU):** VOC and COCO, sharded.
2. **Scoring:** run 66's scorer (`D166_GUIDED=R2 D166_CRF=`).
3. **analyze (CPU):** per-item diagnostics against the ground truth at 64 × 64.
4. **report** and **percls** → `result.md`, with paired photo bootstrap (2,000) intervals.

## Checks

- **Smoke:** 2 items per set through every step, tag `_smoke`.
- **Reproduction:** first item per shard, `u-` and `uL` vs run 66's capture (printed). The set-level `uL` R2 + filter mIoU must match run 66 (0.749 / 0.600 / 0.505) within 2e-3.
