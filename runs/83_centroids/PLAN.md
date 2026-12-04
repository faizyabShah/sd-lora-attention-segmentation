# Run 83: sensitivity to the number of negative centroids (owner request, 2026-12-04)

JC's comment 1 asks for the sensitivity to the number of centroids. Run 73 (paper 2, `tab:gate`) compared K = 1, 2 and 4. This run extends that row to K = 1, 2, 3, 4, 6, 8, 12, 16 in one capture per item.

This is **descriptive**. It tunes nothing and promotes nothing: the method keeps K = 4 whatever the outcome. Every K is reported.

## Fixed (as run 73)

- **Items:** PASCAL VOC val (1,947) and COCO val2017 (9,816), the run 44 / 66 primary items. COCO is split into the 20 VOC classes (5,414) and the other 60 (4,402), as in `tab:gate`.
- **Pass:** one t = 100 SD 1.5 pass per item, run 66's words.
- **Seed:** uniform module weights, γ = 1.
- **Object profiles:** run 42's size-20 fit.
- **Gate:** the low-resolution consensus (mean of the modules below 64 × 64), as the method.
- **Propagation and read-out:** R2 (walk + two re-seeding rounds), edge-aware filter, threshold 0.55. R2 raw is also reported.

## Centroids

- **K = 4:** run 42's fit, i.e. the method.
- **K = 1, 2:** run 73's refits (`fit73.pt`).
- **K = 3, 6, 8, 12, 16:** run 42's false-activation pools re-clustered with run 42's own `M.cluster`. This uses `torch.manual_seed(0)`, as run 73's refit did.
  - `M.cluster` drops clusters smaller than max(20, 2% of the pool).
  - It falls back to one centroid when the pool has fewer than 20 × K queries.
  - So the effective number of centroids can be below K. The report gives the mean, minimum and maximum kept per K, and the share of pools that keep all K.

## Steps (`scripts/jc_d183.py`)

1. **refit (CPU):** K = 3, 6, 8, 12, 16 → `fit83.pt`.
2. **capture-real (GPU):** all nine seeds per item (no gate, K1 … K16) from one pass, each propagated with R2.
3. **Scoring:** run 66's scorer with `D166_GUIDED=R2 D166_CRF=`.
4. **Report:** mIoU per K, and each K minus K = 4 with a 95% paired photo bootstrap (2,000), for R2 + filter and for R2 raw.

## Checks

- **Smoke:** the full refit, then 2 items per set, scored and reported with tag `_smoke`.
- **Reproduction:** on the first item of each shard, the K1, K2, K4 (= run 73's 'ours') and no-gate maps are compared with run 73's capture of the same item; the max difference is printed.
  - Run 73 ran on V100s (wald), so differences up to about 5e-2 on R2 are expected on another GPU type (runs 72–73).
  - The set-level check: K4 R2 + filter mIoU must match run 73's 'ours' (0.749 / 0.600 / 0.505) within 2e-3.

## Compute

About 4 GPU-hours for the capture (any GPU node), plus CPU for the refit and the scoring.
