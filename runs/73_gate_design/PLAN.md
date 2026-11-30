# Run 73: paper 2 gate-design table, one capture per item (owner request, 2026-11-30)

This is a descriptive run to fill paper 2's gate-design table (`tab:gate`). It is fixed here before any score. It tunes nothing, promotes nothing, and has no pass/fail rule. Paper 2's method stays as fixed in protocol sections 142 and 143. Whatever comes out, every row is reported. If another setting ties or beats ours, the paper's claim is narrowed accordingly.

It is the fifth use of the real VOC val and COCO val2017 items (after runs 44, 66, 71 and 72).

## Question
The gate has four design choices:
- the type of negative;
- the number of negative centroids;
- which modules form the consensus;
- how the consensus combines them.

How does each choice compare with ours when everything else stays fixed at paper 2's method?

## Fixed for every row
- **Items:** PASCAL VOC val (1,947 items) and COCO val2017 (9,816 items). COCO is split into the 20 VOC classes (5,414) and the other 60 (4,402).
- **Pass:** run 66's words and one t = 100 pass.
- **Seed:** uniform module weights, γ = 1.
- **Object profiles:** from the 20 reference photos per class (run 42 fit, size 20).
- **Propagation and read-out:** the method's walk with two re-seeding rounds (R2), then the edge-aware filter, then threshold 0.55. Raw R2 is reported too.
- **Generated sets:** not run, because the table has no generated columns.

## Variants (`scripts/jc_d173.py`)

| Factor | Row | Definition |
|---|---|---|
| Negative type | none | Object profile only. For each module, the cosine of each query to the object profile, min-max normalised over the module's queries. Low-resolution consensus (mean). |
| | context of reference photos | Negatives are the background of the class's own 20 reference photos. For each module, take the queries whose attention to the class word is below the photo's median, uniformly subsampled (seeded) to 24 × kn per photo. The 20 photos then give 480 × kn queries, the same pool size as the false-activation negatives (480 negative photos × kn, kn = 1% of the module's queries). Clustered at K = 4 with run 42's clustering. |
| | false activations (ours) | Run 42's negatives: the word's top-1% attention queries on 480 photos without the class, K = 4. |
| Centroids | 1, 2 | Run 42's false-activation pools re-clustered at K = 1 and K = 2 (same clustering code). |
| | 4 (ours) | As run 42. |
| Modules | each module separately | Every module gated by its own gate; no consensus. |
| | consensus, all modules | Weighted mean over all modules, 64 × 64 included. |
| | consensus, 64 × 64 only | Mean over the 64 × 64 modules only. |
| | consensus, below 64 × 64 (ours) | Mean over the lower-resolution modules. |
| Combination | mean (ours), median, trimmed mean | Run 41's LR-med and LR-trim definitions. |
| Reference | no gate | Ungated seed. |

All gates use γ = 1, and modules without a profile stay ungated, as in the method.

## Steps
1. **ctx-dump (GPU):** the background queries of the 1,600 reference photos (80 classes × 20).
2. **refit (CPU):** clusters with K = 1 and 2 on the false-activation pools, and K = 4 on the background pools. The log reports the background/false-activation pool-size ratio, which should be about 1.
3. **capture-real (GPU):** all 11 seeds per item from one pass, each propagated with R2.
4. **Scoring:** run 66's scorer with `D166_WORK=/home/shafa/sg_comp/jc_d173 D166_GUIDED=R2 D166_CRF=`.
5. **Report:** class-macro mIoU at 0.55 with a paired photo bootstrap (2000), for R2 + filter (the table) and R2 raw. Each setting is reported minus ours with a 95% interval.

The paper's cells are the R2 + filter mIoU values × 100. Every row is filled; no row is dropped after scoring.

## Checks
- **Smoke test:** 3 context photos and the refit, then 2 items each of VOC and COCO, scored and reported with tag `_smoke`.
- **Reproduction:** GPU jobs run on erdos, renyi or wald (owner, 2026-11-30: use any free allowed node). On an A100 (renyi), the "ours" seed and its R2 map must match run 66's uL arm on the first item within 1e-3. On a V100 (erdos or wald) the maps are not bit-identical; run 72 found this moves mIoU by ≤ 2e-4. So on V100 shards the check is set-level instead: ours R2 + filter mIoU must match run 66's uL\|R2 + filter on the same items within 1e-3.

## Compute
- **GPU:** about 0.7 GPU-hours for the dump and about 3.5 for the capture, on erdos, renyi or wald.
- **CPU:** the refit plus scoring, with the hajos and kemeny helpers for COCO.
