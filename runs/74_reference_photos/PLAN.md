# Run 74: paper 2 reference-photo table, one capture per item (owner request, 2026-11-30)

This is a descriptive run for paper 2's table on classes never used in development (`tab:openvocab`). It is fixed here before any full score. It tunes nothing, promotes nothing, and has no pass/fail rule. Paper 2's method stays as fixed in protocol sections 142 and 143.

The owner will decide after the result whether the table goes into the paper. Every row below is scored and reported in `result.md` either way.

It is the sixth use of the COCO val2017 items (after runs 44, 66, 71, 72 and 73). VOC val is not used.

## Question
How does the gate depend on the number of caption-matched reference photos per class (5, 20 or 100)? The question is asked for the 20 VOC classes and for the 60 other COCO classes, which were never used in development. Everything else is fixed at paper 2's method.

Run 42 asked this (its O4, descriptive) with the earlier propagation (two self-attention steps, raw). This run repeats it with the method's read-out, so the table agrees with paper 2's other tables.

## Fixed for every row
- **Items:** COCO val2017 primary items (9,816). They are split into the 20 VOC classes (5,414) and the other 60 (4,402).
- **Pass and words:** run 66's words and one t = 100 pass.
- **Seed:** uniform module weights, γ = 1.
- **Profiles:** run 42's fit, sizes 5, 20 and 100. These are nested prefixes of the caption-matched COCO train2017 photos; classes with fewer photos take what exists, and the report prints the counts.
- **Negatives:** run 42's false-activation centroids, which are the same at every size.
- **Propagation and read-out:** the walk with two re-seeding rounds (R2), then the edge-aware filter, then threshold 0.55. Raw R2 is reported too.

## Rows (`scripts/jc_d174.py`)

| Row | Seed |
|---|---|
| None | no gate |
| Per-module gate, 20 photos | each module gated by its own gate, no consensus |
| Low-res. consensus, 5 photos | method gate with size-5 profiles |
| Low-res. consensus, 20 photos | the method |
| Low-res. consensus, 100 photos | method gate with size-100 profiles |

## Reported
- Class-macro mIoU at 0.55 for each row and column, with the R2 + filter read-out (the table) and R2 raw.
- Paired photo bootstrap (2000) differences with 95% intervals:
  - each gated row − none;
  - consensus 5 − 20 and 100 − 20;
  - consensus 20 − per-module 20.
- The paper's cells, if the table is used, are the R2 + filter mIoU × 100 and the differences vs none.

## Steps
1. **capture-real (GPU):** all 5 seeds per item from one pass, each propagated with R2, in 3 shards.
2. **Scoring:** run 66's scorer with `D166_WORK=/home/shafa/sg_comp/jc_d174 D166_GUIDED=R2 D166_CRF=`, plus the hajos and kemeny helpers.
3. **Report:** `scripts/jc_d174.py report` → `runs/74_reference_photos/result.md`.

## Checks
- **Smoke test:** 4 COCO items spread over the list, scored and reported with tag `_smoke` (separate work directory).
- **Reproduction:** GPU jobs run on erdos, renyi or wald (any free allowed node).
  - **A100 (renyi) shards:** the 20-photo consensus seed and its R2 map must match run 66's uL arm on the first item within 1e-3.
  - **V100 (erdos or wald) shards:** the check is set-level, as in run 73. The 20-photo consensus R2 + filter mIoU must match run 66's uL\|R2 + filter on the same items within 1e-3, in both columns.

## Compute
- **GPU:** about 2.5 GPU-hours.
- **CPU:** scoring.
