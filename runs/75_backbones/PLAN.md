# Run 75: paper 2 backbone table, SD 2.1-base and SDXL (owner request, 2026-12-01)

This is a descriptive run for a paper 2 table on other diffusion backbones (a collaborator asked whether the method works on SD 2.1 and SDXL). It is fixed here before any full score. It tunes nothing, promotes nothing, and has no pass/fail rule. Paper 2's method stays as fixed in protocol sections 142 and 143.

It is the seventh use of the real VOC val and COCO val2017 items (after runs 44, 66, 71, 72, 73 and 74), and the first on SDXL.

## Question
With every setting carried over from SD 1.5 unchanged, does NEGATE work on SD 2.1-base and SDXL, and does its gate still help over the ungated pipeline?

## Table (paper)

| Backbone | Resolution | Gate | VOC val | COCO, 20 VOC classes | COCO, 60 other classes |
|---|---|---|---:|---:|---:|
| SD 1.5 | 512 | none / NEGATE | run 73 | run 73 | run 73 |
| SD 2.1-base | 512 | none / NEGATE | this run | this run | this run |
| SDXL | 1024 | none / NEGATE | this run | this run | this run |

The SD 1.5 rows are run 73's `u-` and `ours` arms (same items, same read-out). `result.md` also reports NEGATE − none with 95% paired photo-bootstrap intervals (2,000); the paper table shows mIoU only (owner).

## Fixed for every backbone (no tuning)
- **Items:** PASCAL VOC val (1,947) and COCO val2017 (9,816: 5,414 in the 20 VOC classes, 4,402 in the other 60). Run 66's words. Context and the generated sets are not run.
- **Pass:** one noised pass at t = 100 with fixed noise (seed 0), prompt "A photograph of a {word}", no classifier-free guidance.
- **Seed:** uniform weights over the cross-attention modules. Gate: object profile + 4 false-activation centroids, nearest-negative rule, γ = 1; modules without a profile stay ungated.
- **Consensus:** mean of the gates of the modules below the backbone's highest attention resolution, applied to every module.
- **Propagation and read-out:** walk on the last decoder block's three self-attention layers (τ 0.6, α 0.9, 60 steps), two re-seeding rounds, guided filter (radius 2%, ε 1e-3), threshold 0.55. Run 66's scorer.
- **Profiles:** 20 reference photos per class, run 42's photos and recipe (top 5% queries; top 1% queries on 480 caption-negative photos; 4 spherical k-means centroids), rebuilt for each backbone. No labels or masks.

## Backbones (`scripts/jc_d175.py`)

| | SD 2.1-base | SDXL base 1.0 |
|---|---|---|
| Input | 512 × 512 | 1024 × 1024 (fp16 U-Net, fp32 VAE) |
| Cross-attention modules | the same 11 as SD 1.5 (8, 16, 64) | the first block (`transformer_blocks.0`) of each spatial transformer: 11 modules, five at 64 × 64 and six at 32 × 32 |
| Consensus | the six modules below 64 × 64 | the six 32 × 32 modules |
| Walk graph | `up_blocks.3.attentions.{0,1,2}` attn1 (64 × 64) | `up_blocks.1.attentions.{0,1,2}.transformer_blocks.0.attn1` (64 × 64) |
| Text keys | the word alone, as on SD 1.5 | SDXL's concatenated prompt embedding of the word alone; time_ids (1024, 1024, 0, 0, 1024, 1024) |
| Profiles | run 47's SD 2.1 rebuild (same 1,600 photos and recipe) | rebuilt here (`dump-xl`, `fit-xl`, run 47's size-20 fit code) |

SDXL's transformers have 2 or 10 blocks; using the first block of each keeps one module per transformer and the same module count as SD 1.5. This rule is fixed here, before any SDXL score.

## Steps
1. **SD 2.1:** capture VOC val and COCO val2017 (seeds `u-`, `ours`; maps seed, R2).
2. **SDXL:** profile photos, dump (1,600 photos), size-20 fit, then the same capture.
3. **Scoring:** run 66's scorer per backbone (`D166_WORK=/home/shafa/sg_comp/jc_d175/<bb> D166_GUIDED=R2 D166_CRF=`), with helpers on hajos and kemeny for COCO.
4. **Report:** `scripts/jc_d175.py report` → `runs/75_backbones/result.md`.

## Checks
- **Smoke test:** 2 VOC and 4 COCO items per backbone (SDXL: 3 profile photos), scored and reported with tag `_smoke` in a separate work directory. The first capture prints the module resolutions, the consensus module count and the graph modules.
- **SD 1.5 rows** are run 73's, which passed its set-level reproduction check against run 66.

## Compute
- **GPU:** about 4 GPU-hours for SD 2.1, and about 2 for the SDXL dump plus 8–12 for the SDXL capture, on erdos, renyi or wald (any free node).
- **CPU:** scoring.
