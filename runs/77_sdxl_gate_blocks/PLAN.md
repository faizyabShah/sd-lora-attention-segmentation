# Run 77: SDXL gate profiles from many blocks (owner request, 2026-12-01)

Run 76 left SDXL in an unresolved state.

- **The seed improved** with SDXL's own settings: all 60 blocks of the low (32 × 32) level, t = 100, 1024 px. Benchmarks without the gate reached 0.550 / 0.409 / 0.378.
- **The gate made it worse**: −0.041 / −0.026 / −0.119. Its profiles came only from the **first block** of each transformer, and dev76's single-block scores rank those blocks low.

This run builds gate profiles on **all 60 low-level blocks**, then chooses the gate block set on dev76 and measures it once on the benchmarks.

- **Unchanged:** paper 2's gate itself (object profile + 4 false-activation centroids, nearest-negative rule, γ 1, the same 1,600 profile photos and recipe), the walk, re-seeding, the filter and threshold 0.55.
- **Changed:** only which SDXL blocks the gate is built from and averaged over.

SD 1.5 and SD 2.1 are not run again. This run is descriptive.

## Fixed (from run 76)

| Setting | Value |
|---|---|
| Model and pass | SDXL base 1.0, t = 100, 1024 px, fp16 U-Net, fp32 VAE, noise seed 0, prompt "A photograph of a {word}" |
| Seed | uniform mean of the 60 low-level cross-attention blocks (down_blocks.2, mid_block, up_blocks.0) |
| Graph | up_blocks.1.attentions.{0,1,2}.transformer_blocks.0.attn1, τ 0.6, α 0.9, 60 steps, two re-seeding rounds |
| Profiles | run 42's 1,600 size-20 photos, rebuilt on the 60 low-level blocks (`dump`, then `fit` in 12 module parts, then `merge`) |

## Gate arms (dev76)

Each arm's gate is applied to every seed block, at that block's resolution.

- **Consensus arms:** the gate is the mean of the gates of the arm's blocks (as in run 76).
- **P60:** each block uses its own gate, with no consensus.

The top-k sets rank the 60 blocks by dev76 stage A single-block seed score at t100, 1024 px (run 76 `stageA.md`; the list is written to `sets.json` by `prof`). The ranking is computed before any run 77 score.

| Arm | Gate blocks |
|---|---|
| F6 | first block of each low-level transformer (= run 76's SDXL gate) |
| T5 | top 5 blocks by dev76 single-block score |
| T10 | top 10 |
| T20 | top 20 |
| A60 | all 60 (consensus) |
| P60 | all 60, each block gated by its own gate |

**Rule C:**

1. Take the highest dev76 score: the mean of the VOC and COCO column mIoU of R2 at 0.55, without the filter (run 76's stage B metric).
2. Within 0.010 of it, take the earliest arm in the order F6, T5, T10, T20, A60, P60.
3. If every arm is below "none" on dev76, that is reported. The benchmark NEGATE row still uses the chosen arm.

The set selection and the ranking both use dev76, so the dev numbers are in-sample. The benchmark is the measurement.

## Benchmarks

SDXL on run 75's items:

- VOC val, 1,947 items;
- COCO val2017, 5,414 + 4,402 items.

Each capture has none + the chosen arm, scored with run 66's scorer with the edge-aware filter. This is the ninth use of these items.

`result.md` shows SD 1.5 (paper), SD 2.1 (run 76), and SDXL from runs 75, 76 and 77, with NEGATE − none and 95% paired photo-bootstrap intervals (2,000).

## Checks

- **Smoke** (40 profile photos, 3 dev76 items, 2 VOC items) in a separate work directory.
- **Smoke result** (before any full score): the sets are F6 6, T5 5, T10 10, T20 20, A60 60. All 60 blocks were gated on the 3 smoke items, and the benchmark capture wrote run 75's format. The dump is 1.4 GB for 40 photos, so about 56 GB in full.
- **F6 vs run 76:** F6 rebuilds run 76's SDXL gate with the same photos and recipe. Its dev76 score should be close to run 76's C-low (0.385). This is reported, not used for selection.

## Compute

- **Nodes:** V100 only (erdos, wald), as runs 75–76.
- **Dump:** 4 GPU shards, about 1–2 h. The dump is about 60 GB; delete it after the run on the owner's yes.
- **Fit:** 12 CPU parts.
- **Dev:** about 0.5 GPU-hour.
- **Benchmarks:** about 4 GPU-hours.

The full chain runs unattended with SLURM dependencies.
