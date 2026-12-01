# Run 79: SDXL with the gate on the min-maxed seed (owner request, 2026-12-01)

Run 78 compared two placements of run 77's gate (T5, chosen on dev76) on 100 fresh train photos (dev78):

| Placement | Score (mean of VOC and COCO, no filter) |
|---|---:|
| none | 0.515 |
| per block, before averaging (runs 75–77) | 0.551 |
| on the min-maxed seed | 0.620 |

This run measures the seed-level placement once on the benchmarks, for SDXL only.

## Fixed
Everything is as in run 77 except the placement:

| Setting | Value |
|---|---|
| Pass | SDXL base 1.0, t = 100, 1024 px |
| Seed | 60 low-level blocks, head mean (U60) |
| Walk | graph on the first block of up_blocks.1, R2 |
| Gate | run 77's profiles and its chosen arm T5, consensus at 64 × 64 |
| Read-out | edge-aware filter, threshold 0.55 |

**Gate placement:**

- **Seed-level:** `ours = mm(mm(seed) × gate)`, where the gate is the T5 consensus, bilinear to 64 × 64.
- **Per-block (run 77):** `mm(mean_b(map_b × gate resized to b))`.

## Arms (one capture)

| Name | Seed | Gate |
|---|---|---|
| `u-` | U60 | none (= run 77's `u-`) |
| **`ours`** | U60 | T5 on the seed (**primary**) |
| `h-` / `hg` | GoCA head-weighted 60-block seed (run 78's H60) | none / T5 on the seed (secondary, descriptive) |

## Benchmarks
- **Items:** VOC val (1,947) and COCO val2017 (5,414 + 4,402), as in runs 75–77.
- **Scoring:** run 66's scorer with the edge-aware filter.
- **Use count:** this is the tenth use of these items.

`result.md` shows SD 1.5 (paper), SD 2.1 (run 76) and SDXL from runs 75, 76, 77 and 79, with NEGATE − none and 95% paired photo-bootstrap intervals (2,000).

Descriptive; no pass/fail rule. Whether the paper's backbone table uses run 79's SDXL row, and whether gate placement should be checked on SD 1.5 and SD 2.1, is the owner's call after the result.

## Checks
- **Smoke:** 2 VOC and 2 COCO items. The `u-|R2` maps match run 77's: max |diff| 7.6e-6, PASS.

## Compute
- **GPU:** 4 V100 shards (erdos, wald), about 1–1.5 h each.
- **CPU:** scoring.
