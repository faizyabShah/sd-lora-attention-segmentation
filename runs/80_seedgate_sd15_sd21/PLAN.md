# Run 80: seed-level gate on SD 1.5 and SD 2.1-base (owner request, 2026-12-02)

Run 79 moved SDXL's gate from every block to the min-maxed seed. On the benchmarks, the gate's gain went from +0.085 / +0.080 / −0.026 (per block, run 77) to +0.099 / +0.096 / +0.049 (seed-level).

This run measures the same change on SD 1.5 (paper method) and SD 2.1-base (run 76 settings). Nothing else changes.

## Gate placement

Both arms use the same gate: the backbone's existing consensus of the per-module gates over its low-resolution modules.

| Arm | Name | Map |
|---|---|---|
| no gate | `u-` | `mm(mean_m CA_m)` |
| **per module** (current) | `ours` | `mm(mean_m (CA_m × consensus resized to module m))` |
| **seed-level** (run 79) | `sl` | `mm(mm(mean_m CA_m) × consensus)` |

- **SD 1.5:**
  - `u-` and `ours` are run 73's `u-` and `ours`, i.e. paper 2's NEGATE.
  - The consensus is the mean of the low-resolution gates, bilinear to 64 × 64.
- **SD 2.1-base:**
  - `u-` and `ours` are run 76's `none` and `C-low`.
  - The consensus is the same mean, at the top cross-attention side, bilinear to the graph grid.
- **Everything after the seed is unchanged for each backbone:** walk, R2, edge-aware filter, threshold 0.55.

All three arms come from one capture per backbone.

## Benchmarks

- **Items:** VOC val (1,947) and COCO val2017 (5,414 + 4,402), as in runs 75–79. This is the eleventh use of these items.
- **Scoring:** run 66's scorer with the edge-aware filter.

`result.md` reports mIoU for each arm, plus three differences with 95% paired photo-bootstrap intervals (2,000):

- per module − none;
- seed-level − none;
- seed-level − per module.

SDXL is shown for reference from runs 77 (per module) and 79 (none, seed-level).

## Reading

This is descriptive, with no pass/fail rule.

There is no development-set evidence for SD 1.5 or SD 2.1: run 78's dev comparison was SDXL only. A placement chosen for SD 1.5 or SD 2.1 from this run would be chosen on the benchmark items. Whether the paper changes its SD 1.5 method, or its backbone table, is the owner's decision, and any such choice must be labelled as benchmark-informed.

## Checks

- **Smoke** (2 VOC and 2 COCO items per backbone): `u-|R2` and `ours|R2` should match run 73 (SD 1.5) and run 76 (SD 2.1), max |diff| < 1e-3 on V100.
- **Smoke result** (job 266969, wald): all 8 items × 2 maps match exactly (max |diff| 0), PASS. The consensus covers 6 of 11 gated modules on SD 1.5 and 11 of 16 on SD 2.1. Mean |sl − ours| on R2 is 0.007–0.147.

## Compute

- **GPU:** V100 only (erdos, wald). Per backbone, 1 VOC shard and 2 COCO shards, about 1 h each.
- **CPU:** scoring and report.
