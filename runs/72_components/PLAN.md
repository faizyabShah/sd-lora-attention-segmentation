# Run 72: paper 2 component table, one capture per item (owner request, 2026-11-30)

This is a descriptive run to fill paper 2's component table (`tab:ablation`). It is fixed here before any score. It tunes nothing, promotes nothing, and has no pass/fail rule. Paper 2's method stays as fixed in protocol sections 142 and 143.

It is the fourth use of the real VOC val and COCO val2017 items (after runs 44, 66 and 71).

## Question
How much does each part of the method add when every row comes from the same capture?

The parts are the re-seeded walk, the per-module gate, the low-resolution consensus and the edge-aware filter. The run also compares replacing the propagation.

The table needs one arm that no existing capture has: the per-module gate without consensus. So all arms are captured again, together.

## Capture (one per item)
- **Real photos.** Run 66's items, words, reference profiles (run 42 fit, 20 photos per class) and one t = 100 pass.
  - PASCAL VOC val: 1,947 items.
  - COCO val2017: 9,816 items. These are split by class into the 20 VOC classes (5,414 items) and the other 60 classes (4,402 items).
- **Generated images.** VOC-Sim (490) and COCO-Cap (707), regenerated with run 66's procedure: split, half-split profiles H, and the generation-time graph. This is the graph behind paper 2's generated-benchmarks table.
- **Seeds.** All use uniform module weights.

  | Seed | Gate |
  |---|---|
  | u- | none |
  | uM | per-module gate: each module gated by its own negative-contrast gate (MK4, γ 1), no consensus |
  | uL | low-resolution consensus of the module gates (MK4-LR, γ 1): the method |

- **Maps per seed.** These are run 66's definitions and code (`scripts/jc_d166.py` helpers):

  | Map | Definition |
  |---|---|
  | V0 | two self-attention steps |
  | D1 | one walk |
  | R2 | walk plus two re-seeding rounds |

- **Read-outs.** Run 66's scorer:
  - raw at 0.55;
  - guided filter on V0 and R2;
  - DenseCRF on R2 for uL.
- **Scorer environment.** `D166_WORK=/home/shafa/sg_comp/jc_d172 D166_GUIDED=V0,R2 D166_CRF=R2 D166_CRF_SEEDS=uL`.

## Reported
The report gives class-macro mIoU at 0.55 with a paired image or photo bootstrap (2000). Columns: VOC-Sim, COCO-Cap, COCO VOC classes, COCO other 60, VOC val.

**Table rows** (`scripts/jc_d172.py report`, ROWS):

| Row | Arm |
|---|---|
| Cross-attention seed | u-\|seed raw |
| + re-seeded walk | u-\|R2 raw |
| + per-module gate | uM\|R2 raw |
| + low-res. consensus | uL\|R2 raw |
| + edge-aware filter (method) | uL\|R2 + filter |
| DenseCRF instead of filter | uL\|R2 + DenseCRF |
| two self-attention steps | uL\|V0 raw |
| walk without re-seeding | uL\|D1 raw |
| two steps + edge-aware filter | uL\|V0 + filter |

**Differences with 95% intervals** (CONTRASTS):
- each step against the row above it;
- DenseCRF − filter;
- re-seeded walk − two steps;
- re-seeded walk − one walk;
- method − (two steps + filter).

The paper's cells are these mIoU values ×100. Whatever the result, the table reports every row. No row is dropped or reordered after scoring.

## Checks (before the full capture)
- **Smoke test.** 2 items each of real VOC, real COCO, VOC-Sim and COCO-Cap, scored and reported with tag `_smoke`.
- **Real photos.** The pass is deterministic. The uL seed and R2 maps must match run 66's capture of the same item within 1e-3, or the run stops.
- **Generated images.** Regeneration on a GPU type different from run 66's A100 (renyi) is not pixel-identical, so the first-item difference is printed and not gated. The full-set uL\|R2 + filter is reported next to run 66's (0.813 / 0.744) as a description only.

## Compute
- **GPU (erdos, renyi and wald; owner update 2026-11-30, before any score):** about 7–8 GPU hours. Generated regeneration takes about 16 s per image and real photos about 1 s per item.
- **CPU scoring:** run 66's scorer, with helper processes on hajos and kemeny if needed. These skip existing files and write atomically.
- **Not run:** Context, because the table has no Context column.
