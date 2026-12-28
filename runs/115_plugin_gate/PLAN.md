# Run 115: the adopted gate inside DiffSegmenter, iSeg and NERVE (run 85 repeated with the run 94 gate)

**Status:** descriptive. Fixed before any full score. Nothing is selected; the paper's supplementary Table `tab:plugin`
and the "Other pipelines" sentence are regenerated from it.

**Why:** run 85 used run 82's gate. That gate was the mean of all 11 low-resolution modules, raw (not head-normalised)
queries and unfiltered negatives. Paper 2 now uses the run 94 gate (protocol 144), so the plug-in numbers must come from
that gate.

## What changes against run 85

| | run 85 | run 115 |
|---|---|---|
| Gate G (64 × 64) | run 82: old MK4, mean of 11 low-res modules | run 114's `ours` arm: head-normalised MK4, F-filtered negatives, K = 4, consensus of mid_block + up_blocks.1 (`scripts/jc_gate115.py gate`) |
| NERVE's walk seeds | run 66 capture (`u-`, `uL`) | run 114 capture (`n|seed`, `ours|seed`) |
| "Our walk" reference | run 66 `uL|R2` / `u-|R2` | run 114 `ours|R2` / `n|R2` (same seeds, same items) |
| Everything else | — | unchanged: run 85's scripts (now env-overridable: `LAB85_GATE`, `LAB85_W66`, `LAB85_SEEDS`, `LAB85_OUT`; defaults reproduce run 85), run 44's items, released settings and read-outs, V100 nodes as run 85 |

## Analyses (as run 85)

1. Gated − ungated per method and set, 95% paired photo bootstrap (2000):
   - DiffSegmenter: gate on its cross-attention map;
   - iSeg: gate on its cross-attention column;
   - NERVE: gate on its CLIP map, raw and peak-matched.
2. Subsets: 20 VOC classes vs other classes (descriptive).
3. NERVE's walk from our gated / ungated seeds against our walk (same seeds).
4. Checks:
   - ungated mIoU vs run 44;
   - share of identical label maps;
   - iSeg's tagger coverage.

## Checks of the gate files

The seed CA · G built in the gate pass reproduces run 114's `ours|seed` on the first 5 items of each shard with a
run 114 capture (max abs diff < 0.05). Smoke on erdos (job 276816): 5 items, 5.3e-4 to 7.6e-4.

## Compute

- Gate dump: about 0.2 s per item on V100 (≈ 2 GPU-hours).
- Methods: as run 85 (≈ 30 GPU-hours) on erdos / wald.
- NERVE jobs wait for run 114's eval (its Context seeds).
- The report waits for run 114's scoring.
