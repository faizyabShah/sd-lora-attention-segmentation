# Run 54: frozen candidates (committed before the conf set is scored)

Frozen 2026-11-28 after labs 01–12 on the dev set (scripts in this folder). The conf dumps exist, but no conf map has
been computed or scored. Script: `scripts/lab54_conf.py` (runs once).

## What the dev lab found (in-sample, adaptive: not evidence)

1. **Dev reproduces run 53.** Run 52's walk (RWR on the single layer up_blocks.3.attentions.2) gains only +0.010.
2. **Failure profile under V0:**
   - VOC large objects are precise but under-filled (P 0.91, R 0.81).
   - Context spills onto neighbouring labelled regions: 90% of its false-positive pixels are on other classes.
   - Small Context items are mostly on the wrong object (P 0.06).
3. **Calibration has the most headroom.** A per-item oracle threshold would add +0.106, and the oracle cut tracks the true
   size (ρ −0.44). But no label-free read-out tried beat min-max at 0.55: robust max, median, hysteresis, mass cut,
   Otsu, or a conductance sweep cut.
4. **Failed ideas** (each ≤ +0.003, most negative):
   - region voting (k-means on attention features);
   - two-class foreground/background walk;
   - flattening the hotspot (seed power, reseeding from the map's own mask);
   - other seed signals (end-of-text / padding tokens, head selection, module resolution subsets);
   - encoder-layer or coarse 16 × 16 graphs;
   - a gated walk (the gate as node weight);
   - fill combinations.

   Test-time augmentation (2 more noise seeds, a flip) adds +0.003 at 4× the cost.
5. **What works is the graph.** Averaging the self-attention of the three decoder 64 × 64 layers
   (up_blocks.3.attentions.0/1/2, attn1) gives a better graph than the single layer V0 uses:
   - a broad plateau of +0.018 to +0.029 over layer sets × temperature 0.5–1.0 × restart 0.8–0.95;
   - positive in every column; larger objects gain too;
   - it raises precision everywhere;
   - it is stable across noise seeds (+0.026 at seed 0, +0.027 at seed 1);
   - averaging the graphs beats averaging the per-layer maps (+0.026 vs +0.019).

## Candidates (from the centre of the dev plateau, not its maximum)

| Name | Seed | Propagation | dev Δ vs `uL|V0` (in-sample) |
|---|---|---|---|
| **D1** | our gated seed (unchanged) | walk with restart on the mean of the 3 decoder 64 × 64 attn1 attentions, each at temperature 0.6: r = Σ_{n=1..60} 0.9ⁿ Gⁿ s, head-wise, head mean | +0.026 [+0.014, +0.036]; VOC +0.012, Context +0.018, COCO +0.044; not small +0.031 |
| **D2** | our gated seed (unchanged) | V0 on the same mean graph at temperature 1: two head-wise steps, head mean (only V0's graph changes) | +0.021 [+0.011, +0.032]; VOC +0.013, Context +0.012, COCO +0.037; not small +0.027 |

Both use one SD 1.5 pass and the 0.55 read-out, and both are label-free. The single-layer variants scored higher on dev
(+0.029) but were not chosen, because they are maxima of the grid.

## Decision rule (PREREG section 4)

Each candidate vs `uL|V0` on conf (class key (column, class), class-macro mIoU at 0.55, 2,000-sample paired photo
bootstrap). A candidate is confirmed if all of the following hold:
1. Δ ≥ +0.02, Holm over the 2 candidates (one-sided bootstrap p, α = 0.025);
2. point Δ ≥ 0 in each of VOC, Context and COCO;
3. not-small Δ ≥ −0.005.

Descriptive (no decisions): run 52's RWR, D1 without the gate.
