# Run 88: why SDXL is about ten points lower (owner request, 2026-12-04)

JC's comment 6 asks why SDXL is about 10 points lower in absolute terms (Table 4: VOC 55.0 / 64.9 for no gate / NEGATE, vs 65.0 / 74.9 for SD 1.5). This is a **descriptive diagnosis** that uses run 87's capture. Nothing is tuned or promoted.

## Design: seed backbone × graph backbone

NEGATE has two backbone-dependent parts:
- the **seed**: cross-attention, plus the gate;
- the **graph**: the self-attention that the walk runs on.

All three backbones' graphs are 64 × 64, so every seed can be walked on every graph.

Run 87's `walk` stage does exactly that, in one capture per graph backbone:

| Factor | Levels |
|---|---|
| Seed | SD 1.5, SD 2.1, SDXL × {no gate, gate} |
| Graph | SD 1.5, SD 2.1, SDXL |

Every cell uses the R2 walk, the edge-aware filter and threshold 0.55.

- **Items:** run 87's real items (VOC val; COCO-Object, all 80 classes) and its generated images (VOC-Sim, COCO-Cap, processed as photos).

## Hypotheses and measurements

| # | Hypothesis | Measurement |
|---|---|---|
| H1 | SDXL's **seed** is the weak part. | SDXL seed − SD 1.5 seed on the same graph, for both the SD 1.5 graph and the SDXL graph. Seed AUROC (object vs rest at 64 × 64) and seed mass on the object, per backbone. |
| H2 | SDXL's **graph** is the weak part. | SDXL graph − SD 1.5 graph for the same seed, both SD 1.5's and SDXL's. |
| H3 | **Calibration:** SDXL's maps rank pixels well but the fixed 0.55 threshold suits them less. | Each backbone's own pipeline at 0.55 vs the best single threshold per column. This is an in-sample oracle, diagnostic only. |
| H4 | **Weaker word attention.** | The mean raw word probability of the seed, per backbone. With SDXL's two text encoders and 77 keys, the word may take less attention mass. |

Each paired contrast gets a 95% bootstrap interval (2,000). Contrasts across graph folders are paired by item; the items are identical by construction.

**No pass/fail rule.** The result lists which part accounts for the gap and by how much. The paper text will state measured differences only.

## Steps

1. Run 87's `seeds` and `walk` stages; run 66's scorer on each graph folder.
2. **diag88 (CPU):** per-item seed AUROC, object mass and raw word mass for each backbone.
3. **report88** → `result.md`.

## Checks

- **Smoke:** run 87's smoke, plus diag88 and report88 with tag `_smoke`.
- The own-seed / own-graph cells reproduce Table 4 (run 87's check).
