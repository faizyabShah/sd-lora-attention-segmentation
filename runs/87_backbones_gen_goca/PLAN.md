# Run 87: Table 4 with the generated benchmarks and GoCA (owner request, 2026-12-04)

JC's comment 6 asks to add the generated benchmarks and GoCA to Table 4 (other backbones). This run is **descriptive**. Nothing is tuned: each backbone keeps the settings Table 4 already uses.

| Backbone | Settings |
|---|---|
| SD 1.5 | the paper method on photos (run 66) |
| SD 2.1-base | run 76: t = 50, 8 + 16 seed modules, low-resolution consensus gate per module |
| SDXL | run 79: t = 100, 1024 px, 60 low-level blocks, T5 gate on the seed |

All three use the R2 walk on their own 64 × 64 graph, the edge-aware filter and threshold 0.55.

## Items

- **Real:**
  - VOC val: 1,947 items;
  - COCO val2017: 9,816 items, split into the 20 VOC classes and the other 60 (Table 4's columns).
  - These reproduce Table 4.
- **Generated:**
  - VOC-Sim: 490 images;
  - COCO-Cap: 707 images.
  - These are run 66's regenerated images, the paper's.
  - SD 2.1 and SDXL cannot replay SD 1.5's generation, so on generated images every backbone, SD 1.5 included, processes the image **as a photo**: one noised pass at the backbone's t, prompt "A photograph of a ⟨word⟩", the backbone's profiles and gate.
  - SD 1.5's generation-route numbers (paper Table 1) are quoted next to them for reference.

## NEGATE (`scripts/jc_bb87.py`)

- **seeds:** one pass per backbone and item gives the ungated and gated seeds on the backbone's walk grid.
- **walk:** a second pass per backbone gives its graph. The R2 walk is run on that graph for all three backbones' seeds (used by run 88). The backbone's own seeds are recomputed in this pass and checked against the seed stage.
- **Table 4 cells:** each backbone's own seed on its own graph.

## GoCA (`scripts/jc_goca87.py`, env goca)

- **Adapter:** the side-N class-word adapter, unchanged (`comparisons/goca/goca_classword.py`, the one used for the earlier GoCA rows). It uses:
  - GoCA's released head and layer aggregation;
  - sum-1 rescaling + per-token renorm+;
  - affinity order 2;
  - prompt "⟨word⟩, background";
  - seed 0 before each extraction.
- **Configs:**
  - SD 1.5 and SDXL: GoCA's shipped configs;
  - SD 2.1-base: side N's `config_model_21.py` (the SD 1.5 config with the version changed) and the sd2-community snapshot.
- **Word:** NEGATE's prompt word for the item.
- **Read-out:** the queried class's 64 × 64 map after affinity, min-max, bilinear to the image.
  - Threshold 0.5 (the adapter's fixed rule) and 0.55 (ours), both reported.
  - GoCA has no released single threshold for one class, and none is tuned here.
- **Gate:** none. GoCA is a comparison row.

## Reported (`result.md`)

- **mIoU per backbone**, on the five columns:
  - NEGATE without the gate;
  - NEGATE;
  - GoCA (0.5);
  - GoCA (0.55).
- **NEGATE gate − none**, with a 95% paired bootstrap (2,000).
- **Checks:**
  - **Reproduction of Table 4 (real):** this run's own-graph numbers next to the Table 4 sources (runs 66, 76, 79).
    - Within 2e-3 is expected on the same GPU type.
    - Differences up to about 1e-2 are expected for SD 2.1 and SDXL on an A100 vs a V100 (run 76).
  - **Seed check:** the maximum own-seed difference between the walk and seed stages.

## Checks

- **Smoke:** 2 items per source and backbone, through seeds, walk, GoCA and scoring, tag `_smoke`.
- **GPU type:** runs 76 and 79 ran on V100s (erdos/wald), so the SD 2.1 and SDXL jobs are sent to erdos or neumann.
