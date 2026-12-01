# Run 76: per-backbone read-out settings for SD 2.1-base and SDXL (owner request, 2026-12-01)

Run 75 carried every SD 1.5 setting to SD 2.1-base and SDXL unchanged.

- **SD 2.1-base** scored 3–4 points below SD 1.5.
- **SDXL** scored 13–19 points below SD 1.5, and it was already lower before the gate. The gate added little or hurt.

Several settings were chosen on SD 1.5 alone:

- **32 × 32 cross-attention modules dropped.** This was BRACE's CA-C selection. SDXL's run 75 seed is mostly 32 × 32 modules, and iSeg reads 16 + 32 on SD 2.1.
- **t = 100**, chosen at 512 px.
- **Only the first block of SDXL's 10-block transformers.**
- **SDXL input at 1024 px**, from roughly 500 px photos.

Run 47 showed that SD 2.1 can localise well: iSeg's ungated seed reaches 0.706 on VOC, against 0.564 for ours. This run chooses those settings **per backbone on fresh train photos** and then measures the chosen settings once on VOC val and COCO val2017.

Paper 2's method itself is unchanged: protocols 142/143, the gate, the walk, re-seeding, the filter, and threshold 0.55. Only the backbone-dependent read-out settings below are chosen. SD 1.5 is a descriptive control and is not changed.

## Development set (`dev76`)

- **Photos:** 80 fresh train photos, all new.
  - 40 from VOC train (segmentation list);
  - 40 from COCO train2017.
- **Drawing:** run 54's code and pool order. The draw continues after its sets dev–conf4 and excludes the following:
  - every val item;
  - every profile photo (runs 42/44, which run 75's SDXL profiles also use);
  - every earlier lab set.
- **Items:** every class with ≥ 1% of the photo, as in run 54. Prompt words follow run 44.
- **Metric:**
  - class-macro mIoU at 0.55 on the 64 × 64 map, upsampled bilinearly to the mask and min-maxed, without the edge-aware filter;
  - computed separately for the VOC and COCO columns;
  - the **selection score** is the mean of the two columns.

## Stage A: ungated seed and graph (no gate, no profiles)

Each backbone gets one pass per (t, input size), using run 75's pass code otherwise: fixed noise seed 0, prompt "A photograph of a {word}", no guidance.

Every candidate below is captured from those passes.

- **Seed:** uniform mean over the chosen cross-attention modules (target-token probability, head mean), then min-max.
- **Read-out:** two re-seeding rounds of the walk (τ 0.6, α 0.9, 60 steps; run 66's R2). It runs on the graph's own grid.
- **Grid size:** 64 × 64 for SD and for SDXL at 1024 px; 48 at 768 px; 32 at 512 px. The result is resized to 64 × 64 for scoring.

| | SD 1.5 (control) / SD 2.1-base | SDXL base 1.0 |
|---|---|---|
| t | 50, 100, 200, 400 | 50, 100, 200, 400 |
| Input | 512 | 512, 768, 1024 |
| Seed modules | 15 non-empty subsets of the resolutions {8, 16, 32, 64} (one block per transformer, all 16 transformers) | level subsets {low}, {high}, {low, high}, where low is down_blocks.2, mid and up_blocks.0 and high is down_blocks.1 and up_blocks.1; × blocks {first per transformer, all} |
| Walk graph | up_blocks.3.attentions.{0,1,2} attn1 (as run 75) | up_blocks.1 attn1: {first block per transformer (run 75), all six blocks} |
| Candidates | 60 | 144 |

The run 75 configuration is one of the candidates:

- **SD:** t 100, resolutions {8, 16, 64};
- **SDXL:** t 100, 1024 px, {low, high}, first block, first-block graph.

**Selection rule (A), applied to SD 2.1 and SDXL separately:**

1. Take the candidate with the highest selection score on dev76.
2. If run 75's configuration scores within 0.010 of it, keep run 75's configuration.
3. Exact ties go to the smaller t, then the smaller input size, then fewer modules.

**Descriptive outputs, which nothing is selected on:**

- each single module's seed mIoU;
- SD 1.5's ranking of its own configuration;
- a sheet of per-module maps on 12 dev photos (`sheet`).

## Stage B: gate at the chosen configuration

The profiles are rebuilt at the chosen (t, input size) with run 42's photos and recipe (1,600 size-20 photos, 4 negative centroids, γ 1). There is one exception: if run 75's configuration was kept and its profiles cover the gate modules, they are reused.

Gates come from one module per transformer, the first block, as in run 75. The consensus gate is applied to every seed module, at that module's resolution, exactly as in run 75.

| Candidate | Gate source |
|---|---|
| C-low | mean of the gates below the backbone's highest attention resolution (run 75's rule; for SD it now includes 32 × 32) |
| C-all | mean of every module's gate |

**Selection rule (B):**

- Pick the candidate with the higher dev76 selection score for gated R2. A difference of ≤ 0.010 keeps C-low.
- If both gates score below the ungated R2 on dev76, that is reported. The paper's NEGATE row still uses the chosen gate: no method change.

## Stage C: one measurement on the benchmarks

SD 2.1-base and SDXL are captured with the configurations chosen in A and B.

- **Items:** run 75's items (VOC val 1,947; COCO val2017 5,414 + 4,402).
- **Maps:** seeds none and NEGATE, run 66's scorer with the edge-aware filter at 0.55.
- **Use count:** this is the eighth use of these items.
- **Report:** `runs/76_backbone_settings/result.md`, with three things side by side:
  - the run 75 rows (fixed SD 1.5 settings);
  - the new rows (settings per backbone);
  - NEGATE − none with 95% paired photo-bootstrap intervals (2,000).

The paper table would say "settings chosen per backbone on train photos". Whether it shows run 75's rows, run 76's rows or both is the owner's call after the result.

## Checks

- **Smoke:** 2 dev photos per backbone in a separate work directory. It prints:
  - the module list per level and resolution;
  - the graph grid;
  - that the run 75 configuration's seed reproduces run 75's `u-` seed on that photo's pass (same code path, |diff| < 1e-3 on the 64 × 64 map).
- **Smoke result (before any dev score):** dev76 has 80 photos with 136 items: 58 VOC (19 classes) and 78 COCO (40 classes). The module counts are as planned: SD 16 (8: 1, 16: 5, 32: 5, 64: 5); SDXL 70 (10 high, 60 low).
  - On a V100 (wald, like run 75), the reproduction passes for both backbones: max |diff| ≤ 2.6e-4, which is run 75's fp16 storage.
  - On an A100 (renyi), it differs by up to 1.2e-2 on the seed. Stages A–C therefore run on V100 nodes only (erdos, wald).
- **Stage A scorer:** it reproduces run 75's configuration score from the stored maps.

## Compute

- **GPU:** Stage A is about 1 GPU-hour for SD and 3–4 for SDXL. Stage B is about 2 GPU-hours if profiles are rebuilt. Stage C matches run 75 (about 2 GPU-hours for SD 2.1 and 6 for SDXL).
- **Nodes:** erdos or wald (V100, as run 75), with the 12-hour limit.
- **Driver:** `scripts/jc_lab76.py`.
