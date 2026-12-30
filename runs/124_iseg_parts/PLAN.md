# Run 124: which iSeg components help our SD 1.5 pipeline for multi-class segmentation (exploratory; rule frozen on dev before scoring a fresh set, 2026-12-30)

## Setting

- **Class list:** both methods get the true class list. The tagger is set aside for now.
- **Gate:** always kept.
- **Metric:** standard 21-class dataset mIoU (Task 2). The paper task (Task 1) is reported alongside.
- **Filter:** no guided filter on either side, so both are scored the same way.

## Components tried inside our pipeline (dev = run 123's 100 VOC train images, in-sample)

| Component | Our default | iSeg's version |
|---|---|---|
| Prompt | single-word prompt | joint prompt (J0); + background words (Jb); + class-token ×1.6 (JbE) |
| Cross-attention layers | r8-16-64 mean | 16: 0.7, 32: 0.3, sum-normalised |
| Clustering | none | KL k-means on the full token distribution |
| Walk | R2 | entropy-reduced self-attention walk (8 iterations, ent 0.015; ent 0 collapses) |
| Decoder | 0.55 | background rule (1 − max)² |

**Dev results:**
- The gate adds +8 to +15 to every variant.
- iSeg's walk is the only clear single gain.
- The joint prompt alone hurts.
- Clustering helps only together with the joint prompt.
- iSeg's layer weights hurt.

## Frozen comparison on the fresh set

- **Fresh set:** images 200–300 of the same seed-2026 shuffle of VOC train, never used before. Captured before this plan; not scored.
- **A** = single prompt + gate + **iSeg walk, iSeg's own defaults** (8 iterations, ent 0.015), decoded with iSeg's background rule.
- **B** = ours (single prompt + gate + R2), decoded with the same background rule.
- **PRIMARY:** A − B, Task 2 mIoU, image bootstrap (2,000 resamples). Passes if the 95% CI is above 0.
- **Secondary (descriptive):**
  - A − B with B at our usual 0.55 (our method as is);
  - A − A without the gate (does the gate still add on top of iSeg's walk?);
  - C = JbE prompt + clustering + gate + iSeg walk (background rule), C − B;
  - Task 1 for all of the above;
  - dev-picked best variants (in-sample picks, for reference only): single prompt + walk with 4 iterations at 0.35; C at 0.45.
