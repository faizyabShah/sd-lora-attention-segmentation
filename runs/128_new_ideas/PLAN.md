# Run 128: new ideas on gate + iSeg walk (exploratory; dev = VOC train 400–600, 200 images; frozen before fresh 600–700)

## Dev results (in-sample)

| Variant | Background rule | bgc | Task 1 (background rule) |
|---|---:|---:|---:|
| E: gate + iSeg walk | 71.4 | 74.8 | 74.5 |
| R: our R2 (0.55: 71.9) | 71.0 | 66.9 | 74.8 |
| flip averaging | 71.9 | 74.8 | 75.0 |
| seeds normalised across classes | 28.9 | — | — |
| joint competitive walk | 64.9 | 74.5 | — |
| cluster smoothing on self-attention | 64.7 | 69.7 | — |
| background seed from seeds, not gate | — | 71.2 | — |
| **Zavg_g: zoom 2×2 tiles, masked by full-photo gate, averaged with full map** | **74.2** | 74.8 | **76.8** |
| tiles only | 65.1 | — | — |
| tiles max | 64.4 | — | — |
| tiles avg, ungated | 70.4 | 74.3 | — |

## Frozen comparison on fresh images 600–700 (100, unused)

- **PRIMARY:** Zavg_g − E, both with iSeg's background rule. 21-class mIoU, image bootstrap (2,000 resamples). Passes if the 95% CI is above 0.
- **Secondary (descriptive):**
  - Zavg_g bgc − E bgc;
  - Task 1 Zavg_g − E (background rule);
  - Zavg_g − our R2 at 0.55 (from the same capture).
