# Run 132: shared attention and input resolution on gate + iSeg walk + background class (exploratory; frozen before fresh 700–900, 2026-12-30)

- **Setting:** true class list, VOC train.
- **Dev:** 400–600 (200 images).
- **Fresh:** 700–900 (200 images, never used).
- **Metric:** 21-class mIoU, 1 noise draw, no guided filter.

## Dev results

| Variant | bgc | background rule | Task 1 (bgc) |
|---|---:|---:|---:|
| base | 74.8 | 71.4 | 74.5 |
| **jseed**: class column from joint prompt "a photograph of w1 and … and background" × the word's single-prompt gate | **76.0** | **73.7** | 76.1 |
| rel1: single seed × joint attention share | 75.9 | 72.4 | 76.0 |
| walk on joint-prompt graph | 74.9 | 71.5 | |
| "background" token as the background seed (alone / mixed) | 57.6 / 71.2 | | |
| walked gate as mask | 73.4 | | |
| 640 px | 74.7 | 72.3 | |
| 768 px | 75.6 | 73.5 | |
| **512 + 768 averaged (ms)** | **76.1** | 73.1 | 75.6 (chair +5 / +15) |

## Frozen comparison on fresh 700–900

- **Candidate:** jseed_ms = jseed at 512 and at 768, maps averaged; bgc decoder.
- **PRIMARY:** jseed_ms bgc − base bgc, 21-class mIoU, image bootstrap (2,000 resamples). Passes if the 95% CI is above 0.
- **Secondary (descriptive):** jseed − base and ms − base (each part alone); the same comparisons with the background rule; Task 1.
- **The dev result of the combination** (same script, dev 400–600) is reported once the capture finishes. It does not change the frozen candidate.
