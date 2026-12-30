# Run 126: robustness levers on run 124's winner (exploratory; frozen on dev before scoring the fresh set, 2026-12-30)

- **Dev:** 200 VOC train images (0–200 of the seed-2026 shuffle).
- **Fresh:** images 300–400, captured but not scored.
- **Base (n0):** single-word prompt + gate + iSeg walk (8 iterations, ent 0.015).

| Dev, 21-class mIoU | Background rule | bgc |
|---|---:|---:|
| n0 | 79.5 | 78.2 |
| avg of 2 noise draws | 80.4 | 79.2 |
| avg of 4 noise draws | 80.3 | 80.9 |
| seed + graph averaged over 4 draws, one walk (sav4) | 80.5 | 80.4 |

- **Walk graph from t50 / t200:** 80.0 / 77.2.
- **Seed and graph both at t200:** 75.8 (bgc 79.2).
- **ent / iteration grid:** 75.9–80.0, best 6 iterations at 0.015 (80.0).

## Frozen comparison

- **PRIMARY:** avg4 − n0, both with iSeg's background rule. 21-class mIoU, image bootstrap (2,000 resamples). Passes if the 95% CI is above 0.
- **Secondary (descriptive):** avg4 + bgc − n0 with the background rule; sav4 − n0; avg2 − n0; Task 1.
