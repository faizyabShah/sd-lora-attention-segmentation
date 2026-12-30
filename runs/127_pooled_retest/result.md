# Run 127 result: pooled retest on 300 VOC train images (100–400), one paired capture

21-class mIoU, true class list, gate on, no guided filter. Full table with per-subset columns: `result.txt`.

| Lever | Pooled difference [95% CI] | Verdict |
|---|---|---|
| iSeg walk vs our R2 (background rule both) | **+2.3 [+0.2, +4.3]** | holds, modest; subsets +1.3 / +5.5 / −0.6 |
| background class, with iSeg walk | +0.2 [−1.9, +2.4] | no effect |
| background class, with our R2 (vs 0.55) | +2.0 [−0.2, +4.0] | borderline |
| 4 noise draws, iSeg walk | +0.7 [−0.1, +1.4] | borderline, small |
| 4 noise draws, R2 | +0.8 [−0.1, +1.6] | borderline, small |
| best combo (iSeg walk + 4 noise + bgc) vs ours as now | **+3.5 [+0.5, +6.4]** | 77.4 vs 74.0 |

**Paper task (Task 1):**

| Method | Task 1 |
|---|---:|
| ours (R2, 0.55) | 77.5 |
| best combo | 77.6 |
| R2 + 4 noise draws | 78.1 |

## Paired comparison with iSeg (released, SD 2.1, true class list) on the same 300 images

| Method | Task 2 | Task 1 |
|---|---:|---:|
| iSeg | 75.3 | 76.8 |
| ours as now (R2, 0.55) | 74.0 | 77.5 |
| gate + iSeg walk + bgc + 4 noise | **77.4** | **77.6** |

**Differences vs iSeg (image bootstrap, 2,000 resamples):**
- ours as now − iSeg: −1.4 [−4.9, +2.4];
- best − iSeg: **+2.1 [−1.1, +5.4]** (ahead, not significant).

**Per class, best − iSeg (dataset IoU):**

| Class | Difference | Class | Difference |
|---|---:|---|---:|
| sheep | −23.6 | person | +27.0 |
| chair | −17.3 | bottle | +17.9 |
| tv | −13.0 | potted plant | +15.6 |
| bus | −8.8 | train | +15.1 |
| | | boat | +15.0 |
| | | motorbike | +10.2 |

The two methods trade large per-class wins and losses.
