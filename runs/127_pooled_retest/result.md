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
