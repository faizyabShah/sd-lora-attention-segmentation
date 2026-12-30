# Run 125 result: FAILED primary (exploratory)

Fresh 100 VOC train images, 21-class mIoU, true class list:

| Setting | Task 2 | Task 1 |
|---|---:|---:|
| ours as now (R2, 0.55) | 71.4 | 76.1 |
| run 124 winner (iSeg walk, background rule) | 76.9 | 75.7 |
| + background class (bgc) | 77.0 | 76.5 |
| walk mix, background rule | 75.3 | 75.8 |
| **walk mix + bgc (primary)** | **77.1** | **78.1** |
| walk mix + bgc ×0.8 | 77.4 | 78.4 |

- **Primary:** mixR + bgc − run 124 winner = **+0.1 [−2.8, +2.8]**. Failed. The dev gain (+3.6) did not transfer.
- **Secondary:**
  - background class alone: +0.1;
  - walk mix alone: −1.6;
  - background class on our R2 walk: +2.7 [−0.6, +5.0].
- **Paper task (descriptive):** walk mix + bgc 78.1 vs 75.7 for the winner and 76.1 for ours; not tested.
- **Lesson:** 100 dev images are too noisy for ±3 decisions. The next round uses a 200-image dev.
