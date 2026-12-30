# Run 126 result (exploratory): primary passed but small; run 124's walk gain did NOT replicate on this set

Fresh images 300–400 of VOC train (100 images), 21-class mIoU, true class list for both.

| Setting | Task 2 | Task 1 |
|---|---:|---:|
| ours as now (R2, 0.55) | 72.3 | 75.1 |
| ours, R2, background rule | 71.9 | 72.1 |
| run 124 winner (iSeg walk, background rule) = n0 | 71.3 | 72.9 |
| avg of 4 noise draws (primary arm) | 72.3 | 74.1 |
| seed + graph averaged over 4 draws (sav4) | 73.0 | 74.6 |
| n0 + background class (bgc) | 74.6 | 76.3 |
| **avg4 + bgc** | **75.1** | **76.8** |
| iSeg as released (SD 2.1, true list) | 75.8 | 76.6 |

- **Primary passed:** avg4 − n0 = **+1.0 [+0.3, +2.1]**. Small.
- **Secondary:**
  - avg4 + bgc − n0 = +3.8 [+1.5, +5.5];
  - sav4 − n0 = +1.8 [+0.9, +2.8];
  - avg2 − n0 = −0.0.
- **Warning: run 124's walk gain does not replicate here.** iSeg walk − our R2 (same background rule) = −0.6 on this set, against +5.6 on images 200–300. Averaged over the 200 fresh images it is about +2.5, with a large set-to-set spread.
- **Background class across the two fresh sets:** +0.1 on images 200–300 (run 125), +3.3 here.
- **On this set iSeg is still ahead:** 75.8 vs our best 75.1.
