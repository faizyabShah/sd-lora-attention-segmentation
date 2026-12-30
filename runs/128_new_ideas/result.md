# Run 128 result: FAILED (exploratory)

Fresh VOC train images 600–700 (100), 21-class mIoU, true class list:

| Setting | Task 2 | Task 1 |
|---|---:|---:|
| ours (R2, 0.55) | 72.6 | 76.0 |
| gate + iSeg walk, background rule | 72.1 | 74.5 |
| gate + iSeg walk, bgc | **75.3** | 75.1 |
| zoom tiles (Zavg_g), background rule | 73.4 | 75.7 |
| zoom tiles, bgc | 74.4 | 74.4 |

- **Primary:** Zavg_g − E (background rule) = **+1.2 [−1.6, +3.8]**. Failed.
- **Secondary:** zoom tiles with bgc −0.9.
- **Walk swap again does not beat R2 on this set:** −0.5.
- **The background class with iSeg's walk is +3.2 over the background rule on this set,** matching dev 400–600 (+3.4). It was +0.2 in the pooled 300.
- **The other ideas** (flip averaging, cross-class seed normalisation, joint competitive walk, cluster smoothing, seed-based background) did not beat the base on dev.
