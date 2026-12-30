# Run 134 (exploratory): spill negatives for the gate. FAILED on dev, not taken to fresh images

**Idea:** on each word's own reference photos, attention spills from the object onto its surroundings (tables around chairs, road around buses). Use the rows ranked 5–10% by the word's attention, just below the top-5% positives, and keep those less similar to the positive mean than a cut-off. Cluster them into K centroids as extra gate negatives. This is label-free and uses the same reference photos and head features as run 118.

Dev results: VOC train 400–600, gate + iSeg walk, true class list, multi-class mIoU (bgc decoder).

| Negatives | mIoU | chair | dining table | bus |
|---|---:|---:|---:|---:|
| current (run 118) | 74.8 | 29.4 | 56.8 | 81.0 |
| + spill, median cut-off, K = 4 | 71.1 | 31.6 | 66.3 | 68.4 |
| + spill, median cut-off, K = 2 | 69.3 | 37.6 | 63.6 | 68.6 |
| spill only (replace) | 66.5–68.2 | | | |
| + spill, 25th-percentile cut-off | 74.3 | 31.0 | 60.8 | 75.7 |
| + spill, 10th-percentile cut-off | 75.1 | 30.0 | 58.2 | 80.4 |

- **The loose cut-off** helps chair and table but takes real object pixels (bus −13).
- **The strict cut-off** is neutral.
- **Conclusion:** the chair/table confusion is not fixed by negatives drawn from the same photos.
