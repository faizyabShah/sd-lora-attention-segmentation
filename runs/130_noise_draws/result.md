# Run 130 (exploratory): how many noise draws? VOC train 400–600 (200 images), gate + iSeg walk, true class list

Multi-class mIoU (Task 2) / paper task (Task 1). Differences vs K = 1: image bootstrap, 1,000 resamples.

| K | Background rule: Task 2 | vs K=1 | bgc: Task 2 | vs K=1 | bgc: Task 1 |
|---:|---:|---|---:|---|---:|
| 1 | 71.4 | | 74.8 | | 74.5 |
| 2 | 71.5 | +0.1 | 74.8 | −0.0 | 75.4 |
| 4 | 72.2 | +0.8 [−0.1, +1.7] | 74.8 | −0.0 | 75.7 |
| 8 | 72.0 | +0.6 | 75.4 | +0.6 [−0.3, +1.7] | 76.1 |
| 16 | 71.5 | +0.1 | 75.3 | +0.4 [−0.4, +1.3] | 76.1 |

- **Plateau:** the gain flattens by K = 4–8 and stays within about +1 throughout.
- **Cost:** compute grows linearly with K (K = 16 took about 9 s per image here).
