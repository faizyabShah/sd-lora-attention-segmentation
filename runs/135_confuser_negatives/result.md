# Run 135 result: confuser negatives FAILED the frozen test (direction positive); run 136 EM refit failed on dev

Fresh VOC train 900–1100 (200 images), true class list, gate + iSeg walk, multi-class mIoU:

| Arm | bgc mIoU | Task 1 | isg mIoU |
|---|---:|---:|---:|
| current gate | 74.9 | 76.6 | 75.3 |
| **cn2 (frozen)** | **75.7** | 77.2 | 76.2 |
| cn | 75.9 | 77.1 | |

- **PRIMARY**, cn2 − current (bgc): **+0.8 [−0.4, +2.3]**. FAILED, because the lower bound is ≤ 0.
- **Secondary:** cn +1.0 [−0.8, +2.9]; cn2 with isg +0.9 [−0.2, +2.2].
- **Per class, fresh images:** bus improves (+3.5 / +5.6 cn), table +2.9, sofa +1.1. Chair does not improve (31.0 → 29.8), and neither does tv.
- **Dev and fresh agree on direction** (+1.1 and +0.8), so the effect is likely real but small, about +1. Two such tests sit within the noise of 200 images.
- **The run 136 EM refit** (owner idea: reassign the attention band between the positive profile and negative centroids, iterating) was below the current gate on dev for every setting (−1.7 to −2.3). The EM pushes the profile toward spill, and chair and table lose the most. It was not taken to fresh images.

## Bigger test (amendment, frozen 2026-12-30): PASSED

| Images | current gate | cn2 | Δ [95% CI] |
|---|---:|---:|---|
| **900–1300, 400 non-dev (PRIMARY)** | 74.6 | 75.8 | **+1.2 [+0.2, +2.4]** |
| 1100–1300 new only | 74.8 | 76.4 | +1.6 [+0.1, +3.2] |
| 600 incl. dev (biased) | 74.3 | 75.4 | +1.1 [+0.3, +2.0] |
| isg decoder, 400 | 74.4 | 75.6 | +1.2 [+0.4, +2.1] |

- On the 400 images, per class: bus +9.0, table +3.9, chair +2.7, sofa +1.8, tv +0.7, sheep −0.4.
- **The confuser negatives are confirmed on VOC train** (true-list multi-class setting). They are not yet tested on the real benchmark sets.
