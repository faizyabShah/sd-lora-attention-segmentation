# Run 124 result: iSeg's components inside our pipeline (true class list for both, gate kept)

Exploratory. The rule was frozen in `PLAN.md` on the dev images, then scored once on 100 fresh VOC train images (200–300 of the seed-2026 shuffle).
Metric: standard 21-class mIoU, no guided filter on either side.

| Setting | Dev (100, in-sample) | Fresh (100) |
|---|---:|---:|
| ours (gate + R2), 0.55 | 72.8 | 71.4 |
| ours (gate + R2), background rule | 74.7 | 71.4 |
| **ours with iSeg's walk (gate kept), background rule** | **75.5** | **76.9** |
| same, no gate | 64.4 | 62.5 |
| joint prompt ×1.6 + clustering + iSeg walk + gate | 75.0 | 76.0 |
| iSeg as released (SD 2.1, true list) | 75.0 | 74.7 |

## Comparisons on the fresh images

- **Primary passed:** iSeg walk − our walk (same decoder) = **+5.6 [+1.9, +8.2]**.
- **Secondary:**
  - iSeg walk − our method as is (0.55) = +5.5 [+1.1, +8.4];
  - gate on top of iSeg's walk = **+14.4 [+9.8, +18.4]** (with our walk: +11.7);
  - joint prompt + clustering + iSeg walk − ours = +4.6 [+0.8, +7.2], no better than the walk alone.
- **Paper task (Task 1, fresh):**

| Method | Task 1 |
|---|---:|
| ours | 76.1 |
| ours with iSeg's walk, background rule | 75.7 |
| ours with iSeg's walk, 0.45 | 76.4 |
| iSeg | 76.4 |

  The walk swap helps multi-class decoding, not the per-class masks.

## Other components on dev (in-sample)

- **Gate:** adds +8 to +15 everywhere.
- **iSeg's layer weights:** hurt (−3 to −5).
- **Joint prompt** (with or without background words and the ×1.6 boost): hurts with our walk (−2 to −3). With iSeg's walk it is roughly level, and clustering then recovers +1 to +3.
- **iSeg walk settings:**
  - the entropy term is essential: ent 0 collapses to 36–58;
  - 4–8 iterations and ent 0.015–0.05 are all similar;
  - with our re-seeding added it is worse (72.9);
  - running ours then iSeg's (75.1), or iSeg's then ours (70.0), adds nothing.
- **Clustering:** hurts with the single-word prompt (−3).

## Late check: guided filter on dev (in-sample, finished after the fresh scoring)

With the guided filter, the dev ranking is unchanged:

| Setting (background rule) | Dev mIoU with filter |
|---|---:|
| iSeg walk | 75.2 |
| our walk | 74.1 |
| joint prompt + clustering + iSeg walk | 75.0 |

The filter does not change the conclusion.
