# Run 135: confuser negatives (+ run 136 EM refit, owner idea), plan frozen before scoring fresh images

**Confuser negatives:**
- For each VOC word w, take the 4 COCO words most often mentioned in captions together with w (for chair: person, dining table, sofa, tv).
- Use 15 COCO train photos per confuser where ≥ 2 captions mention the confuser and no caption mentions w. None are run 117 reference photos.
- In each photo, take w's top-1% attention rows in the 4 gate modules (head features), filter them with run 90's F rule, and cluster them into 4 centroids.
- Inference stays label-free: only the word and captioned reference photos are used.

**EM refit (owner idea):**
- Positives are fixed as the top 2% or 5% of each positive photo. The rest of the top-10% band is a candidate set.
- Candidates go to the positive profile or to one of the 4 negative centroids; the absent-photo negatives go to their nearest centroid.
- Means are re-estimated, 10 iterations.

## Dev (VOC train 400–600, true list, gate + iSeg walk + bgc, multi-class mIoU), see dev.txt

| Arm | mIoU |
|---|---:|
| current gate | 74.8 |
| **cn2** (current 4 + first 2 confuser centroids) | **75.9** |
| cn (current 4 + 4 confuser) | 75.7 |
| confuser only | 71.6 |
| EM arms | 69.4–73.1 (all below current) |

## Frozen confirmation

- **Arm:** cn2 vs current gate. Chosen as the largest dev Δ; EM is not carried forward.
- **Images:** fresh VOC train 900–1100 (`conf6`), never scored. Captured in the same run (xsp4f), bgc decoder.
- **Pass:** Δ mIoU (cn2 − base) with paired-image bootstrap (2,000) 95% CI lower bound > 0.
- **Also reported (descriptive):** Task 1; the isg decoder; cn; per-class chair / tv / bus / sheep / table / sofa.

## Amendment 2026-12-30: bigger test (owner request), frozen before capture

- **Arm:** cn2 vs current gate, unchanged.
- **New images:** VOC train 1100–1300 (`conf7`), never captured or scored.
- **PRIMARY:** Δ mIoU (cn2 − base, bgc) on the 400 non-development images 900–1300 (900–1100 from run 135's capture plus 1100–1300 new), paired-image bootstrap (2,000). Pass if the 95% lower bound > 0.
- **Descriptive:** 1100–1300 alone; pooled 600 including dev 400–600 (that set chose cn2, so it is biased); the isg decoder.
- **Code:** captured with xs5.py (same base and cn2 code as xs4.py, plus run 137's joint-gate arms, which do not affect base or cn2).
