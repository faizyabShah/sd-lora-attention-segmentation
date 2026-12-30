# Run 129 result: FAILED (exploratory)

Fresh VOC train images 600–700, gate + iSeg walk, true class list:

| Gate | Task 2 | Task 1 | sheep | chair | tv | bus |
|---|---:|---:|---:|---:|---:|---:|
| current, bgc | 75.3 | 75.1 | 95.7 | 64.7 | 35.7 | 91.4 |
| present-class negatives, bgc | 73.6 | 75.6 | 95.7 | 62.9 | 35.7 | 77.0 |

- **Primary:** pcn − base = **−1.7 [−3.0, +1.1]**. Failed.
- **Bus falls 14 points:** bus and car profiles push each other out when both are present.
- **Per-class weaknesses move between image sets:** sheep is 95.7 here, against 68 in run 127's images.
- **Perfect-gate headroom is real for chair, tv and bus** (+36 / +24 / +14 per item). But none of the label-free gate changes tried (present-class negatives, hole filling, dilation, gain, 32-res gates) captures it without hurting other classes.
- **Diagnosis figures:** `fig/gate_{chair,tv,bus,sheep}.png`.
