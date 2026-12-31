# Run 139 result: gated competition (gm10)

## Fresh confirmation (frozen): PASSED

| Fresh train images | iSeg | current (base) | **gm10** | gm10 − iSeg | gm10 − base |
|---|---:|---:|---:|---|---|
| Context [200:400] (200) | 48.6 | 43.2 | **48.9** | +0.3 [−1.9, +3.3] | **+5.7 [+3.4, +8.7]** |
| VOC [1300:1464] (164) | 71.1 | 74.5 | **75.9** | **+4.8 [+1.2, +8.0]** | +1.4 [−0.6, +3.6] |
| COCO train2017 conf (200) | 49.4 | 46.9 | **49.9** | +0.6 [−1.2, +3.2] | +3.0 [+1.7, +4.7] |

- **Both pass conditions hold:** gm10 > iSeg on all three sets, and gm10 − base on Context has its lower bound > 0.
- **The lead over iSeg is clear on VOC and small on Context and COCO** (the CIs include 0).

## Full real sets: running (VOC val, COCO val2017, Context val; gm10 and base in one pass; run 131 iSeg-given maps)

**Implementation note:** the real-set script (xr3.py) adds one guard that the dev script lacked. A word whose tokens fall beyond the 77-token limit of the joint prompt uses its single-prompt seed as its joint seed; the log reports how often this happens. No dev or fresh image was affected by the limit in the smoke test; this is checked on the full run.
