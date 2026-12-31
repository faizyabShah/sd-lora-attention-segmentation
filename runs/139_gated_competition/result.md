# Run 139 result: gated competition (gm10)

## Fresh confirmation (frozen): PASSED

| Fresh train images | iSeg | current (base) | **gm10** | gm10 − iSeg | gm10 − base |
|---|---:|---:|---:|---|---|
| Context [200:400] (200) | 48.6 | 43.2 | **48.9** | +0.3 [−1.9, +3.3] | **+5.7 [+3.4, +8.7]** |
| VOC [1300:1464] (164) | 71.1 | 74.5 | **75.9** | **+4.8 [+1.2, +8.0]** | +1.4 [−0.6, +3.6] |
| COCO train2017 conf (200) | 49.4 | 46.9 | **49.9** | +0.6 [−1.2, +3.2] | +3.0 [+1.7, +4.7] |

- **Both pass conditions hold:** gm10 > iSeg on all three sets, and gm10 − base on Context has its lower bound > 0.
- **The lead over iSeg is clear on VOC and small on Context and COCO** (the CIs include 0).

## Full real sets (frozen): PASSED on all three

Run 131's items, true primary class list, one noise draw; iSeg = run 131's iSeg-given maps (SD 2.1, released per-dataset configs).

| Set | iSeg | ours, run 131 system (K8 bgc) | current, isg decoder | **gm10** | **gm10 − iSeg [95% CI]** | gm10 − current |
|---|---:|---:|---:|---:|---|---|
| VOC val (1,409) | 76.6 | 78.0 | 76.7 | **78.1** | **+1.5 [+0.02, +2.9]** | +1.4 [+0.9, +1.9] |
| COCO val2017 (4,571) | 52.1 | 52.3 | 51.5 | **53.8** | **+1.7 [+0.5, +2.8]** | +2.3 [+1.8, +3.0] |
| Context val (5,104) | 50.8 | 41.1 | 46.1 | **52.9** | **+2.1 [+1.3, +3.0]** | +6.8 [+6.2, +7.4] |

- **The frozen overall claim holds:** "better than iSeg on all three sets" (every lower bound > 0).
- **VOC is the narrowest:** its lower bound is +0.022 (2.4% of bootstrap resamples ≤ 0).
- **Task 1** (paper task), gm10 vs iSeg: VOC 77.0 vs 76.2, COCO 53.8 vs 52.3, Context 53.5 vs 49.8.
- **Truncation:** no image hit the 77-token limit of the joint prompt (0 truncated words), so the guard never fired.
- **cm10** (competition without the gate) is weaker: VOC +0.9, COCO +1.4, Context +0.3, with only COCO's lower bound > 0. The gate inside the competition is what makes it beat iSeg everywhere.
