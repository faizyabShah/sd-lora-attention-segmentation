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

## Component ablation (descriptive; ABLATION_PLAN.md, one new capture, `ablation.txt`)

New capture reproduces the run 139 numbers exactly (gm10 isg 78.1 / 53.8 / 52.9).
mIoU, isg decoder unless noted; [95% paired-image bootstrap CI].

| Step (additive) | VOC | COCO | Context |
|---|---|---|---|
| our gated seed, no walk, our background class | 66.7 | 45.7 | 37.3 |
| + iSeg walk | +10.6 [+9.6, +11.5] | +5.9 [+5.3, +6.6] | +3.8 [+3.2, +4.4] |
| + iSeg decoder | −0.6 [−1.3, +0.1] | −0.1 [−0.6, +0.4] | +5.0 [+4.5, +5.4] |
| + joint-prompt seed | +0.3 [+0.1, +0.5] | +0.5 [+0.3, +0.7] | +1.0 [+0.7, +1.3] |
| + competition, no gate | +0.5 [+0.1, +0.8] | +1.5 [+1.1, +2.0] | +4.0 [+3.5, +4.5] |
| + gate in competition (= method) | +0.7 [+0.4, +0.9] | +0.3 [+0.1, +0.6] | +1.8 [+1.4, +2.2] |
| method | 78.1 | 53.8 | 52.9 |

Leave one out from the method (method − without):

| Removed | VOC | COCO | Context |
|---|---|---|---|
| gate everywhere (no gate at all) | +10.5 [+9.4, +11.7] (67.6) | +4.8 [+4.1, +5.4] (49.0) | +8.2 [+7.5, +8.8] (44.7) |
| gated competition | +1.1 [+0.7, +1.5] | +1.8 [+1.4, +2.4] | +5.8 [+5.2, +6.3] |
| joint-prompt seed | +0.3 [+0.1, +0.5] | +0.2 [−0.0, +0.4] | +0.5 [+0.2, +0.8] |
| iSeg walk | +12.9 [+11.8, +14.0] | +8.0 [+7.3, +8.8] | +17.7 [+17.1, +18.2] |
| iSeg decoder (vs our background class) | +0.4 [−0.3, +1.1] | +0.7 [+0.2, +1.2] | +5.9 [+5.5, +6.4] |

Without any gate the method is below iSeg on all three sets (67.6 vs 76.6, 49.0 vs 52.1, 44.7 vs 50.8).
