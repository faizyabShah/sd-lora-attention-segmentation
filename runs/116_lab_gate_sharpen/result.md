# Lab 116 confirmation result (registered in PLAN.md, commit 0d63a8d0b)

3090 fresh development items (VOC train 1492, Context train 1108, COCO train VOC classes 199, COCO train 30 dev classes 291);
class-macro mIoU at 0.55, guided filter; 95% image bootstrap (1000) of the mean of the four group differences.

| arm | VOC | Context | COCO VOC cl. | COCO 30 dev | mean of groups |
|---|---:|---:|---:|---:|---|
| inc (adopted) | 76.0 | 47.6 | 64.1 | 50.2 | 59.5 |
| always γ 2 − inc | −1.6 | +1.5 | −0.8 | −0.7 | −0.40 [−1.01, +0.59] |
| R30 − inc | −0.2 | +0.4 | +0.1 | −0.4 | −0.02 [−0.29, +0.58] |
| **R40 − inc (primary)** | −0.1 | +0.5 | +1.1 | +0.1 | **+0.39 [−0.10, +1.06]** |
| R50 − inc | −0.0 | +0.7 | +1.1 | +0.4 | +0.54 [−0.01, +1.17] |

**Primary R40 FAILED** (lower bound −0.10 ≤ 0; worst group −0.1 passes the −0.5 guard). The in-sample +1.0 shrank to +0.4.
Shares switched to γ 2: R30 27%, R40 38%, R50 49%. Not a candidate for a benchmark run.
