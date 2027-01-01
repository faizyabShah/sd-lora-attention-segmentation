# Run 143 result (owner exception): SApr8 does NOT beat gm10 on the real sets

mIoU isg, class list given, standard mIoU (classes + background); paired bootstrap 2,000 (`real.txt`). `cur` is
bit-identical to run 139's gm10 (same numbers: 78.1 / 53.8 / 52.9).

| Set | gm10 (cur) | SApr8 | LcPg8 | iSeg given | SApr8 − gm10 | SApr8 − iSeg | gm10 − iSeg |
|---|---:|---:|---:|---:|---|---|---|
| VOC val (1,409) | 78.1 | 77.1 | 77.9 | 76.6 | **−1.0** [−1.5, −0.6] | +0.5 [−0.9, +1.9] | +1.5 [+0.1, +2.9] |
| COCO val (4,571) | 53.8 | 52.7 | 53.5 | 52.1 | **−1.2** [−1.4, −0.6] | +0.6 [−0.5, +1.9] | +1.7 [+0.5, +2.8] |
| Context val (5,104) | 52.9 | 55.7 | 55.5 | 50.8 | **+2.9** [+2.5, +3.2] | +5.0 [+4.2, +5.7] | +2.1 [+1.2, +3.0] |

Reading rule (CI above 0 on every set): **not met**. SApr8 clearly loses on VOC and COCO and clearly gains on Context;
against iSeg it loses significance on VOC and COCO. LcPg8 alone: −0.2 / −0.3 / +2.7, so the Context gain is LcPg8's
listed-word suppression (self-attention adds +0.2 there and costs −0.8 / −0.9 on VOC / COCO).
gm10 stays the multi-class method. The pattern (gain only on Context, about 4.5 listed classes per photo vs about 1.5–2
on VOC / COCO) is descriptive; any rule built on it would be post hoc and need new dev / fresh testing.
