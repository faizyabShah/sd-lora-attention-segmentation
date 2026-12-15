# Run 93 stage 6 (sd15): noise draws; threshold

dev93, 649 of 649 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 126, coco 151, context 225, coco60d 147). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t100|r8-16-64|S8-16|p5q1F|g1|tau0.8|a0.8|head` 0.6028; best allowed `t100|r8-16-64|S8-16|p5q1F|g1|tau0.8|a0.8|head|n2` 0.6032; **incumbent kept**. Best without the guard: `t100|r8-16-64|S8-16|p5q1F|g1|tau0.8|a0.8|head|n2` 0.6032.

Best − incumbent +0.0004 [-0.0051, +0.0060] (descriptive)

Threshold on the chosen arm: 0.45 0.5941, 0.475 0.5984, 0.5 0.6011, 0.525 0.6026, 0.55 0.6028, 0.575 0.6019, 0.6 0.5999, 0.625 0.5962, 0.65 0.5911 → **0.55**

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t100|r8-16-64|S8-16|p5q1F|g1|tau0.8|a0.8|head|n2` | 0.6032 | 0.7556 | 0.6343 | 0.5134 | 0.5095 | ok |
| `t100|r8-16-64|S8-16|p5q1F|g1|tau0.8|a0.8|head` (incumbent) | 0.6028 | 0.7561 | 0.6312 | 0.5217 | 0.5022 | ok |
| `t100|r8-16-64|none|tau0.8|a0.8` | 0.5362 | 0.6779 | 0.5856 | 0.4196 | 0.4618 | fails |
| `t100|r8-16-64|none|tau0.8|a0.8|n2` | 0.5334 | 0.6761 | 0.5823 | 0.4167 | 0.4585 | fails |
