# Run 93 stage 6 (sd21): noise draws; threshold

dev93, 649 of 649 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 126, coco 151, context 225, coco60d 147). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.6021; best allowed `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.6021; **incumbent kept**. Best without the guard: `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.6021.

Best − incumbent +0.0000 [+0.0000, +0.0000] (descriptive)

Threshold on the chosen arm: 0.45 0.5999, 0.475 0.6018, 0.5 0.6028, 0.525 0.6030, 0.55 0.6021, 0.575 0.6000, 0.6 0.5969, 0.625 0.5925, 0.65 0.5868 → **0.55**

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` (incumbent) | 0.6021 | 0.7575 | 0.6035 | 0.5037 | 0.5436 | ok |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head|n2` | 0.5956 | 0.7511 | 0.6000 | 0.4912 | 0.5402 | fails |
| `t200|r16|none|tau0.6|a0.9|n2` | 0.5555 | 0.7256 | 0.5672 | 0.4438 | 0.4855 | fails |
| `t200|r16|none|tau0.6|a0.9` | 0.5490 | 0.7275 | 0.5459 | 0.4465 | 0.4761 | fails |
