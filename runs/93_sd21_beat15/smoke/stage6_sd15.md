# Run 93 stage 6 (sd15): noise draws; threshold

dev93, 17 of 17 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 3, coco 4, context 5, coco60d 5). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9|k8` 0.7075; best allowed `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9|k8|n2` 0.7130; **adopted**. Best without the guard: `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9|k8|n2` 0.7130.

Best − incumbent +0.0055 [-0.0062, +0.0141] (descriptive)

Threshold on the chosen arm: 0.45 0.6819, 0.475 0.6903, 0.5 0.6977, 0.525 0.7060, 0.55 0.7130, 0.575 0.7162, 0.6 0.7182, 0.625 0.7174, 0.65 0.7140 → **0.6**

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9|k8|n2` | 0.7130 | 0.9541 | 0.6312 | 0.7301 | 0.5366 | ok |
| `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9|k8` (incumbent) | 0.7075 | 0.9561 | 0.6029 | 0.7269 | 0.5440 | ok |
| `t100|r8-16-32-64|none|tau0.6|a0.9|n2` | 0.5680 | 0.9447 | 0.4663 | 0.3434 | 0.5176 | fails |
| `t100|r8-16-32-64|none|tau0.6|a0.9` | 0.5648 | 0.9520 | 0.4573 | 0.3403 | 0.5094 | fails |
