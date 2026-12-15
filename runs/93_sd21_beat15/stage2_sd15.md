# Run 93 stage 2 (sd15): gate feature space

dev93, 649 of 649 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 126, coco 151, context 225, coco60d 147). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t100|r8-16-64|S8-16|p5q1N|g1|tau0.6|a0.9` 0.5885; best allowed `t100|r8-16-64|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.5957; **adopted**. Best without the guard: `t100|r8-16-64|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.5957.

Best − incumbent +0.0073 [+0.0021, +0.0147] (descriptive)

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t100|r8-16-64|S8-16|p5q1F|g1|tau0.6|a0.9|head` | 0.5957 | 0.7509 | 0.6156 | 0.5186 | 0.4979 | ok |
| `t100|r8-16-64|S8-16|p5q1F|g1|tau0.6|a0.9` | 0.5956 | 0.7495 | 0.6187 | 0.5144 | 0.4997 | ok |
| `t100|r8-16-64|S8-16|p5q1F|g1|tau0.6|a0.9|hcg` | 0.5932 | 0.7388 | 0.6274 | 0.5071 | 0.4996 | fails |
| `t100|r8-16-64|S8-16|p5q1N|g1|tau0.6|a0.9|head` | 0.5903 | 0.7527 | 0.6212 | 0.4947 | 0.4925 | ok |
| `t100|r8-16-64|S8-16|p5q1F|g1|tau0.6|a0.9|cg` | 0.5896 | 0.7282 | 0.6165 | 0.5104 | 0.5035 | fails |
| `t100|r8-16-64|S8-16|p5q1N|g1|tau0.6|a0.9|hcg` | 0.5892 | 0.7401 | 0.6243 | 0.4882 | 0.5042 | fails |
| `t100|r8-16-64|S8-16|p5q1N|g1|tau0.6|a0.9` (incumbent) | 0.5885 | 0.7516 | 0.6166 | 0.4928 | 0.4929 | ok |
| `t100|r8-16-64|S8-16|p5q1N|g1|tau0.6|a0.9|cg` | 0.5853 | 0.7363 | 0.6243 | 0.4792 | 0.5014 | fails |
| `t100|r8-16-64|S8-16|p5q1F|g1|tau0.6|a0.9|ci` | 0.5656 | 0.7072 | 0.6050 | 0.4607 | 0.4894 | fails |
| `t100|r8-16-64|S8-16|p5q1F|g1|tau0.6|a0.9|hci` | 0.5648 | 0.7076 | 0.6072 | 0.4648 | 0.4797 | fails |
| `t100|r8-16-64|S8-16|p5q1N|g1|tau0.6|a0.9|hci` | 0.5617 | 0.7198 | 0.6098 | 0.4343 | 0.4830 | fails |
| `t100|r8-16-64|S8-16|p5q1N|g1|tau0.6|a0.9|ci` | 0.5592 | 0.7087 | 0.6113 | 0.4376 | 0.4793 | fails |
| `t100|r8-16-64|none|tau0.6|a0.9` | 0.5324 | 0.6692 | 0.5741 | 0.4178 | 0.4683 | fails |
