# Run 93 stage 2 (sd15): gate feature space

dev93, 17 of 17 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 3, coco 4, context 5, coco60d 5). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9` 0.6910; best allowed `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9` 0.6910; **incumbent kept**. Best without the guard: `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9` 0.6910.

Best − incumbent +0.0000 [+0.0000, +0.0000] (descriptive)

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9` (incumbent) | 0.6910 | 0.9563 | 0.6063 | 0.6776 | 0.5239 | ok |
| `t100|r8-16-32-64|S16|p5q1F|g1|tau0.6|a0.9|cg` | 0.5763 | 0.9525 | 0.4950 | 0.3485 | 0.5094 | fails |
| `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9|cg` | 0.5761 | 0.9525 | 0.4952 | 0.3471 | 0.5094 | fails |
| `t100|r8-16-32-64|S16|p5q1F|g1|tau0.6|a0.9|hcg` | 0.5756 | 0.9525 | 0.4940 | 0.3467 | 0.5094 | fails |
| `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9|hcg` | 0.5756 | 0.9525 | 0.4941 | 0.3463 | 0.5094 | fails |
| `t100|r8-16-32-64|S16|p5q1F|g1|tau0.6|a0.9` | 0.5742 | 0.9524 | 0.4902 | 0.3446 | 0.5094 | fails |
| `t100|r8-16-32-64|S16|p5q1F|g1|tau0.6|a0.9|head` | 0.5736 | 0.9525 | 0.4884 | 0.3444 | 0.5094 | fails |
| `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9|head` | 0.5736 | 0.9525 | 0.4884 | 0.3444 | 0.5094 | fails |
| `t100|r8-16-32-64|none|tau0.6|a0.9` | 0.5648 | 0.9520 | 0.4573 | 0.3403 | 0.5094 | fails |
| `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9|ci` | 0.5461 | 0.9521 | 0.4544 | 0.2687 | 0.5094 | fails |
| `t100|r8-16-32-64|S16|p5q1N|g1|tau0.6|a0.9|hci` | 0.5454 | 0.9521 | 0.4528 | 0.2674 | 0.5094 | fails |
| `t100|r8-16-32-64|S16|p5q1F|g1|tau0.6|a0.9|ci` | 0.5408 | 0.9521 | 0.4575 | 0.2443 | 0.5094 | fails |
| `t100|r8-16-32-64|S16|p5q1F|g1|tau0.6|a0.9|hci` | 0.5401 | 0.9521 | 0.4560 | 0.2427 | 0.5094 | fails |
