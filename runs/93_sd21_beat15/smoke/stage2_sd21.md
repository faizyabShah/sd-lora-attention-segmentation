# Run 93 stage 2 (sd21): gate feature space

dev93, 17 of 17 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 3, coco 4, context 5, coco60d 5). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9` 0.6221; best allowed `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9` 0.6221; **incumbent kept**. Best without the guard: `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9` 0.6221.

Best − incumbent +0.0000 [+0.0000, +0.0000] (descriptive)

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9` (incumbent) | 0.6221 | 0.7141 | 0.6433 | 0.6522 | 0.4789 | ok |
| `t50|r8-16|S16|p5q1F|g1|tau0.6|a0.9|hcg` | 0.5871 | 0.9317 | 0.5473 | 0.4935 | 0.3759 | fails |
| `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9|hcg` | 0.5871 | 0.9317 | 0.5473 | 0.4935 | 0.3759 | fails |
| `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9|head` | 0.5850 | 0.9225 | 0.5474 | 0.4942 | 0.3759 | fails |
| `t50|r8-16|S16|p5q1F|g1|tau0.6|a0.9|head` | 0.5849 | 0.9225 | 0.5473 | 0.4937 | 0.3759 | fails |
| `t50|r8-16|S16|p5q1F|g1|tau0.6|a0.9|cg` | 0.5844 | 0.9208 | 0.5475 | 0.4935 | 0.3759 | fails |
| `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9|cg` | 0.5844 | 0.9208 | 0.5475 | 0.4935 | 0.3759 | fails |
| `t50|r8-16|S16|p5q1F|g1|tau0.6|a0.9` | 0.5837 | 0.9194 | 0.5452 | 0.4941 | 0.3759 | fails |
| `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9|ci` | 0.5584 | 0.9509 | 0.5408 | 0.3659 | 0.3759 | fails |
| `t50|r8-16|S16|p5q1F|g1|tau0.6|a0.9|hci` | 0.5583 | 0.9509 | 0.5411 | 0.3654 | 0.3759 | fails |
| `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9|hci` | 0.5583 | 0.9509 | 0.5410 | 0.3654 | 0.3759 | fails |
| `t50|r8-16|S16|p5q1F|g1|tau0.6|a0.9|ci` | 0.5582 | 0.9509 | 0.5405 | 0.3656 | 0.3759 | fails |
| `t50|r8-16|none|tau0.6|a0.9` | 0.5157 | 0.9504 | 0.3883 | 0.3480 | 0.3759 | fails |
