# Run 93 stage 3 (sd21): profile and negative fractions, F

dev93, 17 of 17 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 3, coco 4, context 5, coco60d 5). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9` 0.6221; best allowed `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9` 0.6221; **incumbent kept**. Best without the guard: `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9` 0.6221.

Best − incumbent +0.0000 [+0.0000, +0.0000] (descriptive)

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t50|r8-16|S16|p5q1N|g1|tau0.6|a0.9` (incumbent) | 0.6221 | 0.7141 | 0.6433 | 0.6522 | 0.4789 | ok |
| `t50|r8-16|S16|p2.5q0.5N|g1|tau0.6|a0.9` | 0.5903 | 0.9444 | 0.5402 | 0.5006 | 0.3759 | fails |
| `t50|r8-16|S16|p2.5q0.5F|g1|tau0.6|a0.9` | 0.5893 | 0.9444 | 0.5410 | 0.4957 | 0.3759 | fails |
| `t50|r8-16|S16|p2.5q1F|g1|tau0.6|a0.9` | 0.5878 | 0.9366 | 0.5443 | 0.4945 | 0.3759 | fails |
| `t50|r8-16|S16|p2.5q1N|g1|tau0.6|a0.9` | 0.5878 | 0.9366 | 0.5435 | 0.4953 | 0.3759 | fails |
| `t50|r8-16|S16|p5q0.5F|g1|tau0.6|a0.9` | 0.5872 | 0.9339 | 0.5407 | 0.4982 | 0.3759 | fails |
| `t50|r8-16|S16|p5q0.5N|g1|tau0.6|a0.9` | 0.5871 | 0.9339 | 0.5407 | 0.4981 | 0.3759 | fails |
| `t50|r8-16|S16|p2.5q2N|g1|tau0.6|a0.9` | 0.5870 | 0.9343 | 0.5433 | 0.4944 | 0.3759 | fails |
| `t50|r8-16|S16|p10q0.5F|g1|tau0.6|a0.9` | 0.5869 | 0.9358 | 0.5411 | 0.4946 | 0.3759 | fails |
| `t50|r8-16|S16|p2.5q2F|g1|tau0.6|a0.9` | 0.5868 | 0.9343 | 0.5437 | 0.4932 | 0.3759 | fails |
| `t50|r8-16|S16|p10q0.5N|g1|tau0.6|a0.9` | 0.5868 | 0.9358 | 0.5408 | 0.4947 | 0.3759 | fails |
| `t50|r8-16|S16|p10q1N|g1|tau0.6|a0.9` | 0.5838 | 0.9203 | 0.5472 | 0.4916 | 0.3759 | fails |
| `t50|r8-16|S16|p5q1F|g1|tau0.6|a0.9` | 0.5837 | 0.9194 | 0.5452 | 0.4941 | 0.3759 | fails |
| `t50|r8-16|S16|p10q1F|g1|tau0.6|a0.9` | 0.5836 | 0.9203 | 0.5467 | 0.4913 | 0.3759 | fails |
| `t50|r8-16|S16|p5q2N|g1|tau0.6|a0.9` | 0.5828 | 0.9161 | 0.5457 | 0.4936 | 0.3759 | fails |
| `t50|r8-16|S16|p5q2F|g1|tau0.6|a0.9` | 0.5825 | 0.9161 | 0.5453 | 0.4928 | 0.3759 | fails |
| `t50|r8-16|S16|p10q2N|g1|tau0.6|a0.9` | 0.5805 | 0.9082 | 0.5465 | 0.4915 | 0.3759 | fails |
| `t50|r8-16|S16|p10q2F|g1|tau0.6|a0.9` | 0.5803 | 0.9082 | 0.5460 | 0.4912 | 0.3759 | fails |
| `t50|r8-16|none|tau0.6|a0.9` | 0.5157 | 0.9504 | 0.3883 | 0.3480 | 0.3759 | fails |
