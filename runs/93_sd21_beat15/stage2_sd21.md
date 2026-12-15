# Run 93 stage 2 (sd21): gate feature space

dev93, 649 of 649 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 126, coco 151, context 225, coco60d 147). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t200|r16|S8-16|p5q1N|g1|tau0.6|a0.9` 0.5964; best allowed `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.6021; **adopted**. Best without the guard: `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.6021.

Best − incumbent +0.0057 [+0.0011, +0.0092] (descriptive)

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` | 0.6021 | 0.7575 | 0.6037 | 0.5036 | 0.5437 | ok |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9` | 0.5976 | 0.7591 | 0.5902 | 0.5001 | 0.5410 | fails |
| `t200|r16|S8-16|p5q1N|g1|tau0.6|a0.9` (incumbent) | 0.5964 | 0.7521 | 0.6042 | 0.4887 | 0.5407 | ok |
| `t200|r16|S8-16|p5q1N|g1|tau0.6|a0.9|cg` | 0.5961 | 0.7524 | 0.6009 | 0.4859 | 0.5452 | ok |
| `t200|r16|S8-16|p5q1N|g1|tau0.6|a0.9|hcg` | 0.5960 | 0.7540 | 0.6033 | 0.4911 | 0.5357 | ok |
| `t200|r16|S8-16|p5q1N|g1|tau0.6|a0.9|head` | 0.5959 | 0.7512 | 0.6023 | 0.4884 | 0.5419 | ok |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|cg` | 0.5941 | 0.7507 | 0.5959 | 0.4929 | 0.5369 | ok |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|hcg` | 0.5939 | 0.7524 | 0.5967 | 0.4939 | 0.5327 | ok |
| `t200|r16|S8-16|p5q1N|g1|tau0.6|a0.9|hci` | 0.5826 | 0.7419 | 0.5890 | 0.4615 | 0.5381 | fails |
| `t200|r16|S8-16|p5q1N|g1|tau0.6|a0.9|ci` | 0.5798 | 0.7403 | 0.5931 | 0.4480 | 0.5378 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|hci` | 0.5783 | 0.7434 | 0.5861 | 0.4534 | 0.5304 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|ci` | 0.5760 | 0.7397 | 0.5838 | 0.4474 | 0.5332 | fails |
| `t200|r16|none|tau0.6|a0.9` | 0.5490 | 0.7275 | 0.5460 | 0.4465 | 0.4761 | fails |
