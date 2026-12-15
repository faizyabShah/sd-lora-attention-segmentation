# Run 93 stage 3 (sd21): profile and negative fractions, F

dev93, 649 of 649 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 126, coco 151, context 225, coco60d 147). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.6021; best allowed `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.6021; **incumbent kept**. Best without the guard: `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.6021.

Best − incumbent +0.0000 [+0.0000, +0.0000] (descriptive)

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` (incumbent) | 0.6021 | 0.7575 | 0.6037 | 0.5036 | 0.5437 | ok |
| `t200|r16|S8-16|p5q2F|g1|tau0.6|a0.9|head` | 0.6006 | 0.7589 | 0.6000 | 0.5034 | 0.5399 | ok |
| `t200|r16|S8-16|p10q1F|g1|tau0.6|a0.9|head` | 0.5995 | 0.7574 | 0.6081 | 0.5069 | 0.5256 | fails |
| `t200|r16|S8-16|p10q2F|g1|tau0.6|a0.9|head` | 0.5993 | 0.7556 | 0.6037 | 0.5109 | 0.5268 | fails |
| `t200|r16|S8-16|p2.5q1F|g1|tau0.6|a0.9|head` | 0.5986 | 0.7498 | 0.5896 | 0.5108 | 0.5443 | fails |
| `t200|r16|S8-16|p5q0.5F|g1|tau0.6|a0.9|head` | 0.5982 | 0.7524 | 0.6002 | 0.5036 | 0.5366 | ok |
| `t200|r16|S8-16|p10q0.5F|g1|tau0.6|a0.9|head` | 0.5973 | 0.7555 | 0.6063 | 0.5052 | 0.5222 | fails |
| `t200|r16|S8-16|p10q2N|g1|tau0.6|a0.9|head` | 0.5970 | 0.7556 | 0.6012 | 0.4939 | 0.5373 | ok |
| `t200|r16|S8-16|p5q0.5N|g1|tau0.6|a0.9|head` | 0.5968 | 0.7516 | 0.5997 | 0.4896 | 0.5463 | fails |
| `t200|r16|S8-16|p5q2N|g1|tau0.6|a0.9|head` | 0.5966 | 0.7540 | 0.5985 | 0.4922 | 0.5417 | fails |
| `t200|r16|S8-16|p5q1N|g1|tau0.6|a0.9|head` | 0.5960 | 0.7511 | 0.6024 | 0.4884 | 0.5419 | fails |
| `t200|r16|S8-16|p10q1N|g1|tau0.6|a0.9|head` | 0.5940 | 0.7524 | 0.6051 | 0.4921 | 0.5264 | fails |
| `t200|r16|S8-16|p10q0.5N|g1|tau0.6|a0.9|head` | 0.5939 | 0.7516 | 0.6066 | 0.4895 | 0.5278 | fails |
| `t200|r16|S8-16|p2.5q0.5F|g1|tau0.6|a0.9|head` | 0.5932 | 0.7334 | 0.5890 | 0.5079 | 0.5425 | fails |
| `t200|r16|S8-16|p2.5q1N|g1|tau0.6|a0.9|head` | 0.5926 | 0.7437 | 0.5959 | 0.4834 | 0.5472 | fails |
| `t200|r16|S8-16|p2.5q2F|g1|tau0.6|a0.9|head` | 0.5925 | 0.7386 | 0.5863 | 0.4993 | 0.5459 | fails |
| `t200|r16|S8-16|p2.5q0.5N|g1|tau0.6|a0.9|head` | 0.5900 | 0.7343 | 0.5930 | 0.4880 | 0.5448 | fails |
| `t200|r16|S8-16|p2.5q2N|g1|tau0.6|a0.9|head` | 0.5889 | 0.7321 | 0.5946 | 0.4823 | 0.5468 | fails |
| `t200|r16|none|tau0.6|a0.9` | 0.5490 | 0.7275 | 0.5460 | 0.4465 | 0.4761 | fails |
