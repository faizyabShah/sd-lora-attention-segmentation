# Run 93 stage 3 (sd15): profile and negative fractions, F

dev93, 649 of 649 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 126, coco 151, context 225, coco60d 147). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t100|r8-16-64|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.5957; best allowed `t100|r8-16-64|S8-16|p5q2F|g1|tau0.6|a0.9|head` 0.5973; **incumbent kept**. Best without the guard: `t100|r8-16-64|S8-16|p5q2F|g1|tau0.6|a0.9|head` 0.5973.

Best − incumbent +0.0015 [-0.0035, +0.0053] (descriptive)

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t100|r8-16-64|S8-16|p5q2F|g1|tau0.6|a0.9|head` | 0.5973 | 0.7460 | 0.6158 | 0.5251 | 0.5021 | ok |
| `t100|r8-16-64|S8-16|p5q0.5F|g1|tau0.6|a0.9|head` | 0.5967 | 0.7493 | 0.6190 | 0.5236 | 0.4949 | ok |
| `t100|r8-16-64|S8-16|p2.5q0.5F|g1|tau0.6|a0.9|head` | 0.5962 | 0.7245 | 0.6167 | 0.5239 | 0.5197 | fails |
| `t100|r8-16-64|S8-16|p5q1F|g1|tau0.6|a0.9|head` (incumbent) | 0.5957 | 0.7509 | 0.6156 | 0.5184 | 0.4980 | ok |
| `t100|r8-16-64|S8-16|p10q2F|g1|tau0.6|a0.9|head` | 0.5939 | 0.7577 | 0.6185 | 0.5153 | 0.4841 | fails |
| `t100|r8-16-64|S8-16|p2.5q2F|g1|tau0.6|a0.9|head` | 0.5936 | 0.7164 | 0.6206 | 0.5217 | 0.5155 | fails |
| `t100|r8-16-64|S8-16|p2.5q1F|g1|tau0.6|a0.9|head` | 0.5909 | 0.7158 | 0.6162 | 0.5184 | 0.5132 | fails |
| `t100|r8-16-64|S8-16|p10q1F|g1|tau0.6|a0.9|head` | 0.5908 | 0.7557 | 0.6140 | 0.5110 | 0.4826 | fails |
| `t100|r8-16-64|S8-16|p5q1N|g1|tau0.6|a0.9|head` | 0.5903 | 0.7527 | 0.6212 | 0.4947 | 0.4925 | fails |
| `t100|r8-16-64|S8-16|p5q2N|g1|tau0.6|a0.9|head` | 0.5897 | 0.7465 | 0.6315 | 0.4870 | 0.4937 | fails |
| `t100|r8-16-64|S8-16|p10q0.5F|g1|tau0.6|a0.9|head` | 0.5895 | 0.7573 | 0.6134 | 0.5088 | 0.4785 | fails |
| `t100|r8-16-64|S8-16|p2.5q0.5N|g1|tau0.6|a0.9|head` | 0.5883 | 0.7203 | 0.6216 | 0.4968 | 0.5145 | fails |
| `t100|r8-16-64|S8-16|p5q0.5N|g1|tau0.6|a0.9|head` | 0.5864 | 0.7454 | 0.6102 | 0.5003 | 0.4897 | fails |
| `t100|r8-16-64|S8-16|p10q2N|g1|tau0.6|a0.9|head` | 0.5831 | 0.7468 | 0.6169 | 0.4896 | 0.4791 | fails |
| `t100|r8-16-64|S8-16|p2.5q1N|g1|tau0.6|a0.9|head` | 0.5822 | 0.7152 | 0.6227 | 0.4809 | 0.5101 | fails |
| `t100|r8-16-64|S8-16|p10q0.5N|g1|tau0.6|a0.9|head` | 0.5816 | 0.7480 | 0.6051 | 0.4978 | 0.4756 | fails |
| `t100|r8-16-64|S8-16|p2.5q2N|g1|tau0.6|a0.9|head` | 0.5807 | 0.6996 | 0.6253 | 0.4815 | 0.5163 | fails |
| `t100|r8-16-64|S8-16|p10q1N|g1|tau0.6|a0.9|head` | 0.5803 | 0.7492 | 0.6008 | 0.4927 | 0.4784 | fails |
| `t100|r8-16-64|none|tau0.6|a0.9` | 0.5324 | 0.6693 | 0.5741 | 0.4178 | 0.4683 | fails |
