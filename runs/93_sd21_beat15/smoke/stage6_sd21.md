# Run 93 stage 6 (sd21): noise draws; threshold

dev93, 17 of 17 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 3, coco 4, context 5, coco60d 5). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t50|r8-16|S16|p5q1N|g1|tau0.5|a0.8|up3up2` 0.6552; best allowed `t50|r8-16|S16|p5q1N|g1|tau0.5|a0.8|up3up2` 0.6552; **incumbent kept**. Best without the guard: `t50|r8-16|S16|p5q1N|g1|tau0.5|a0.8|up3up2|n2` 0.6703.

Best − incumbent +0.0000 [+0.0000, +0.0000] (descriptive)

Threshold on the chosen arm: 0.45 0.6564, 0.475 0.6579, 0.5 0.6583, 0.525 0.6576, 0.55 0.6552, 0.575 0.6507, 0.6 0.6455, 0.625 0.6386, 0.65 0.6308 → **0.55**

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t50|r8-16|S16|p5q1N|g1|tau0.5|a0.8|up3up2|n2` | 0.6703 | 0.9135 | 0.6346 | 0.6265 | 0.5065 | fails |
| `t50|r8-16|S16|p5q1N|g1|tau0.5|a0.8|up3up2` (incumbent) | 0.6552 | 0.8235 | 0.6355 | 0.6445 | 0.5174 | ok |
| `t50|r8-16|none|tau0.5|a0.8|up3up2` | 0.5366 | 0.9409 | 0.4179 | 0.3110 | 0.4766 | fails |
| `t50|r8-16|none|tau0.5|a0.8|up3up2|n2` | 0.5068 | 0.9438 | 0.3807 | 0.2858 | 0.4170 | fails |
