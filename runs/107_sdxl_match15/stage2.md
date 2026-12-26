# Run 107 stage 2 (SDXL): walk graph, temperature, alpha

dev94, 1460 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 425, coco 267, context 518, coco60d 250). Rule: best arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Reference `t200|T5|goca|we|first|tau0.6|a0.9` 0.4654; best allowed `t200|T5|goca|we|all|tau0.8|a0.8` 0.4740; chosen **`t200|T5|goca|we|all|tau0.8|a0.8`** 0.4740. Best without the guard: `t200|T5|goca|we|all|tau0.8|a0.8` 0.4740.

Chosen − reference +0.0086 [+0.0036, +0.0115] (descriptive)

| Arm | Score | − ref. | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---:|---|
| `t200|T5|goca|we|all|tau0.8|a0.8` | 0.4740 | +0.0086 | 0.6197 | 0.5110 | 0.3208 | 0.4447 | ok |
| `t200|T5|goca|we|first|tau0.8|a0.8` | 0.4718 | +0.0063 | 0.6199 | 0.5079 | 0.3212 | 0.4379 | ok |
| `t200|T5|goca|we|all|tau0.8|a0.9` | 0.4685 | +0.0031 | 0.6108 | 0.5026 | 0.3207 | 0.4400 | ok |
| `t200|T5|goca|we|all|tau0.6|a0.9` | 0.4681 | +0.0027 | 0.6058 | 0.5094 | 0.3136 | 0.4436 | ok |
| `t200|T5|goca|we|all|tau0.6|a0.8` | 0.4671 | +0.0017 | 0.6031 | 0.5015 | 0.3223 | 0.4414 | ok |
| `t200|T5|goca|we|first|tau1|a0.8` | 0.4668 | +0.0014 | 0.6164 | 0.4990 | 0.3231 | 0.4285 | ok |
| `t200|T5|goca|we|first|tau0.6|a0.8` | 0.4664 | +0.0010 | 0.6071 | 0.5000 | 0.3231 | 0.4353 | ok |
| `t200|T5|goca|we|all|tau1|a0.8` | 0.4663 | +0.0009 | 0.6134 | 0.5009 | 0.3227 | 0.4283 | ok |
| `t200|T5|goca|we|first|tau0.8|a0.9` | 0.4658 | +0.0004 | 0.6117 | 0.5008 | 0.3194 | 0.4313 | ok |
| `t200|T5|goca|we|first|tau0.6|a0.9` (ref.) | 0.4654 | +0.0000 | 0.6087 | 0.5006 | 0.3151 | 0.4372 | ok |
| `t200|T5|goca|we|fl32|tau0.6|a0.8` | 0.4565 | -0.0089 | 0.5935 | 0.4978 | 0.3114 | 0.4231 | fails |
| `t200|T5|goca|we|fl32|tau0.8|a0.8` | 0.4553 | -0.0101 | 0.5959 | 0.4928 | 0.3142 | 0.4184 | fails |
| `t200|T5|goca|we|all|tau1|a0.9` | 0.4522 | -0.0132 | 0.5968 | 0.4908 | 0.3151 | 0.4060 | fails |
| `t200|T5|goca|we|first|tau1|a0.9` | 0.4494 | -0.0160 | 0.5921 | 0.4895 | 0.3145 | 0.4017 | fails |
| `t200|T5|goca|we|fl32|tau0.6|a0.9` | 0.4483 | -0.0171 | 0.5849 | 0.4845 | 0.3084 | 0.4155 | fails |
| `t200|T5|goca|we|fl32|tau1|a0.8` | 0.4482 | -0.0172 | 0.5940 | 0.4879 | 0.3147 | 0.3962 | fails |
| `t200|T5|goca|we|fl32|tau0.8|a0.9` | 0.4439 | -0.0215 | 0.5856 | 0.4823 | 0.3097 | 0.3978 | fails |
| `t200|T5|goca|we|fl32|tau1|a0.9` | 0.4398 | -0.0256 | 0.5826 | 0.4812 | 0.3069 | 0.3885 | fails |
