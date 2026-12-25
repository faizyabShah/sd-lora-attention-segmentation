# Run 107 stage 1 (SDXL): seed: noise step, blocks, head aggregation, token read-out

dev94, 7 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 2, coco 2, context 2, coco60d 1). Rule: best arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Reference `t100|L60|mean|w|first|tau0.6|a0.9` 0.4423; best allowed `t200|DM|mean|we|first|tau0.6|a0.9` 0.5335; chosen **`t200|DM|mean|we|first|tau0.6|a0.9`** 0.5335. Best without the guard: `t200|DM|goca|rt|first|tau0.6|a0.9` 0.5354.

Chosen − reference +0.0912 [+0.0283, +0.1541] (descriptive)

| Arm | Score | − ref. | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---:|---|
| `t200|DM|goca|rt|first|tau0.6|a0.9` | 0.5354 | +0.0930 | 0.9665 | 0.6483 | 0.3862 | 0.1405 | fails |
| `t200|DM|goca|w|first|tau0.6|a0.9` | 0.5354 | +0.0930 | 0.9665 | 0.6483 | 0.3862 | 0.1405 | fails |
| `t200|DM|mean|we|first|tau0.6|a0.9` | 0.5335 | +0.0912 | 0.9900 | 0.6213 | 0.3642 | 0.1587 | ok |
| `t200|DM|mean|rt|first|tau0.6|a0.9` | 0.5330 | +0.0907 | 0.8098 | 0.8135 | 0.3678 | 0.1408 | fails |
| `t200|DM|mean|w|first|tau0.6|a0.9` | 0.5330 | +0.0907 | 0.8098 | 0.8135 | 0.3678 | 0.1408 | fails |
| `t200|DM|goca|we|first|tau0.6|a0.9` | 0.5293 | +0.0870 | 0.9903 | 0.5931 | 0.3913 | 0.1427 | fails |
| `t50|L60|goca|we|first|tau0.6|a0.9` | 0.5212 | +0.0789 | 0.8780 | 0.6484 | 0.4075 | 0.1510 | fails |
| `t100|DM|goca|we|first|tau0.6|a0.9` | 0.5144 | +0.0720 | 0.9692 | 0.5784 | 0.3679 | 0.1419 | fails |
| `t50|T5|mean|we|first|tau0.6|a0.9` | 0.4985 | +0.0562 | 0.6757 | 0.6850 | 0.4181 | 0.2155 | fails |
| `t50|T5|mean|rt|first|tau0.6|a0.9` | 0.4974 | +0.0551 | 0.6765 | 0.6918 | 0.4159 | 0.2056 | fails |
| `t50|T5|mean|w|first|tau0.6|a0.9` | 0.4974 | +0.0551 | 0.6765 | 0.6918 | 0.4159 | 0.2056 | fails |
| `t200|MU|hmm|rt|first|tau0.6|a0.9` | 0.4967 | +0.0543 | 0.8846 | 0.4945 | 0.4024 | 0.2051 | ok |
| `t200|MU|hmm|w|first|tau0.6|a0.9` | 0.4967 | +0.0543 | 0.8846 | 0.4945 | 0.4024 | 0.2051 | ok |
| `t200|L60|mean|we|first|tau0.6|a0.9` | 0.4933 | +0.0510 | 0.9560 | 0.4319 | 0.4026 | 0.1828 | fails |
| `t50|L60|goca|rt|first|tau0.6|a0.9` | 0.4931 | +0.0508 | 0.8698 | 0.5423 | 0.4090 | 0.1514 | fails |
| `t50|L60|goca|w|first|tau0.6|a0.9` | 0.4931 | +0.0508 | 0.8698 | 0.5423 | 0.4090 | 0.1514 | fails |
| `t200|U0|mean|rt|first|tau0.6|a0.9` | 0.4925 | +0.0502 | 0.8697 | 0.4833 | 0.4030 | 0.2141 | ok |
| `t200|U0|mean|w|first|tau0.6|a0.9` | 0.4925 | +0.0502 | 0.8697 | 0.4833 | 0.4030 | 0.2141 | ok |
| `t200|L60|mean|rt|first|tau0.6|a0.9` | 0.4865 | +0.0441 | 0.8953 | 0.4626 | 0.4035 | 0.1844 | fails |
| `t200|L60|mean|w|first|tau0.6|a0.9` | 0.4865 | +0.0441 | 0.8953 | 0.4626 | 0.4035 | 0.1844 | fails |
| `t200|MU|mean|rt|first|tau0.6|a0.9` | 0.4848 | +0.0424 | 0.8756 | 0.4557 | 0.4038 | 0.2040 | fails |
| `t200|MU|mean|w|first|tau0.6|a0.9` | 0.4848 | +0.0424 | 0.8756 | 0.4557 | 0.4038 | 0.2040 | fails |
| `t100|L60|goca|rt|first|tau0.6|a0.9` | 0.4836 | +0.0413 | 0.8690 | 0.4929 | 0.4148 | 0.1576 | ok |
| `t100|L60|goca|w|first|tau0.6|a0.9` | 0.4836 | +0.0413 | 0.8690 | 0.4929 | 0.4148 | 0.1576 | ok |
| `t200|D2|mean|we|first|tau0.6|a0.9` | 0.4830 | +0.0406 | 0.6734 | 0.7606 | 0.3610 | 0.1368 | fails |
| `t200|U0|mean|we|first|tau0.6|a0.9` | 0.4813 | +0.0390 | 0.8555 | 0.4619 | 0.3995 | 0.2082 | fails |
| `t100|L60|goca|we|first|tau0.6|a0.9` | 0.4801 | +0.0377 | 0.8720 | 0.4775 | 0.4151 | 0.1557 | fails |
| `t200|MU|mean|we|first|tau0.6|a0.9` | 0.4792 | +0.0369 | 0.8826 | 0.4434 | 0.4023 | 0.1886 | fails |
| `t200|D2|goca|we|first|tau0.6|a0.9` | 0.4784 | +0.0360 | 0.7254 | 0.6606 | 0.3908 | 0.1367 | fails |
| `t200|MU|hmm|we|first|tau0.6|a0.9` | 0.4773 | +0.0349 | 0.9005 | 0.4335 | 0.4002 | 0.1749 | fails |
| `t50|MU|mean|rt|first|tau0.6|a0.9` | 0.4754 | +0.0330 | 0.8597 | 0.4612 | 0.4061 | 0.1745 | fails |
| `t50|MU|mean|w|first|tau0.6|a0.9` | 0.4754 | +0.0330 | 0.8597 | 0.4612 | 0.4061 | 0.1745 | fails |
| `t200|L60|goca|rt|first|tau0.6|a0.9` | 0.4709 | +0.0286 | 0.8810 | 0.4537 | 0.4024 | 0.1465 | fails |
| `t200|L60|goca|w|first|tau0.6|a0.9` | 0.4709 | +0.0286 | 0.8810 | 0.4537 | 0.4024 | 0.1465 | fails |
| `t200|L60|hmm|we|first|tau0.6|a0.9` | 0.4697 | +0.0274 | 0.9508 | 0.4461 | 0.4019 | 0.0800 | fails |
| `t200|L60|goca|we|first|tau0.6|a0.9` | 0.4688 | +0.0265 | 0.8833 | 0.4401 | 0.4015 | 0.1503 | fails |
| `t50|T5|goca|we|first|tau0.6|a0.9` | 0.4685 | +0.0262 | 0.8149 | 0.6413 | 0.4132 | 0.0047 | fails |
| `t50|T5|goca|rt|first|tau0.6|a0.9` | 0.4671 | +0.0247 | 0.8286 | 0.6224 | 0.4138 | 0.0035 | fails |
| `t50|T5|goca|w|first|tau0.6|a0.9` | 0.4671 | +0.0247 | 0.8286 | 0.6224 | 0.4138 | 0.0035 | fails |
| `t50|D2|goca|rt|first|tau0.6|a0.9` | 0.4651 | +0.0228 | 0.6653 | 0.6931 | 0.3657 | 0.1364 | fails |
| `t100|L60|mean|w|first|tau0.6|a0.9` (ref.) | 0.4423 | +0.0000 | 0.7415 | 0.4932 | 0.3686 | 0.1661 | ok |

## Factor means (stage 1, all arms with that level)

| Factor | Level | mean score |
|---|---|---:|
| t | 50 | 0.3919 |
| t | 100 | 0.3932 |
| t | 200 | 0.4268 |
| fam | L60 | 0.4434 |
| fam | D2 | 0.3985 |
| fam | MID | 0.3523 |
| fam | U0 | 0.4052 |
| fam | MU | 0.4326 |
| fam | DM | 0.4416 |
| fam | U0a0 | 0.3458 |
| fam | T5 | 0.4121 |
| head | mean | 0.4222 |
| head | hmm | 0.3620 |
| head | goca | 0.4276 |
| tok | w | 0.4036 |
| tok | we | 0.4047 |
| tok | rt | 0.4036 |
