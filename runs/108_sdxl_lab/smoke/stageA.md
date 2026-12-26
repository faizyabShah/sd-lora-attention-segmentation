# Run 108 stage A (SDXL lab)

dev94, 7 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 2, coco 2, context 2, coco60d 1).

Rule: per factor, the best level ≥ 0.005 above C with no column more than 0.01 below C; A* = C with every such level. C `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` 0.4615. Picked: px → `px1280|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` (+0.0484), tok → `px1024|wmid|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` (+0.0963), ns → `px1024|we|both|ns4|goca|T5|all|gt200|tau0.8|a0.8` (+0.0484). **A* = `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8`** (scored in stage B).

| Arm | factor | Score | − ref. | voc | coco | context | coco60d | guard |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `px1024|wmid|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | tok | 0.5578 | +0.0963 [+0.008, +0.185] | 0.9900 | 0.7483 | 0.4135 | 0.0794 | ok |
| `px1024|we|G|ns1|goca|T5|all|gt200|tau0.8|a0.8` | enc | 0.5147 | +0.0532 [-0.008, +0.115] | 0.8636 | 0.7920 | 0.4032 | 0.0000 | fails |
| `px1024|we|both|ns4|goca|T5|all|gt200|tau0.8|a0.8` | ns | 0.5098 | +0.0484 [+0.015, +0.082] | 0.8962 | 0.7078 | 0.4093 | 0.0261 | ok |
| `px1280|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | px | 0.5098 | +0.0484 [-0.006, +0.102] | 0.9743 | 0.6469 | 0.3976 | 0.0205 | ok |
| `px1024|we|both|ns1|goca|T5|fx32|gt200|tau0.1|a0.8` | graph | 0.5086 | +0.0471 [-0.092, +0.186] | 0.7427 | 0.8249 | 0.3644 | 0.1024 | fails |
| `px1024|we|both|ns1|fitL60|T5|all|gt200|tau0.8|a0.8` | head | 0.4741 | +0.0126 [-0.074, +0.099] | 0.8400 | 0.7105 | 0.0676 | 0.2781 | fails |
| `px1024|we|L|ns1|goca|T5|all|gt200|tau0.8|a0.8` | enc | 0.4646 | +0.0031 [-0.079, +0.085] | 0.6836 | 0.5085 | 0.4140 | 0.2522 | fails |
| `px1024|wpad|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | tok | 0.4616 | +0.0001 [-0.000, +0.000] | 0.8643 | 0.5517 | 0.4069 | 0.0236 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` (ref.) | — | 0.4615 | +0.0000 [+0.000, +0.000] | 0.8643 | 0.5512 | 0.4064 | 0.0240 | ok |
| `px768|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | px | 0.4576 | -0.0039 [-0.163, +0.155] | 0.5843 | 0.8200 | 0.3683 | 0.0576 | fails |
| `px1024|we|both|ns1|fitT5|T5|all|gt200|tau0.8|a0.8` | head | 0.4519 | -0.0096 [-0.166, +0.147] | 0.6169 | 0.7708 | 0.2224 | 0.1974 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt100|tau0.8|a0.8` | graph | 0.4163 | -0.0452 [-0.094, +0.004] | 0.6627 | 0.5637 | 0.4132 | 0.0256 | fails |
| `px1024|we|both|ns1|goca|T5|fx64|gt200|tau0.05|a0.8` | graph | 0.4075 | -0.0540 [-0.108, -0.000] | 0.9054 | 0.4990 | 0.2199 | 0.0056 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt50|tau0.8|a0.8` | graph | 0.4040 | -0.0575 [-0.126, +0.011] | 0.5977 | 0.5802 | 0.4120 | 0.0261 | fails |
| `px1024|we|both|ns1|goca|T5|fx64|gt200|tau0.1|a0.8` | graph | 0.3215 | -0.1399 [-0.151, -0.129] | 0.4138 | 0.4521 | 0.4133 | 0.0068 | fails |
| `px1024|e|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | tok | 0.1502 | -0.3113 [-0.520, -0.103] | 0.3781 | 0.2213 | 0.0013 | 0.0000 | fails |
