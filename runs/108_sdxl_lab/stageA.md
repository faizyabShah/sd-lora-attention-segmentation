# Run 108 stage A (SDXL lab)

dev94, 1460 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 425, coco 267, context 518, coco60d 250).

Rule: per factor, the best level ≥ 0.005 above C with no column more than 0.01 below C; A* = C with every such level. C `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` 0.4740. Picked: none. **A* = `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8`** (scored in stage B).

| Arm | factor | Score | − ref. | voc | coco | context | coco60d | guard |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `px1024|we|both|ns1|fitL60|T5|all|gt200|tau0.8|a0.8` | head | 0.5100 | +0.0360 [+0.019, +0.051] | 0.6754 | 0.5505 | 0.4591 | 0.3551 | fails |
| `px1024|we|both|ns1|fitT5|T5|all|gt200|tau0.8|a0.8` | head | 0.5058 | +0.0317 [+0.019, +0.047] | 0.6775 | 0.5317 | 0.4256 | 0.3881 | fails |
| `px1024|wpad|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | tok | 0.4746 | +0.0006 [-0.000, +0.001] | 0.6204 | 0.5121 | 0.3210 | 0.4450 | ok |
| `px1024|we|both|ns4|goca|T5|all|gt200|tau0.8|a0.8` | ns | 0.4746 | +0.0006 [-0.006, +0.006] | 0.6189 | 0.5016 | 0.3319 | 0.4460 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt100|tau0.8|a0.8` | graph | 0.4742 | +0.0002 [-0.003, +0.003] | 0.6173 | 0.5154 | 0.3249 | 0.4391 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` (ref.) | — | 0.4740 | +0.0000 [+0.000, +0.000] | 0.6197 | 0.5110 | 0.3208 | 0.4447 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt50|tau0.8|a0.8` | graph | 0.4729 | -0.0011 [-0.005, +0.003] | 0.6164 | 0.5133 | 0.3254 | 0.4364 | ok |
| `px1280|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | px | 0.4662 | -0.0079 [-0.016, +0.003] | 0.6104 | 0.5030 | 0.3202 | 0.4312 | fails |
| `px1024|wmid|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | tok | 0.4607 | -0.0133 [-0.021, -0.004] | 0.5876 | 0.4927 | 0.3375 | 0.4251 | fails |
| `px768|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | px | 0.4598 | -0.0142 [-0.023, -0.005] | 0.6050 | 0.5023 | 0.3098 | 0.4222 | fails |
| `px1024|we|both|ns1|goca|T5|fx32|gt200|tau0.1|a0.8` | graph | 0.4550 | -0.0190 [-0.032, -0.005] | 0.6105 | 0.5092 | 0.3260 | 0.3744 | fails |
| `px1024|we|G|ns1|goca|T5|all|gt200|tau0.8|a0.8` | enc | 0.4388 | -0.0352 [-0.048, -0.022] | 0.5716 | 0.4784 | 0.2802 | 0.4250 | fails |
| `px1024|we|both|ns1|goca|T5|fx64|gt200|tau0.05|a0.8` | graph | 0.4180 | -0.0560 [-0.072, -0.044] | 0.5410 | 0.4533 | 0.2929 | 0.3848 | fails |
| `px1024|we|L|ns1|goca|T5|all|gt200|tau0.8|a0.8` | enc | 0.3676 | -0.1064 [-0.120, -0.089] | 0.4519 | 0.3929 | 0.3008 | 0.3249 | fails |
| `px1024|we|both|ns1|goca|T5|fx64|gt200|tau0.1|a0.8` | graph | 0.3582 | -0.1159 [-0.131, -0.096] | 0.4621 | 0.4029 | 0.2706 | 0.2970 | fails |
| `px1024|e|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | tok | 0.2235 | -0.2505 [-0.273, -0.232] | 0.3020 | 0.2625 | 0.1399 | 0.1896 | fails |
