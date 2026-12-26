# Run 108 stage B (SDXL lab)

dev94, 7 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 2, coco 2, context 2, coco60d 1).

Rule: best gated arm with no column more than 0.01 below A* ungated (else best gated). Reference A* `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8` 0.5571; chosen **`px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5t100|both|k8|g1`** 0.5714 (+0.0143 [+0.0089, +0.0197]).

Threshold on the chosen arm: 0.45 0.5768, 0.475 0.5784, 0.5 0.5767, 0.525 0.5744, 0.55 0.5714, 0.575 0.5674, 0.6 0.5632, 0.625 0.5577, 0.65 0.5511 → **0.475**

| Arm | factor | Score | − ref. | voc | coco | context | coco60d | guard |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|oracle|seed|k8|g1` | oracle | 0.8041 | +0.2471 [+0.123, +0.371] | 0.9798 | 0.8237 | 0.8505 | 0.5625 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|oracle|post|k8|g1` | oracle | 0.6341 | +0.0770 [+0.068, +0.086] | 0.9610 | 0.8026 | 0.4189 | 0.3538 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5t100|both|k8|g1` | gate | 0.5714 | +0.0143 [+0.009, +0.020] | 0.9938 | 0.7940 | 0.4117 | 0.0860 | ok |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5t100|seed|k8|g1` | gate | 0.5693 | +0.0122 [+0.011, +0.013] | 0.9938 | 0.7823 | 0.4151 | 0.0860 | ok |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5t100|post|k8|g1` | gate | 0.5645 | +0.0074 [+0.007, +0.008] | 0.9938 | 0.7661 | 0.4120 | 0.0860 | ok |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5t100|post|k8|g0.5` | gate | 0.5593 | +0.0022 [+0.001, +0.004] | 0.9938 | 0.7426 | 0.4147 | 0.0860 | ok |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8` (ref.) | — | 0.5571 | +0.0000 [+0.000, +0.000] | 0.9938 | 0.7329 | 0.4155 | 0.0860 | ok |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|U1|post|k8|g0.5` | gate | 0.5511 | -0.0060 [-0.011, -0.001] | 0.9938 | 0.7211 | 0.4035 | 0.0860 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1` | gate | 0.5509 | -0.0062 [-0.011, -0.001] | 0.9939 | 0.8029 | 0.4069 | 0.0000 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5|post|k8|g0.5` | gate | 0.5503 | -0.0068 [-0.007, -0.006] | 0.9793 | 0.7497 | 0.3948 | 0.0773 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5U1|post|k8|g0.5` | gate | 0.5471 | -0.0100 [-0.010, -0.010] | 0.9793 | 0.7350 | 0.3969 | 0.0773 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5U1|seed|k8|g1` | gate | 0.5410 | -0.0160 [-0.020, -0.012] | 0.9939 | 0.7657 | 0.4045 | 0.0000 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|D1|post|k8|g0.5` | gate | 0.5370 | -0.0201 [-0.037, -0.003] | 0.9938 | 0.7298 | 0.3382 | 0.0860 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1` | r107 | 0.5357 | -0.0213 [-0.044, +0.001] | 0.8917 | 0.8516 | 0.3996 | 0.0000 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5|post|k8|g1` | gate | 0.5279 | -0.0292 [-0.042, -0.016] | 0.9441 | 0.7474 | 0.3773 | 0.0427 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5|both|k8|g1` | gate | 0.5237 | -0.0334 [-0.053, -0.014] | 0.9395 | 0.7798 | 0.3756 | 0.0000 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5U1|post|k8|g1` | gate | 0.5154 | -0.0417 [-0.051, -0.032] | 0.9441 | 0.7098 | 0.3650 | 0.0427 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|U1|post|k8|g1` | gate | 0.5108 | -0.0463 [-0.062, -0.031] | 0.9938 | 0.6266 | 0.3368 | 0.0860 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|U1|seed|k8|g1` | gate | 0.5096 | -0.0474 [-0.091, -0.003] | 0.9938 | 0.5629 | 0.3958 | 0.0860 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|T5U1|both|k8|g1` | gate | 0.4975 | -0.0595 [-0.071, -0.048] | 0.9395 | 0.7064 | 0.3441 | 0.0000 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|D1|post|k8|g1` | gate | 0.4937 | -0.0633 [-0.078, -0.048] | 0.9938 | 0.5650 | 0.3301 | 0.0860 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|D1|seed|k8|g1` | gate | 0.4733 | -0.0838 [-0.136, -0.032] | 0.9938 | 0.4763 | 0.3371 | 0.0860 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | — | 0.4615 | -0.0956 [-0.192, +0.001] | 0.8643 | 0.5512 | 0.4064 | 0.0240 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|U1|both|k8|g1` | gate | 0.4592 | -0.0979 [-0.136, -0.060] | 0.9938 | 0.4245 | 0.3324 | 0.0860 | fails |
| `px1280|wmid|both|ns4|goca|T5|all|gt200|tau0.8|a0.8|D1|both|k8|g1` | gate | 0.4497 | -0.1074 [-0.152, -0.063] | 0.9938 | 0.3951 | 0.3237 | 0.0860 | fails |

## Gate AUC per block (object vs rest at 64 x 64, gain 8; mean over dev items with a profile)

| Block | t | items | AUC |
|---|---:|---:|---:|
| up_blocks.0.attentions.1.transformer_blocks.1.attn2 | 100 | 3 | 0.9715 |
| up_blocks.0.attentions.0.transformer_blocks.1.attn2 | 100 | 3 | 0.9664 |
| up_blocks.0.attentions.0.transformer_blocks.2.attn2 | 100 | 3 | 0.9654 |
| up_blocks.0.attentions.1.transformer_blocks.1.attn2 | 200 | 7 | 0.9142 |
| up_blocks.1.attentions.0.transformer_blocks.0.attn2 | 200 | 3 | 0.8300 |
| mid_block.attentions.0.transformer_blocks.0.attn2 | 200 | 7 | 0.8256 |
| up_blocks.0.attentions.0.transformer_blocks.1.attn2 | 200 | 7 | 0.7976 |
| up_blocks.0.attentions.0.transformer_blocks.0.attn2 | 100 | 3 | 0.7833 |
| up_blocks.0.attentions.0.transformer_blocks.2.attn2 | 200 | 7 | 0.7823 |
| mid_block.attentions.0.transformer_blocks.4.attn2 | 200 | 7 | 0.7665 |
| up_blocks.0.attentions.1.transformer_blocks.5.attn2 | 200 | 7 | 0.7584 |
| up_blocks.0.attentions.2.transformer_blocks.5.attn2 | 200 | 7 | 0.7055 |
| down_blocks.2.attentions.1.transformer_blocks.9.attn2 | 200 | 7 | 0.6800 |
| up_blocks.0.attentions.0.transformer_blocks.0.attn2 | 200 | 7 | 0.6461 |
| up_blocks.0.attentions.2.transformer_blocks.0.attn2 | 200 | 7 | 0.6055 |
| down_blocks.1.attentions.0.transformer_blocks.0.attn2 | 200 | 3 | 0.5889 |
| down_blocks.2.attentions.1.transformer_blocks.0.attn2 | 200 | 7 | 0.5603 |
| up_blocks.1.attentions.1.transformer_blocks.1.attn2 | 200 | 3 | 0.4592 |
| up_blocks.1.attentions.2.transformer_blocks.1.attn2 | 200 | 3 | 0.4542 |
| up_blocks.1.attentions.1.transformer_blocks.0.attn2 | 200 | 3 | 0.4445 |
| mid_block.attentions.0.transformer_blocks.4.attn2 | 100 | 3 | 0.4415 |
| down_blocks.1.attentions.1.transformer_blocks.1.attn2 | 200 | 3 | 0.4180 |
| mid_block.attentions.0.transformer_blocks.9.attn2 | 200 | 7 | 0.3927 |
| down_blocks.1.attentions.0.transformer_blocks.1.attn2 | 200 | 3 | 0.3859 |
| up_blocks.1.attentions.0.transformer_blocks.1.attn2 | 200 | 3 | 0.3272 |
| down_blocks.1.attentions.1.transformer_blocks.0.attn2 | 200 | 3 | 0.3271 |
| up_blocks.1.attentions.2.transformer_blocks.0.attn2 | 200 | 3 | 0.2385 |
