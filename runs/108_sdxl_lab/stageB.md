# Run 108 stage B (SDXL lab)

dev94, 1460 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 425, coco 267, context 518, coco60d 250).

Rule: best gated arm with no column more than 0.01 below A* ungated (else best gated). Reference A* `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` 0.4740; chosen **`px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5t100|seed|k8|g1`** 0.5301 (+0.0561 [+0.0412, +0.0688]).

Threshold on the chosen arm: 0.45 0.5276, 0.475 0.5300, 0.5 0.5310, 0.525 0.5310, 0.55 0.5301, 0.575 0.5283, 0.6 0.5256, 0.625 0.5217, 0.65 0.5163 → **0.55**

| Arm | factor | Score | − ref. | voc | coco | context | coco60d | guard |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|oracle|seed|k8|g1` | oracle | 0.7704 | +0.2964 [+0.271, +0.310] | 0.8108 | 0.7740 | 0.7540 | 0.7431 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|oracle|post|k8|g1` | oracle | 0.6921 | +0.2180 [+0.200, +0.236] | 0.7568 | 0.6826 | 0.6028 | 0.7261 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1` | r107 | 0.5340 | +0.0600 [+0.048, +0.074] | 0.6883 | 0.5794 | 0.4064 | 0.4619 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5t100|seed|k8|g1` | gate | 0.5301 | +0.0561 [+0.041, +0.069] | 0.6813 | 0.5907 | 0.3928 | 0.4555 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|both|k8|g1` | gate | 0.5053 | +0.0313 [+0.016, +0.046] | 0.6432 | 0.5512 | 0.3832 | 0.4437 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5t100|both|k8|g1` | gate | 0.5019 | +0.0279 [+0.008, +0.042] | 0.6389 | 0.5666 | 0.3683 | 0.4339 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|post|k8|g0.5` | gate | 0.4895 | +0.0154 [+0.010, +0.021] | 0.6367 | 0.5221 | 0.3435 | 0.4556 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5U1|seed|k8|g1` | gate | 0.4886 | +0.0146 [+0.005, +0.029] | 0.6277 | 0.5279 | 0.3938 | 0.4051 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5t100|post|k8|g0.5` | gate | 0.4869 | +0.0129 [+0.008, +0.018] | 0.6358 | 0.5206 | 0.3385 | 0.4527 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|post|k8|g1` | gate | 0.4802 | +0.0061 [-0.004, +0.016] | 0.6238 | 0.5076 | 0.3389 | 0.4504 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5t100|post|k8|g1` | gate | 0.4773 | +0.0032 [-0.007, +0.013] | 0.6201 | 0.5060 | 0.3330 | 0.4500 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5U1|post|k8|g0.5` | gate | 0.4760 | +0.0020 [-0.003, +0.006] | 0.6213 | 0.5097 | 0.3352 | 0.4379 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` (ref.) | — | 0.4740 | +0.0000 [+0.000, +0.000] | 0.6197 | 0.5110 | 0.3208 | 0.4447 | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5U1|post|k8|g1` | gate | 0.4467 | -0.0274 [-0.038, -0.019] | 0.5658 | 0.4752 | 0.3336 | 0.4120 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5U1|both|k8|g1` | gate | 0.4439 | -0.0301 [-0.043, -0.014] | 0.5514 | 0.4741 | 0.3732 | 0.3768 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|D1|post|k8|g0.5` | gate | 0.4381 | -0.0359 [-0.043, -0.031] | 0.5681 | 0.4583 | 0.3141 | 0.4120 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|U1|post|k8|g0.5` | gate | 0.4274 | -0.0467 [-0.056, -0.040] | 0.5402 | 0.4662 | 0.3095 | 0.3936 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|D1|seed|k8|g1` | gate | 0.4118 | -0.0622 [-0.073, -0.045] | 0.5358 | 0.4271 | 0.3267 | 0.3578 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|U1|seed|k8|g1` | gate | 0.3703 | -0.1038 [-0.116, -0.088] | 0.4628 | 0.4012 | 0.3047 | 0.3123 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|D1|post|k8|g1` | gate | 0.3446 | -0.1294 [-0.141, -0.121] | 0.4422 | 0.3518 | 0.2678 | 0.3168 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|D1|both|k8|g1` | gate | 0.3086 | -0.1655 [-0.181, -0.153] | 0.3941 | 0.3095 | 0.2629 | 0.2677 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|U1|post|k8|g1` | gate | 0.3051 | -0.1689 [-0.183, -0.158] | 0.3680 | 0.3282 | 0.2371 | 0.2872 | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|U1|both|k8|g1` | gate | 0.2567 | -0.2173 [-0.234, -0.203] | 0.3058 | 0.2742 | 0.2122 | 0.2346 | fails |

## Gate AUC per block (object vs rest at 64 x 64, gain 8; mean over dev items with a profile)

| Block | t | items | AUC |
|---|---:|---:|---:|
| up_blocks.0.attentions.0.transformer_blocks.2.attn2 | 200 | 1460 | 0.8406 |
| up_blocks.0.attentions.0.transformer_blocks.2.attn2 | 100 | 1460 | 0.8338 |
| up_blocks.0.attentions.1.transformer_blocks.1.attn2 | 200 | 1460 | 0.8335 |
| up_blocks.0.attentions.0.transformer_blocks.1.attn2 | 200 | 1460 | 0.8291 |
| up_blocks.0.attentions.1.transformer_blocks.1.attn2 | 100 | 1460 | 0.8235 |
| up_blocks.0.attentions.0.transformer_blocks.1.attn2 | 100 | 1460 | 0.8219 |
| up_blocks.0.attentions.2.transformer_blocks.5.attn2 | 200 | 1460 | 0.7199 |
| up_blocks.0.attentions.0.transformer_blocks.0.attn2 | 200 | 1460 | 0.7043 |
| up_blocks.0.attentions.1.transformer_blocks.5.attn2 | 200 | 1460 | 0.7015 |
| down_blocks.2.attentions.1.transformer_blocks.9.attn2 | 200 | 1460 | 0.6902 |
| mid_block.attentions.0.transformer_blocks.0.attn2 | 200 | 1460 | 0.6814 |
| mid_block.attentions.0.transformer_blocks.4.attn2 | 200 | 1460 | 0.6738 |
| up_blocks.0.attentions.0.transformer_blocks.0.attn2 | 100 | 1460 | 0.6686 |
| mid_block.attentions.0.transformer_blocks.4.attn2 | 100 | 1460 | 0.6682 |
| down_blocks.2.attentions.1.transformer_blocks.0.attn2 | 200 | 1460 | 0.6008 |
| up_blocks.1.attentions.0.transformer_blocks.0.attn2 | 200 | 1460 | 0.5611 |
| up_blocks.1.attentions.1.transformer_blocks.0.attn2 | 200 | 1460 | 0.5502 |
| up_blocks.0.attentions.2.transformer_blocks.0.attn2 | 200 | 1460 | 0.5456 |
| up_blocks.1.attentions.2.transformer_blocks.1.attn2 | 200 | 1460 | 0.5377 |
| down_blocks.1.attentions.0.transformer_blocks.1.attn2 | 200 | 1460 | 0.5327 |
| down_blocks.1.attentions.0.transformer_blocks.0.attn2 | 200 | 1460 | 0.5137 |
| mid_block.attentions.0.transformer_blocks.9.attn2 | 200 | 1460 | 0.5086 |
| down_blocks.1.attentions.1.transformer_blocks.0.attn2 | 200 | 1460 | 0.5002 |
| up_blocks.1.attentions.1.transformer_blocks.1.attn2 | 200 | 1460 | 0.4968 |
| down_blocks.1.attentions.1.transformer_blocks.1.attn2 | 200 | 1460 | 0.4923 |
| up_blocks.1.attentions.2.transformer_blocks.0.attn2 | 200 | 1460 | 0.4503 |
| up_blocks.1.attentions.0.transformer_blocks.1.attn2 | 200 | 1460 | 0.4432 |
