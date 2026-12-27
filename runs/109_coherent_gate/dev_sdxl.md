# Run 109 dev (sdxl): object-coherent gate

dev94, 1460 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 425, coco 267, context 518, coco60d 250). Rule: an eligible gated arm replaces the incumbent if ≥ 0.005 better, bootstrap 95% lower bound > 0, and no column more than 0.01 below; then the threshold (≥ 0.005 over 0.55).

Incumbent `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1` 0.5340 (no gate 0.4740); chosen `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1` 0.5340; **incumbent kept**.

Threshold on the chosen arm: 0.45 0.5318, 0.475 0.5347, 0.5 0.5361, 0.525 0.5356, 0.55 0.5340, 0.575 0.5314, 0.6 0.5279, 0.625 0.5234, 0.65 0.5177 → **0.55**

| Arm | Score | − inc. [LB] | voc | coco | context | coco60d | eligible | guard |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1` (incumbent) | 0.5340 | +0.0000 [+0.0000] | 0.6883 | 0.5794 | 0.4064 | 0.4619 | yes | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smw1` | 0.5338 | -0.0002 [-0.0042] | 0.6888 | 0.5719 | 0.4061 | 0.4685 | yes | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smp16` | 0.5315 | -0.0025 [-0.0074] | 0.6832 | 0.5710 | 0.4038 | 0.4680 | yes | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k4|g1` | 0.5314 | -0.0026 [-0.0069] | 0.6888 | 0.5712 | 0.4004 | 0.4651 | yes | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smf0.25` | 0.5309 | -0.0031 [-0.0078] | 0.6772 | 0.5794 | 0.4070 | 0.4602 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smw3` | 0.5282 | -0.0058 [-0.0126] | 0.6810 | 0.5655 | 0.3932 | 0.4732 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smw3` | 0.5281 | -0.0059 [-0.0126] | 0.6761 | 0.5677 | 0.4093 | 0.4594 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smw3+f0.25` | 0.5278 | -0.0062 [-0.0125] | 0.6793 | 0.5661 | 0.3977 | 0.4683 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smf0.5` | 0.5265 | -0.0075 [-0.0127] | 0.6854 | 0.5650 | 0.3898 | 0.4656 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smf0.25` | 0.5260 | -0.0080 [-0.0142] | 0.6854 | 0.5639 | 0.3895 | 0.4653 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smw1` | 0.5230 | -0.0110 [-0.0189] | 0.6674 | 0.5653 | 0.4131 | 0.4461 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smp8` | 0.5228 | -0.0112 [-0.0189] | 0.6693 | 0.5632 | 0.3996 | 0.4592 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2` | 0.5209 | -0.0131 [-0.0225] | 0.6601 | 0.5665 | 0.4140 | 0.4431 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k4|g1|smw3` | 0.5199 | -0.0141 [-0.0223] | 0.6735 | 0.5602 | 0.3777 | 0.4683 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k4|g1|smp8` | 0.5189 | -0.0152 [-0.0235] | 0.6670 | 0.5605 | 0.3862 | 0.4618 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smp8+f0.25` | 0.5178 | -0.0162 [-0.0239] | 0.6549 | 0.5635 | 0.3928 | 0.4599 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smp16` | 0.5169 | -0.0171 [-0.0272] | 0.6504 | 0.5587 | 0.4023 | 0.4563 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smp8+f0.25` | 0.5124 | -0.0216 [-0.0305] | 0.6666 | 0.5522 | 0.3725 | 0.4584 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smw3+f0.25` | 0.5114 | -0.0226 [-0.0323] | 0.6620 | 0.5491 | 0.3680 | 0.4665 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smw10` | 0.5105 | -0.0236 [-0.0334] | 0.6538 | 0.5470 | 0.3694 | 0.4717 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smf0.5` | 0.5091 | -0.0249 [-0.0345] | 0.6608 | 0.5510 | 0.3657 | 0.4589 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smp8` | 0.5058 | -0.0282 [-0.0374] | 0.6364 | 0.5452 | 0.3915 | 0.4500 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smp4` | 0.5014 | -0.0326 [-0.0415] | 0.6431 | 0.5440 | 0.3731 | 0.4453 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smw10` | 0.4944 | -0.0396 [-0.0506] | 0.6382 | 0.5307 | 0.3475 | 0.4611 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smp4` | 0.4859 | -0.0481 [-0.0585] | 0.6057 | 0.5307 | 0.3754 | 0.4318 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | 0.4740 | -0.0600 [-0.0744] | 0.6197 | 0.5110 | 0.3208 | 0.4447 | no | — |
