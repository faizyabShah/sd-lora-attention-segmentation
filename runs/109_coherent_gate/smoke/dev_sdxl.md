# Run 109 dev (sdxl): object-coherent gate

dev94, 4 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 2, coco 1, context 1). Rule: an eligible gated arm replaces the incumbent if ≥ 0.005 better, bootstrap 95% lower bound > 0, and no column more than 0.01 below; then the threshold (≥ 0.005 over 0.55).

Incumbent `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1` 0.4540 (no gate 0.3890); chosen `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k4|g1|smw3` 0.4917; **adopted**.

Threshold on the chosen arm: 0.45 0.4876, 0.475 0.4891, 0.5 0.4903, 0.525 0.4911, 0.55 0.4917, 0.575 0.4924, 0.6 0.4936, 0.625 0.4952, 0.65 0.4970 → **0.65**

| Arm | Score | − inc. [LB] | voc | coco | context | eligible | guard |
|---|---:|---:|---:|---:|---:|---|---|
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k4|g1|smw3` | 0.4917 | +0.0377 [+0.0327] | 0.9815 | 0.2235 | 0.2701 | yes | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smp4` | 0.4822 | +0.0282 [+0.0167] | 0.9205 | 0.2735 | 0.2526 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smf0.25` | 0.4814 | +0.0274 [+0.0253] | 0.9738 | 0.2172 | 0.2531 | yes | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smp4` | 0.4744 | +0.0204 [+0.0157] | 0.9521 | 0.2834 | 0.1877 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smf0.5` | 0.4661 | +0.0121 [+0.0104] | 0.9725 | 0.2124 | 0.2134 | yes | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smp8` | 0.4652 | +0.0112 [+0.0033] | 0.9169 | 0.1973 | 0.2814 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smw3+f0.25` | 0.4578 | +0.0038 [-0.0011] | 0.9817 | 0.2236 | 0.1682 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smw3` | 0.4559 | +0.0019 [+0.0001] | 0.9694 | 0.2088 | 0.1896 | yes | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smw10` | 0.4558 | +0.0017 [-0.0039] | 0.9820 | 0.2240 | 0.1613 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1` (incumbent) | 0.4540 | +0.0000 [+0.0000] | 0.9673 | 0.2131 | 0.1816 | yes | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smw1` | 0.4530 | -0.0011 [-0.0026] | 0.9716 | 0.2150 | 0.1722 | yes | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smp16` | 0.4509 | -0.0032 [-0.0038] | 0.9650 | 0.2124 | 0.1751 | yes | ok |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smw3+f0.25` | 0.4502 | -0.0038 [-0.0071] | 0.9754 | 0.2125 | 0.1627 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smw3` | 0.4480 | -0.0060 [-0.0097] | 0.9772 | 0.2174 | 0.1493 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smf0.25` | 0.4459 | -0.0081 [-0.0124] | 0.9540 | 0.2090 | 0.1747 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smw1` | 0.4446 | -0.0095 [-0.0157] | 0.9468 | 0.2078 | 0.1791 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k4|g1` | 0.4443 | -0.0097 [-0.0115] | 0.9725 | 0.2147 | 0.1457 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smp8` | 0.4422 | -0.0118 [-0.0182] | 0.9462 | 0.2114 | 0.1690 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smp8+f0.25` | 0.4412 | -0.0128 [-0.0205] | 0.9412 | 0.2065 | 0.1759 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2` | 0.4408 | -0.0132 [-0.0240] | 0.9343 | 0.2076 | 0.1805 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g2|smp16` | 0.4381 | -0.0159 [-0.0285] | 0.9267 | 0.2042 | 0.1835 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k4|g1|smp8` | 0.4318 | -0.0222 [-0.0237] | 0.9709 | 0.2133 | 0.1113 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smp8+f0.25` | 0.4294 | -0.0246 [-0.0270] | 0.9737 | 0.2138 | 0.1006 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smw10` | 0.4078 | -0.0462 [-0.0512] | 0.9818 | 0.2290 | 0.0127 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8|T5|seed|k8|g1|smf0.5` | 0.4049 | -0.0491 [-0.0539] | 0.9818 | 0.2229 | 0.0100 | yes | fails |
| `px1024|we|both|ns1|goca|T5|all|gt200|tau0.8|a0.8` | 0.3890 | -0.0650 [-0.0782] | 0.9553 | 0.2118 | 0.0000 | no | — |
