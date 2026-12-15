# Run 93 stage 5 (sd21): walk graph, temperature, decay

dev93, 649 of 649 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 126, coco 151, context 225, coco60d 147). Rule: best gated arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Incumbent `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.6021; best allowed `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` 0.6021; **incumbent kept**. Best without the guard: `t200|r16|S8-16|p5q1F|g1|tau0.8|a0.8|head` 0.6054.

Best − incumbent +0.0000 [+0.0000, +0.0000] (descriptive)

| Arm | Score | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---|
| `t200|r16|S8-16|p5q1F|g1|tau0.8|a0.8|head` | 0.6054 | 0.7643 | 0.6168 | 0.5088 | 0.5316 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau1|a0.8|head` | 0.6045 | 0.7668 | 0.6170 | 0.5106 | 0.5236 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head` (incumbent) | 0.6021 | 0.7575 | 0.6035 | 0.5037 | 0.5437 | ok |
| `t200|r16|S8-16|p5q1F|g1|tau1|a0.8|head|up3up2` | 0.5980 | 0.7676 | 0.6174 | 0.4965 | 0.5103 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.5|a0.9|head` | 0.5961 | 0.7519 | 0.5947 | 0.4962 | 0.5415 | ok |
| `t200|r16|S8-16|p5q1F|g1|tau0.8|a0.9|head` | 0.5959 | 0.7653 | 0.6050 | 0.5017 | 0.5116 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.5|a0.95|head` | 0.5954 | 0.7462 | 0.5960 | 0.5020 | 0.5375 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.8|head` | 0.5946 | 0.7502 | 0.5963 | 0.4999 | 0.5321 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.8|a0.8|head|up3up2` | 0.5941 | 0.7624 | 0.6112 | 0.4877 | 0.5149 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.4|a0.95|head` | 0.5924 | 0.7464 | 0.5881 | 0.4899 | 0.5454 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau1|a0.9|head|up3up2` | 0.5923 | 0.7661 | 0.6066 | 0.5000 | 0.4966 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.8|a0.9|head|up3up2` | 0.5920 | 0.7651 | 0.6045 | 0.4903 | 0.5081 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.95|head` | 0.5911 | 0.7519 | 0.5926 | 0.4993 | 0.5206 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.8|head|up3up2` | 0.5910 | 0.7494 | 0.6103 | 0.4854 | 0.5190 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau1|a0.9|head` | 0.5903 | 0.7668 | 0.5958 | 0.5028 | 0.4960 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau1|a0.8|head|up2` | 0.5902 | 0.7584 | 0.6107 | 0.4881 | 0.5038 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.9|head|up3up2` | 0.5895 | 0.7535 | 0.6035 | 0.4826 | 0.5183 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.4|a0.9|head` | 0.5890 | 0.7429 | 0.5904 | 0.4856 | 0.5370 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.8|a0.8|head|up2` | 0.5890 | 0.7534 | 0.6076 | 0.4808 | 0.5141 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.8|a0.95|head|up3up2` | 0.5889 | 0.7675 | 0.6031 | 0.4902 | 0.4949 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.5|a0.8|head` | 0.5880 | 0.7433 | 0.5883 | 0.4927 | 0.5275 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.8|a0.9|head|up2` | 0.5876 | 0.7538 | 0.6106 | 0.4811 | 0.5050 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau1|a0.95|head|up3up2` | 0.5865 | 0.7664 | 0.5998 | 0.4955 | 0.4842 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.8|a0.95|head` | 0.5861 | 0.7618 | 0.5893 | 0.4969 | 0.4964 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.5|a0.8|head|all64` | 0.5844 | 0.7400 | 0.5757 | 0.4944 | 0.5273 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.8|head|all64` | 0.5839 | 0.7413 | 0.5738 | 0.4993 | 0.5210 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.8|a0.8|head|all64` | 0.5835 | 0.7359 | 0.5791 | 0.5063 | 0.5128 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.6|a0.95|head|up3up2` | 0.5833 | 0.7465 | 0.5951 | 0.4796 | 0.5118 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau0.8|a0.95|head|up2` | 0.5826 | 0.7533 | 0.6061 | 0.4770 | 0.4939 | fails |
| `t200|r16|S8-16|p5q1F|g1|tau1|a0.9|head|up2` | 0.5824 | 0.7543 | 0.6003 | 0.4837 | 0.4913 | fails |
| `t200|r16|none|tau0.6|a0.9` | 0.5491 | 0.7275 | 0.5461 | 0.4465 | 0.4761 | fails |
| `t200|r16|none|tau0.6|a0.9|up3up2` | 0.5460 | 0.7158 | 0.5706 | 0.4265 | 0.4711 | fails |
| `t200|r16|none|tau0.6|a0.9|up2` | 0.5306 | 0.6976 | 0.5702 | 0.4008 | 0.4538 | fails |
| `t200|r16|none|tau0.6|a0.9|all64` | 0.5263 | 0.7140 | 0.5065 | 0.4278 | 0.4569 | fails |
