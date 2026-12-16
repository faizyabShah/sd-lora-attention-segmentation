# Run 96 stage 1 (SD 3.5 Medium): resolution, noise level, seed (blocks 8 / 9 / 10 / 8-10 / all; sink-free token variants; no gate; walk g12-23, tau 0.6, alpha 0.9)

dev94, 4 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 4).

Reference `r512|s0.4|jx-t5|b9|g12-23|tau0.6|a0.9|none` 0.8927; chosen `r512|s0.4|jx-t5|b9|g12-23|tau0.6|a0.9|none` 0.8927.

| Arm | Score | − ref. [LB] | voc | eligible | guard |
|---|---:|---:|---:|---|---|
| `r512|s0.4|jx-t5|b9|g12-23|tau0.6|a0.9|none` | 0.8927 | +0.0000 [+nan] | 0.8927 | yes | ok |
| `r512|s0.4|jn-both|b9|g12-23|tau0.6|a0.9|none` | 0.8912 | -0.0016 [+nan] | 0.8912 | yes | ok |
| `r1024|s0.25|tn-t5|b9|g12-23|tau0.6|a0.9|none` | 0.8908 | -0.0019 [+nan] | 0.8908 | yes | ok |
| `r1024|s0.4|tn-t5|b9|g12-23|tau0.6|a0.9|none` | 0.8895 | -0.0033 [+nan] | 0.8895 | yes | ok |
| `r1024|s0.4|tn-both|b8|g12-23|tau0.6|a0.9|none` | 0.8873 | -0.0054 [+nan] | 0.8873 | yes | ok |
| `r512|s0.4|jx-both|b9|g12-23|tau0.6|a0.9|none` | 0.8855 | -0.0073 [+nan] | 0.8855 | yes | ok |
| `r512|s0.4|tx-both|b9|g12-23|tau0.6|a0.9|none` | 0.8854 | -0.0073 [+nan] | 0.8854 | yes | ok |
| `r512|s0.25|jn-t5|b8-10|g12-23|tau0.6|a0.9|none` | 0.8848 | -0.0079 [+nan] | 0.8848 | yes | ok |
| `r512|s0.4|jn-both|b8-10|g12-23|tau0.6|a0.9|none` | 0.8847 | -0.0080 [+nan] | 0.8847 | yes | ok |
| `r512|s0.4|jn-t5|b8-10|g12-23|tau0.6|a0.9|none` | 0.8844 | -0.0083 [+nan] | 0.8844 | yes | ok |
| `r512|s0.25|jn-both|b8-10|g12-23|tau0.6|a0.9|none` | 0.8818 | -0.0109 [+nan] | 0.8818 | yes | ok |
| `r512|s0.4|tx-t5|b9|g12-23|tau0.6|a0.9|none` | 0.8814 | -0.0113 [+nan] | 0.8814 | yes | ok |
| `r512|s0.4|jx-t5|b8-10|g12-23|tau0.6|a0.9|none` | 0.8798 | -0.0129 [+nan] | 0.8798 | yes | ok |
| `r512|s0.25|tx-t5|b9|g12-23|tau0.6|a0.9|none` | 0.8791 | -0.0136 [+nan] | 0.8791 | yes | ok |
| `r512|s0.4|jx-both|b11|g12-23|tau0.6|a0.9|none` | 0.8790 | -0.0138 [+nan] | 0.8790 | no | — |
| `r512|s0.4|jx-t5|b8|g12-23|tau0.6|a0.9|none` | 0.8776 | -0.0152 [+nan] | 0.8776 | yes | ok |
| `r512|s0.25|jx-t5|b8|g12-23|tau0.6|a0.9|none` | 0.8771 | -0.0156 [+nan] | 0.8771 | yes | ok |
| `r512|s0.25|jn-t5|b8|g12-23|tau0.6|a0.9|none` | 0.8771 | -0.0156 [+nan] | 0.8771 | yes | ok |
| `r512|s0.4|tx-both|b8-10|g12-23|tau0.6|a0.9|none` | 0.8768 | -0.0159 [+nan] | 0.8768 | yes | ok |
| `r1024|s0.4|tn-both|b9|g12-23|tau0.6|a0.9|none` | 0.8767 | -0.0160 [+nan] | 0.8767 | yes | ok |
| `r512|s0.4|jx-both|b8-10|g12-23|tau0.6|a0.9|none` | 0.8765 | -0.0162 [+nan] | 0.8765 | yes | ok |
| `r512|s0.4|tx-both|b13|g12-23|tau0.6|a0.9|none` | 0.8751 | -0.0177 [+nan] | 0.8751 | no | — |
| `r512|s0.25|jn-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.8750 | -0.0177 [+nan] | 0.8750 | yes | ok |
| `r512|s0.4|jn-t5|b8|g12-23|tau0.6|a0.9|none` | 0.8748 | -0.0180 [+nan] | 0.8748 | yes | ok |
| `r1024|s0.4|tn-t5|b8-10|g12-23|tau0.6|a0.9|none` | 0.8746 | -0.0181 [+nan] | 0.8746 | yes | ok |
| `r512|s0.4|tx-both|b11|g12-23|tau0.6|a0.9|none` | 0.8738 | -0.0189 [+nan] | 0.8738 | no | — |
| `r1024|s0.4|tn-both|b8-10|g12-23|tau0.6|a0.9|none` | 0.8738 | -0.0189 [+nan] | 0.8738 | yes | ok |
| `r512|s0.25|tn-both|b10|g12-23|tau0.6|a0.9|none` | 0.8736 | -0.0191 [+nan] | 0.8736 | yes | ok |
| `r512|s0.4|tx-t5|b8-10|g12-23|tau0.6|a0.9|none` | 0.8734 | -0.0194 [+nan] | 0.8734 | yes | ok |
| `r512|s0.4|jx-both|b13|g12-23|tau0.6|a0.9|none` | 0.8734 | -0.0194 [+nan] | 0.8734 | no | — |
| `r512|s0.4|jn-both|b8|g12-23|tau0.6|a0.9|none` | 0.8728 | -0.0199 [+nan] | 0.8728 | yes | ok |
| `r512|s0.25|jx-t5|b8-10|g12-23|tau0.6|a0.9|none` | 0.8725 | -0.0202 [+nan] | 0.8725 | yes | ok |
| `r512|s0.25|jn-both|b8|g12-23|tau0.6|a0.9|none` | 0.8723 | -0.0204 [+nan] | 0.8723 | yes | ok |
| `r512|s0.4|jn-t5|b10|g12-23|tau0.6|a0.9|none` | 0.8722 | -0.0205 [+nan] | 0.8722 | yes | ok |
| `r512|s0.25|tn-both|b9|g12-23|tau0.6|a0.9|none` | 0.8721 | -0.0206 [+nan] | 0.8721 | yes | ok |
| `r512|s0.25|jn-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.8715 | -0.0213 [+nan] | 0.8715 | yes | ok |
| `r512|s0.4|jx-both|b7|g12-23|tau0.6|a0.9|none` | 0.8706 | -0.0222 [+nan] | 0.8706 | no | — |
| `r512|s0.25|jn-both|b9|g12-23|tau0.6|a0.9|none` | 0.8702 | -0.0225 [+nan] | 0.8702 | yes | ok |
| `r1024|s0.4|tn-t5|b8|g12-23|tau0.6|a0.9|none` | 0.8701 | -0.0226 [+nan] | 0.8701 | yes | ok |
| `r512|s0.4|jx-t5|b10|g12-23|tau0.6|a0.9|none` | 0.8700 | -0.0227 [+nan] | 0.8700 | yes | ok |
| `r512|s0.4|tx-t5|b10|g12-23|tau0.6|a0.9|none` | 0.8697 | -0.0230 [+nan] | 0.8697 | yes | ok |
| `r512|s0.4|jx-both|b8|g12-23|tau0.6|a0.9|none` | 0.8697 | -0.0231 [+nan] | 0.8697 | yes | ok |
| `r512|s0.4|tn-both|b9|g12-23|tau0.6|a0.9|none` | 0.8686 | -0.0242 [+nan] | 0.8686 | yes | ok |
| `r512|s0.4|tn-both|b10|g12-23|tau0.6|a0.9|none` | 0.8678 | -0.0249 [+nan] | 0.8678 | yes | ok |
| `r512|s0.25|tn-both|b8-10|g12-23|tau0.6|a0.9|none` | 0.8674 | -0.0253 [+nan] | 0.8674 | yes | ok |
| `r512|s0.4|jn-t5|b9|g12-23|tau0.6|a0.9|none` | 0.8666 | -0.0261 [+nan] | 0.8666 | yes | ok |
| `r512|s0.25|tx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.8647 | -0.0280 [+nan] | 0.8647 | yes | ok |
| `r1024|s0.4|tn-t5|b10|g12-23|tau0.6|a0.9|none` | 0.8643 | -0.0284 [+nan] | 0.8643 | yes | ok |
| `r512|s0.25|tx-both|b9|g12-23|tau0.6|a0.9|none` | 0.8626 | -0.0301 [+nan] | 0.8626 | yes | ok |
| `r512|s0.4|tx-both|b10|g12-23|tau0.6|a0.9|none` | 0.8620 | -0.0308 [+nan] | 0.8620 | yes | ok |
| `r512|s0.25|tx-t5|b8-10|g12-23|tau0.6|a0.9|none` | 0.8619 | -0.0308 [+nan] | 0.8619 | yes | ok |
| `r512|s0.4|jn-both|b10|g12-23|tau0.6|a0.9|none` | 0.8619 | -0.0309 [+nan] | 0.8619 | yes | ok |
| `r512|s0.4|tx-both|b12|g12-23|tau0.6|a0.9|none` | 0.8602 | -0.0325 [+nan] | 0.8602 | no | — |
| `r512|s0.25|jx-t5|b9|g12-23|tau0.6|a0.9|none` | 0.8602 | -0.0326 [+nan] | 0.8602 | yes | ok |
| `r512|s0.25|jx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.8597 | -0.0330 [+nan] | 0.8597 | yes | ok |
| `r512|s0.4|tn-both|b8-10|g12-23|tau0.6|a0.9|none` | 0.8592 | -0.0335 [+nan] | 0.8592 | yes | ok |
| `r512|s0.25|jx-both|b8-10|g12-23|tau0.6|a0.9|none` | 0.8584 | -0.0343 [+nan] | 0.8584 | yes | ok |
| `r512|s0.4|jx-both|b10|g12-23|tau0.6|a0.9|none` | 0.8578 | -0.0350 [+nan] | 0.8578 | yes | ok |
| `r512|s0.25|jx-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.8574 | -0.0354 [+nan] | 0.8574 | yes | ok |
| `r512|s0.25|jn-t5|b9|g12-23|tau0.6|a0.9|none` | 0.8555 | -0.0373 [+nan] | 0.8555 | yes | ok |

Best arm per res: 512: 0.8927; 1024: 0.8908

Best arm per sigma: 0.1: 0.8535; 0.25: 0.8908; 0.4: 0.8927; 0.6: 0.8298

Best arm per typ: jx: 0.8927; tx: 0.8854; jn: 0.8912; tn: 0.8908; cs: 0.6981

Best arm per tok: clip: 0.7018; t5: 0.8927; both: 0.8912

Best arm per sb: b0: 0.0907; b1: 0.0906; b2: 0.5985; b3: 0.5480; b4: 0.6691; b5: 0.6992; b6: 0.7311; b7: 0.8706; b8: 0.8873; b9: 0.8927; b10: 0.8736; b11: 0.8790; b12: 0.8602; b13: 0.8751; b14: 0.8024; b15: 0.7138; b16: 0.7106; b17: 0.7673; b18: 0.6591; b19: 0.6993; b20: 0.6884; b21: 0.6517; b22: 0.6082; b23: 0.6650; b8-10: 0.8848; b0-23: 0.8750
