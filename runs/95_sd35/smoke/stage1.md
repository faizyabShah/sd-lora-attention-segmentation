# Run 95 stage 1 (SD 3.5 Medium): resolution, noise level, seed (no gate; walk g12-23, tau 0.6, alpha 0.9)

dev94, 4 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 4).

Reference `r512|s0.4|jx-t5|b8-15|g12-23|tau0.6|a0.9|none` 0.8803; chosen `r512|s0.4|jx-t5|b8-15|g12-23|tau0.6|a0.9|none` 0.8803.

| Arm | Score | − ref. [LB] | voc | eligible | guard |
|---|---:|---:|---:|---|---|
| `r512|s0.4|jx-t5|b8-15|g12-23|tau0.6|a0.9|none` | 0.8803 | +0.0000 [+nan] | 0.8803 | yes | ok |
| `r512|s0.4|jx-both|b8-15|g12-23|tau0.6|a0.9|none` | 0.8743 | -0.0060 [+nan] | 0.8743 | yes | ok |
| `r512|s0.4|tx-t5|b8-15|g12-23|tau0.6|a0.9|none` | 0.8727 | -0.0076 [+nan] | 0.8727 | yes | ok |
| `r512|s0.4|tx-both|b8-15|g12-23|tau0.6|a0.9|none` | 0.8724 | -0.0079 [+nan] | 0.8724 | yes | ok |
| `r512|s0.4|jx-t5|b8-23|g12-23|tau0.6|a0.9|none` | 0.8701 | -0.0102 [+nan] | 0.8701 | yes | ok |
| `r512|s0.25|tx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.8645 | -0.0158 [+nan] | 0.8645 | yes | ok |
| `r512|s0.4|tx-t5|b8-23|g12-23|tau0.6|a0.9|none` | 0.8632 | -0.0171 [+nan] | 0.8632 | yes | ok |
| `r512|s0.25|jx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.8593 | -0.0210 [+nan] | 0.8593 | yes | ok |
| `r512|s0.25|jx-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.8584 | -0.0219 [+nan] | 0.8584 | yes | ok |
| `r512|s0.25|tx-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.8558 | -0.0245 [+nan] | 0.8558 | yes | ok |
| `r512|s0.4|jx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.8404 | -0.0399 [+nan] | 0.8404 | yes | ok |
| `r512|s0.4|jx-both|b8-23|g12-23|tau0.6|a0.9|none` | 0.8367 | -0.0436 [+nan] | 0.8367 | yes | ok |
| `r512|s0.4|tx-both|b8-23|g12-23|tau0.6|a0.9|none` | 0.8307 | -0.0496 [+nan] | 0.8307 | yes | ok |
| `r512|s0.6|jx-t5|b8-15|g12-23|tau0.6|a0.9|none` | 0.8247 | -0.0556 [+nan] | 0.8247 | yes | ok |
| `r512|s0.6|jx-both|b8-15|g12-23|tau0.6|a0.9|none` | 0.8243 | -0.0560 [+nan] | 0.8243 | yes | ok |
| `r512|s0.4|tx-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.8222 | -0.0581 [+nan] | 0.8222 | yes | ok |
| `r512|s0.6|jx-t5|b8-23|g12-23|tau0.6|a0.9|none` | 0.8184 | -0.0619 [+nan] | 0.8184 | yes | ok |
| `r512|s0.6|jx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.8116 | -0.0687 [+nan] | 0.8116 | yes | ok |
| `r512|s0.6|tx-both|b8-15|g12-23|tau0.6|a0.9|none` | 0.8087 | -0.0716 [+nan] | 0.8087 | yes | ok |
| `r512|s0.4|tx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.8074 | -0.0729 [+nan] | 0.8074 | yes | ok |
| `r512|s0.6|tx-t5|b8-15|g12-23|tau0.6|a0.9|none` | 0.8052 | -0.0751 [+nan] | 0.8052 | yes | ok |
| `r512|s0.4|jx-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.8017 | -0.0786 [+nan] | 0.8017 | yes | ok |
| `r512|s0.6|jx-t5|b16-23|g12-23|tau0.6|a0.9|none` | 0.8001 | -0.0802 [+nan] | 0.8001 | yes | ok |
| `r512|s0.6|tx-t5|b8-23|g12-23|tau0.6|a0.9|none` | 0.7957 | -0.0846 [+nan] | 0.7957 | yes | ok |
| `r512|s0.6|jx-both|b8-23|g12-23|tau0.6|a0.9|none` | 0.7928 | -0.0875 [+nan] | 0.7928 | yes | ok |
| `r512|s0.6|tx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.7839 | -0.0964 [+nan] | 0.7839 | yes | ok |
| `r512|s0.1|tx-t5|b8-15|g12-23|tau0.6|a0.9|none` | 0.7791 | -0.1012 [+nan] | 0.7791 | yes | ok |
| `r512|s0.6|tx-t5|b16-23|g12-23|tau0.6|a0.9|none` | 0.7728 | -0.1075 [+nan] | 0.7728 | yes | ok |
| `r512|s0.6|tx-both|b8-23|g12-23|tau0.6|a0.9|none` | 0.7678 | -0.1125 [+nan] | 0.7678 | yes | ok |
| `r512|s0.1|jx-t5|b8-15|g12-23|tau0.6|a0.9|none` | 0.7640 | -0.1163 [+nan] | 0.7640 | yes | ok |
| `r512|s0.6|jx-both|b16-23|g12-23|tau0.6|a0.9|none` | 0.7637 | -0.1166 [+nan] | 0.7637 | yes | ok |
| `r512|s0.6|jx-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.7635 | -0.1168 [+nan] | 0.7635 | yes | ok |
| `r512|s0.25|tx-t5|b8-15|g12-23|tau0.6|a0.9|none` | 0.7505 | -0.1298 [+nan] | 0.7505 | yes | ok |
| `r512|s0.4|tx-t5|b16-23|g12-23|tau0.6|a0.9|none` | 0.7476 | -0.1327 [+nan] | 0.7476 | yes | ok |
| `r512|s0.25|jx-t5|b8-15|g12-23|tau0.6|a0.9|none` | 0.7473 | -0.1330 [+nan] | 0.7473 | yes | ok |
| `r512|s0.25|tx-both|b8-15|g12-23|tau0.6|a0.9|none` | 0.7455 | -0.1348 [+nan] | 0.7455 | yes | ok |
| `r512|s0.1|jx-both|b8-15|g12-23|tau0.6|a0.9|none` | 0.7410 | -0.1393 [+nan] | 0.7410 | yes | ok |
| `r512|s0.6|tx-both|b16-23|g12-23|tau0.6|a0.9|none` | 0.7407 | -0.1396 [+nan] | 0.7407 | yes | ok |
| `r512|s0.4|jx-t5|b16-23|g12-23|tau0.6|a0.9|none` | 0.7398 | -0.1405 [+nan] | 0.7398 | yes | ok |
| `r512|s0.6|tx-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.7351 | -0.1452 [+nan] | 0.7351 | yes | ok |
| `r512|s0.25|tx-both|b8-23|g12-23|tau0.6|a0.9|none` | 0.7296 | -0.1507 [+nan] | 0.7296 | yes | ok |
| `r512|s0.25|tx-t5|b8-23|g12-23|tau0.6|a0.9|none` | 0.7291 | -0.1512 [+nan] | 0.7291 | yes | ok |
| `r512|s0.25|jx-both|b8-15|g12-23|tau0.6|a0.9|none` | 0.7285 | -0.1518 [+nan] | 0.7285 | yes | ok |
| `r512|s0.1|tx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.7261 | -0.1542 [+nan] | 0.7261 | yes | ok |
| `r1024|s0.4|tx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.7259 | -0.1544 [+nan] | 0.7259 | yes | ok |
| `r1024|s0.4|tx-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.7187 | -0.1616 [+nan] | 0.7187 | yes | ok |
| `r512|s0.1|tx-both|b8-15|g12-23|tau0.6|a0.9|none` | 0.7164 | -0.1639 [+nan] | 0.7164 | yes | ok |
| `r512|s0.25|jx-t5|b8-23|g12-23|tau0.6|a0.9|none` | 0.7159 | -0.1643 [+nan] | 0.7159 | yes | ok |
| `r1024|s0.4|jx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.7140 | -0.1663 [+nan] | 0.7140 | yes | ok |
| `r512|s0.1|tx-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.7085 | -0.1718 [+nan] | 0.7085 | yes | ok |
| `r512|s0.1|jx-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.7072 | -0.1731 [+nan] | 0.7072 | yes | ok |
| `r1024|s0.4|jx-both|b0-23|g12-23|tau0.6|a0.9|none` | 0.7069 | -0.1734 [+nan] | 0.7069 | yes | ok |
| `r512|s0.1|jx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.7050 | -0.1753 [+nan] | 0.7050 | yes | ok |
| `r1024|s0.4|tx-t5|b8-15|g12-23|tau0.6|a0.9|none` | 0.7024 | -0.1779 [+nan] | 0.7024 | yes | ok |
| `r512|s0.1|jx-t5|b8-23|g12-23|tau0.6|a0.9|none` | 0.6995 | -0.1808 [+nan] | 0.6995 | yes | ok |
| `r1024|s0.4|cs-t5|b8-15|g12-23|tau0.6|a0.9|none` | 0.6986 | -0.1817 [+nan] | 0.6986 | yes | ok |
| `r1024|s0.25|tx-clip|b0-7|g12-23|tau0.6|a0.9|none` | 0.6968 | -0.1835 [+nan] | 0.6968 | yes | ok |
| `r1024|s0.4|tx-both|b8-15|g12-23|tau0.6|a0.9|none` | 0.6941 | -0.1862 [+nan] | 0.6941 | yes | ok |
| `r1024|s0.25|tx-t5|b0-23|g12-23|tau0.6|a0.9|none` | 0.6933 | -0.1870 [+nan] | 0.6933 | yes | ok |
| `r512|s0.4|jx-clip|b0-7|g12-23|tau0.6|a0.9|none` | 0.6923 | -0.1880 [+nan] | 0.6923 | yes | ok |

Best arm per res: 512: 0.8803; 1024: 0.7259

Best arm per sigma: 0.1: 0.7791; 0.25: 0.8645; 0.4: 0.8803; 0.6: 0.8247

Best arm per typ: jx: 0.8803; tx: 0.8727; cs: 0.6986

Best arm per tok: clip: 0.6968; t5: 0.8803; both: 0.8743

Best arm per sb: b0-7: 0.6968; b8-15: 0.8803; b16-23: 0.8001; b0-23: 0.8645; b8-23: 0.8701
