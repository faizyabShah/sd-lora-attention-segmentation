# Run 101 stage 4 (Flux gate): gain x gamma

dev = dev94[::2], 2 items; guided filter; class-macro mIoU at 0.55, mean of the columns. incumbent `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k4.g1` 0.7248; replaced only if ≥ +0.005, bootstrap LB > 0, no column down > 0.01. **Chosen `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k4.g1` 0.7248** (ungated `s0.5|tn|s0-18|jq.d0-18|tau0.8|none` 0.7173; chosen − ungated +0.0075, LB +0.0000).

| Arm | Score | − ref. [LB] | voc |
|---|---:|---:|---:|
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k4.g1` | 0.7248 | +0.0000 [+0.0000] | 0.7248 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k8.g0.5` | 0.7242 | -0.0007 [-0.0013] | 0.7242 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k2.g1` | 0.7216 | -0.0032 [-0.0064] | 0.7216 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k4.g0.5` | 0.7206 | -0.0043 [-0.0086] | 0.7206 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k2.g0.5` | 0.7187 | -0.0062 [-0.0123] | 0.7187 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|none` | 0.7173 | -0.0075 [-0.0150] | 0.7173 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k2.g2` | 0.7133 | -0.0115 [-0.0231] | 0.7133 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k8.g1` | 0.6879 | -0.0369 [-0.0738] | 0.6879 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k4.g2` | 0.5520 | -0.1729 [-0.3457] | 0.5520 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k8.g2` | 0.4306 | -0.2942 [-0.5884] | 0.4306 |
