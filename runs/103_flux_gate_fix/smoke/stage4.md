# Run 103 stage 4 (Flux gate): gain x gamma

dev = dev94[::2], 2 items; guided filter; class-macro mIoU at 0.55, mean of the columns. incumbent `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.o.seed.N.k4.g1` 0.7198; replaced only if ≥ +0.005, bootstrap LB > 0, no column down > 0.01. **Chosen `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.o.seed.N.k4.g1` 0.7198** (ungated `s0.5|tn|s0-18|jq.d0-18|tau0.8|none` 0.7173; chosen − ungated +0.0024, LB +0.0000).

| Arm | Score | − ref. [LB] | voc |
|---|---:|---:|---:|
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.o.seed.N.k8.g1` | 0.7230 | +0.0033 [+0.0000] | 0.7230 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.o.seed.N.k2.g2` | 0.7205 | +0.0008 [+0.0000] | 0.7205 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.o.seed.N.k4.g1` | 0.7198 | +0.0000 [+0.0000] | 0.7198 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.o.seed.N.k8.g0.5` | 0.7195 | -0.0003 [-0.0005] | 0.7195 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.o.seed.N.k4.g2` | 0.7184 | -0.0013 [-0.0027] | 0.7184 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.o.seed.N.k4.g0.5` | 0.7178 | -0.0019 [-0.0039] | 0.7178 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.o.seed.N.k2.g0.5` | 0.7176 | -0.0022 [-0.0043] | 0.7176 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|none` | 0.7173 | -0.0024 [-0.0048] | 0.7173 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.o.seed.N.k2.g1` | 0.7169 | -0.0029 [-0.0057] | 0.7169 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|r101.raw.N.k8.g0.5` | 0.6824 | -0.0373 [-0.0693] | 0.6824 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.o.seed.N.k8.g2` | 0.4816 | -0.2381 [-0.4762] | 0.4816 |
