# Run 105 stage 4 (Flux gate): gain x gamma

dev = dev94[::2], 2 items; guided filter; class-macro mIoU at 0.55, mean of the columns. incumbent `s0.5|tn|s0-18|jq.d0-18|tau0.8|d18.o.ctx.F.k4.g1` 0.8946; replaced only if ≥ +0.005, bootstrap LB > 0, no column down > 0.01. **Chosen `s0.5|tn|s0-18|jq.d0-18|tau0.8|d18.o.ctx.F.k4.g2` 0.9189** (ungated `s0.5|tn|s0-18|jq.d0-18|tau0.8|none` 0.7173; chosen − ungated +0.2016, LB +0.0168).

| Arm | Score | − ref. [LB] | voc |
|---|---:|---:|---:|
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d18.o.ctx.F.k4.g2` | 0.9189 | +0.0243 [+0.0046] | 0.9189 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d18.o.ctx.F.k2.g2` | 0.9057 | +0.0110 [+0.0037] | 0.9057 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d18.o.ctx.F.k8.g2` | 0.8969 | +0.0023 [-0.0355] | 0.8969 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d18.o.ctx.F.k4.g1` | 0.8946 | +0.0000 [+0.0000] | 0.8946 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d18.o.ctx.F.k2.g1` | 0.8613 | -0.0333 [-0.0619] | 0.8613 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d18.o.ctx.F.k4.g0.5` | 0.8609 | -0.0337 [-0.0628] | 0.8609 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d18.o.ctx.F.k8.g0.5` | 0.8378 | -0.0568 [-0.1070] | 0.8378 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d18.o.ctx.F.k8.g1` | 0.8344 | -0.0602 [-0.1608] | 0.8344 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d18.o.ctx.F.k2.g0.5` | 0.8027 | -0.0919 [-0.1771] | 0.8027 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|none` | 0.7173 | -0.1773 [-0.3423] | 0.7173 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|r103.q.walk.F.k4.g1` | 0.5036 | -0.3911 [-0.7786] | 0.5036 |
