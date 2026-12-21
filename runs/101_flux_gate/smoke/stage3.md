# Run 101 stage 3 (Flux gate): gate blocks x feature x filter (gain 4, gamma 1)

dev = dev94[::2], 2 items; guided filter; class-macro mIoU at 0.55, mean of the columns. stage 3 takes the best gated arm (NEGATE needs a gate); its gain over the ungated arm is reported, not required. **Chosen `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k4.g1` 0.7248** (ungated `s0.5|tn|s0-18|jq.d0-18|tau0.8|none` 0.7173; chosen − ungated +0.0075, LB +0.0000).

| Arm | Score | − ref. [LB] | voc |
|---|---:|---:|---:|
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.F.k4.g1` | 0.7248 | +0.0075 [+0.0000] | 0.7248 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.head.F.k4.g1` | 0.7248 | +0.0074 [+0.0000] | 0.7248 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.raw.F.k4.g1` | 0.7243 | +0.0070 [+0.0000] | 0.7243 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.head.F.k4.g1` | 0.7240 | +0.0066 [+0.0000] | 0.7240 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|all.raw.F.k4.g1` | 0.7229 | +0.0055 [+0.0000] | 0.7229 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|all.head.F.k4.g1` | 0.7228 | +0.0055 [+0.0000] | 0.7228 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.raw.N.k4.g1` | 0.7228 | +0.0055 [+0.0000] | 0.7228 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.raw.N.k4.g1` | 0.7228 | +0.0055 [+0.0000] | 0.7228 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|d.head.N.k4.g1` | 0.7228 | +0.0054 [+0.0000] | 0.7228 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dA.head.N.k4.g1` | 0.7227 | +0.0053 [+0.0000] | 0.7227 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dB.head.F.k4.g1` | 0.7226 | +0.0053 [+0.0000] | 0.7226 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dB.head.N.k4.g1` | 0.7226 | +0.0053 [+0.0000] | 0.7226 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dB.raw.F.k4.g1` | 0.7226 | +0.0053 [+0.0000] | 0.7226 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|dB.raw.N.k4.g1` | 0.7226 | +0.0053 [+0.0000] | 0.7226 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|all.raw.N.k4.g1` | 0.7226 | +0.0053 [+0.0000] | 0.7226 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|all.head.N.k4.g1` | 0.7226 | +0.0052 [+0.0000] | 0.7226 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|none` | 0.7173 | +0.0000 [+0.0000] | 0.7173 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|s.head.F.k4.g1` | 0.5910 | -0.1263 [-0.2527] | 0.5910 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|s.head.N.k4.g1` | 0.5910 | -0.1263 [-0.2527] | 0.5910 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|s.raw.F.k4.g1` | 0.5857 | -0.1316 [-0.2633] | 0.5857 |
| `s0.5|tn|s0-18|jq.d0-18|tau0.8|s.raw.N.k4.g1` | 0.5857 | -0.1316 [-0.2633] | 0.5857 |
