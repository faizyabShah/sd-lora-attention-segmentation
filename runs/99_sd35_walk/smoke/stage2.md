# Run 99 stage 2 (SD 3.5 Medium): walk constants: alpha x re-seeding threshold (stage 1 graph)

dev94, 3 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 3). Rule: ≥ +0.005 over the incumbent, paired bootstrap lower bound > 0, no column down by more than 0.01.

Incumbent `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.9|rs0.55` 0.6104; best `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.95|rs0.65` 0.6740; **chosen `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.95|rs0.65` 0.6740**.

| Arm | Score | − inc. [LB] | voc | guard |
|---|---:|---:|---:|---|
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.95|rs0.65` | 0.6740 | +0.0637 [+0.0017] | 0.6740 | ok |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.9|rs0.65` | 0.6729 | +0.0625 [+0.0001] | 0.6729 | ok |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.8|rs0.65` | 0.6651 | +0.0547 [-0.0031] | 0.6651 | ok |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.95|rs0.55` | 0.6156 | +0.0052 [+0.0017] | 0.6156 | ok |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.9|rs0.55` | 0.6104 | +0.0000 [+0.0000] | 0.6104 | ok |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.8|rs0.55` | 0.6046 | -0.0058 [-0.0059] | 0.6046 | ok |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.8|rs0.45` | 0.5177 | -0.0927 [-0.1352] | 0.5177 | fails |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.9|rs0.45` | 0.5172 | -0.0931 [-0.1393] | 0.5172 | fails |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.95|rs0.45` | 0.5017 | -0.1087 [-0.1637] | 0.5017 | fails |
