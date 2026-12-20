# Run 99 stage 2 (SD 3.5 Medium): walk constants: alpha x re-seeding threshold (stage 1 graph)

dev94, 1460 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 425, coco 267, context 518, coco60d 250). Rule: ≥ +0.005 over the incumbent, paired bootstrap lower bound > 0, no column down by more than 0.01.

Incumbent `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.9|rs0.55` 0.4235; best `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.95|rs0.65` 0.4258; **chosen `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.9|rs0.55` 0.4235**.

| Arm | Score | − inc. [LB] | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---:|---|
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.95|rs0.65` | 0.4258 | +0.0023 [-0.0049] | 0.5693 | 0.4859 | 0.3297 | 0.3184 | fails |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.9|rs0.65` | 0.4249 | +0.0014 [-0.0063] | 0.5621 | 0.4854 | 0.3287 | 0.3233 | fails |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.9|rs0.55` | 0.4235 | +0.0000 [+0.0000] | 0.5846 | 0.4752 | 0.3271 | 0.3071 | ok |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.95|rs0.55` | 0.4226 | -0.0009 [-0.0058] | 0.5887 | 0.4708 | 0.3250 | 0.3058 | ok |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.8|rs0.55` | 0.4222 | -0.0013 [-0.0042] | 0.5786 | 0.4794 | 0.3266 | 0.3044 | ok |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.8|rs0.65` | 0.4187 | -0.0048 [-0.0127] | 0.5511 | 0.4739 | 0.3274 | 0.3222 | fails |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.9|rs0.45` | 0.4104 | -0.0131 [-0.0233] | 0.5665 | 0.4677 | 0.3221 | 0.2851 | fails |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.95|rs0.45` | 0.4077 | -0.0158 [-0.0260] | 0.5622 | 0.4686 | 0.3150 | 0.2850 | fails |
| `s0.4|ao.k0-clip|b7-11|of.b7-11|gr1024|tau0.4|a0.8|rs0.45` | 0.4059 | -0.0176 [-0.0277] | 0.5627 | 0.4565 | 0.3240 | 0.2804 | fails |
