# Run 92: SD 2.1 settings searched on SD 2.1, evaluated on every benchmark (`PLAN.md`)

Class-macro mIoU, guided filter; read-out threshold 0.55 for old settings, the selected one for new (SD 2.1 0.625, SD 1.5 0.55). Photo / image bootstrap (200). New settings:
- sd21: `t50|r8-16-64|S16|p10q2F|g2|tau1|a0.8`
- sd15: `t100|r8-16-32|S16|p2.5q2N|g1|tau0.8|a0.95`

| | PASCAL VOC (3) | PASCAL Context (3) | VOC-Sim (3) |
|---|---:|---:|---:|
| SD 2.1, old (run 76), no gate | 0.451 | 0.174 | 0.831 |
| SD 2.1, old (run 76), NEGATE | 0.413 | 0.161 | 0.831 |
| SD 2.1, new, no gate | 0.551 | 0.109 | 0.571 |
| SD 2.1, new, NEGATE | 0.534 | 0.159 | 0.571 |
| SD 1.5, paper settings, no gate | 0.738 | 0.165 | 0.845 |
| SD 1.5, paper settings, NEGATE | 0.742 | 0.155 | 0.845 |
| SD 1.5, searched, no gate | 0.728 | 0.153 | 0.957 |
| SD 1.5, searched, NEGATE | 0.685 | 0.153 | 0.957 |

## Differences [95%]

| | PASCAL VOC | PASCAL Context | VOC-Sim |
|---|---|---|---|
| SD 2.1 new − old (NEGATE) | +0.121 [-0.085, +0.225] | -0.003 [-0.003, -0.003] | -0.260 [-0.571, +0.017] |
| SD 2.1 new − SD 1.5 paper (NEGATE) | -0.208 [-0.603, -0.010] | +0.003 [+0.003, +0.003] | -0.274 [-0.575, +0.127] |
| SD 2.1 old − SD 1.5 paper (NEGATE) | -0.329 [-0.782, +0.044] | +0.006 [+0.006, +0.006] | -0.014 [-0.059, +0.110] |
| SD 1.5 searched − paper (NEGATE) | -0.057 [-0.146, -0.013] | -0.002 [-0.002, -0.002] | +0.112 [+0.002, +0.214] |
| SD 2.1 gate gain, new | -0.017 [-0.035, -0.008] | +0.050 [+0.050, +0.050] | +0.000 [+0.000, +0.000] |
| SD 2.1 gate gain, old | -0.039 [-0.128, +0.012] | -0.013 [-0.013, -0.013] | +0.000 [+0.000, +0.000] |
| SD 1.5 gate gain, paper | +0.004 [-0.008, +0.021] | -0.010 [-0.010, -0.010] | +0.000 [+0.000, +0.000] |
