# Run 107 stage 2 (SDXL): walk graph, temperature, alpha

dev94, 7 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 2, coco 2, context 2, coco60d 1). Rule: best arm with no column more than 0.01 below the incumbent replaces it if ≥ 0.005 better.

Reference `t200|DM|mean|we|first|tau0.6|a0.9` 0.5335; best allowed `t200|DM|mean|we|first|tau0.8|a0.8` 0.5435; chosen **`t200|DM|mean|we|first|tau0.8|a0.8`** 0.5435. Best without the guard: `t200|DM|mean|we|fl32|tau0.6|a0.8` 0.5483.

Chosen − reference +0.0100 [+0.0013, +0.0187] (descriptive)

| Arm | Score | − ref. | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---:|---|
| `t200|DM|mean|we|fl32|tau0.6|a0.8` | 0.5483 | +0.0147 | 0.8526 | 0.8191 | 0.3379 | 0.1835 | fails |
| `t200|DM|mean|we|first|tau0.8|a0.8` | 0.5435 | +0.0100 | 0.9920 | 0.6564 | 0.3708 | 0.1550 | ok |
| `t200|DM|mean|we|all|tau0.8|a0.8` | 0.5433 | +0.0098 | 0.9734 | 0.6678 | 0.3636 | 0.1685 | fails |
| `t200|DM|mean|we|first|tau1|a0.8` | 0.5424 | +0.0089 | 0.9739 | 0.6719 | 0.3787 | 0.1453 | fails |
| `t200|DM|mean|we|all|tau0.8|a0.9` | 0.5410 | +0.0075 | 0.9737 | 0.6535 | 0.3727 | 0.1642 | fails |
| `t200|DM|mean|we|fl32|tau0.8|a0.8` | 0.5388 | +0.0053 | 0.8052 | 0.8265 | 0.3474 | 0.1760 | fails |
| `t200|DM|mean|we|first|tau0.8|a0.9` | 0.5374 | +0.0038 | 0.9898 | 0.6449 | 0.3766 | 0.1382 | fails |
| `t200|DM|mean|we|all|tau0.6|a0.8` | 0.5372 | +0.0037 | 0.9728 | 0.6413 | 0.3524 | 0.1824 | fails |
| `t200|DM|mean|we|all|tau0.6|a0.9` | 0.5341 | +0.0006 | 0.9739 | 0.6257 | 0.3546 | 0.1824 | fails |
| `t200|DM|mean|we|first|tau0.6|a0.9` (ref.) | 0.5335 | +0.0000 | 0.9900 | 0.6213 | 0.3642 | 0.1587 | ok |
| `t200|DM|mean|we|first|tau0.6|a0.8` | 0.5301 | -0.0034 | 0.9616 | 0.6403 | 0.3567 | 0.1617 | fails |
| `t200|DM|mean|we|fl32|tau0.6|a0.9` | 0.5274 | -0.0062 | 0.7762 | 0.8203 | 0.3358 | 0.1771 | fails |
| `t200|DM|mean|we|all|tau1|a0.8` | 0.5225 | -0.0110 | 0.8776 | 0.6780 | 0.3751 | 0.1592 | fails |
| `t200|DM|mean|we|fl32|tau1|a0.8` | 0.5086 | -0.0249 | 0.6870 | 0.8339 | 0.3508 | 0.1628 | fails |
| `t200|DM|mean|we|fl32|tau0.8|a0.9` | 0.4991 | -0.0344 | 0.6682 | 0.8250 | 0.3409 | 0.1622 | fails |
| `t200|DM|mean|we|fl32|tau1|a0.9` | 0.4928 | -0.0407 | 0.6557 | 0.8214 | 0.3472 | 0.1469 | fails |
| `t200|DM|mean|we|all|tau1|a0.9` | 0.4788 | -0.0548 | 0.7076 | 0.6778 | 0.3798 | 0.1498 | fails |
| `t200|DM|mean|we|first|tau1|a0.9` | 0.4186 | -0.1150 | 0.7769 | 0.6783 | 0.1487 | 0.0704 | fails |
