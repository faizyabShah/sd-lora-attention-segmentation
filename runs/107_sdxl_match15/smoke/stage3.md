# Run 107 stage 3 (SDXL): gate (run 94 recipe refit on SDXL): source, gain, gamma; threshold

dev94, 7 of 1460 items; guided filter; class-macro mIoU at 0.55, mean of the columns (voc 2, coco 2, context 2, coco60d 1). Rule: best gated arm with no column more than 0.01 below the ungated stage 2 choice (if none passes the guard: best gated arm).

Reference `t200|DM|mean|we|first|tau0.8|a0.8` 0.5435; best allowed `t200|DM|mean|we|first|tau0.8|a0.8|T5|k8|g1` 0.6006; chosen **`t200|DM|mean|we|first|tau0.8|a0.8|T5|k8|g1`** 0.6006. Best without the guard: `t200|DM|mean|we|first|tau0.8|a0.8|T5|k8|g1` 0.6006.

Chosen − reference +0.0571 [+0.0344, +0.0797] (descriptive)

Threshold on the chosen arm: 0.45 0.5893, 0.475 0.5999, 0.5 0.6030, 0.525 0.6032, 0.55 0.6006, 0.575 0.5970, 0.6 0.5926, 0.625 0.5863, 0.65 0.5781 → **0.55**

| Arm | Score | − ref. | voc | coco | context | coco60d | guard |
|---|---:|---:|---:|---:|---:|---:|---|
| `t200|DM|mean|we|first|tau0.8|a0.8|T5|k8|g1` | 0.6006 | +0.0571 | 0.9920 | 0.8545 | 0.4009 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|T5|k8|g2` | 0.5985 | +0.0549 | 0.9920 | 0.8505 | 0.3965 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|T5|k4|g1` | 0.5983 | +0.0547 | 0.9920 | 0.8410 | 0.4051 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|U0|k8|g1` | 0.5959 | +0.0523 | 0.9920 | 0.8323 | 0.4043 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|U0|k4|g1` | 0.5958 | +0.0523 | 0.9920 | 0.8308 | 0.4055 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|T5|k4|g2` | 0.5952 | +0.0516 | 0.9920 | 0.8342 | 0.3995 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|U0|k2|g1` | 0.5920 | +0.0484 | 0.9920 | 0.8259 | 0.3951 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|T5|k8|g0.5` | 0.5907 | +0.0471 | 0.9920 | 0.8290 | 0.3867 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|U0|k8|g0.5` | 0.5878 | +0.0442 | 0.9920 | 0.8267 | 0.3774 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|U0|k4|g0.5` | 0.5876 | +0.0441 | 0.9920 | 0.8258 | 0.3776 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|U0|k4|g2` | 0.5860 | +0.0424 | 0.9920 | 0.7962 | 0.4006 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|U0|k2|g2` | 0.5847 | +0.0412 | 0.9920 | 0.7892 | 0.4028 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|ALL|k2|g1` | 0.5835 | +0.0399 | 0.9920 | 0.8126 | 0.3743 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|MU|k4|g1` | 0.5829 | +0.0393 | 0.9920 | 0.8098 | 0.3748 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|ALL|k4|g1` | 0.5810 | +0.0374 | 0.9920 | 0.8022 | 0.3747 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|D2|k4|g0.5` | 0.5793 | +0.0358 | 0.9920 | 0.8015 | 0.3688 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|D2|k2|g0.5` | 0.5789 | +0.0354 | 0.9920 | 0.7989 | 0.3698 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|MU|k8|g1` | 0.5785 | +0.0349 | 0.9920 | 0.7915 | 0.3754 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|ALL|k8|g1` | 0.5770 | +0.0334 | 0.9920 | 0.7860 | 0.3750 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|D2|k2|g1` | 0.5727 | +0.0291 | 0.9920 | 0.7728 | 0.3710 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|D2|k4|g1` | 0.5695 | +0.0260 | 0.9920 | 0.7604 | 0.3707 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|MU|k8|g0.5` | 0.5672 | +0.0237 | 0.9920 | 0.7471 | 0.3749 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|D2|k8|g1` | 0.5663 | +0.0228 | 0.9920 | 0.7506 | 0.3679 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|ALL|k8|g0.5` | 0.5633 | +0.0198 | 0.9920 | 0.7317 | 0.3746 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|ALL|k2|g2` | 0.5622 | +0.0186 | 0.9920 | 0.7212 | 0.3806 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|U0|k2|g0.5` | 0.5612 | +0.0176 | 0.9920 | 0.7209 | 0.3769 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|U0|k8|g2` | 0.5611 | +0.0175 | 0.9920 | 0.6972 | 0.4001 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|T5|k2|g2` | 0.5609 | +0.0173 | 0.9920 | 0.6948 | 0.4017 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|MU|k2|g1` | 0.5591 | +0.0155 | 0.9920 | 0.7145 | 0.3747 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|D2|k8|g0.5` | 0.5588 | +0.0152 | 0.9920 | 0.7193 | 0.3688 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|T5|k2|g1` | 0.5584 | +0.0148 | 0.9920 | 0.6832 | 0.4034 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|ALL|k4|g0.5` | 0.5581 | +0.0145 | 0.9920 | 0.7106 | 0.3746 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|ALL|k2|g0.5` | 0.5573 | +0.0137 | 0.9920 | 0.7077 | 0.3745 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|T5|k4|g0.5` | 0.5569 | +0.0133 | 0.9920 | 0.7014 | 0.3791 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|MU|k4|g0.5` | 0.5557 | +0.0122 | 0.9920 | 0.7012 | 0.3748 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|MU|k2|g0.5` | 0.5536 | +0.0101 | 0.9920 | 0.6925 | 0.3749 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|D2|k8|g2` | 0.5532 | +0.0097 | 0.9920 | 0.6983 | 0.3677 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|T5|k2|g0.5` | 0.5505 | +0.0069 | 0.9920 | 0.6782 | 0.3767 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|MU|k2|g2` | 0.5504 | +0.0068 | 0.9920 | 0.6465 | 0.4081 | 0.1550 | ok |
| `t200|DM|mean|we|first|tau0.8|a0.8|MU|k8|g2` | 0.5472 | +0.0037 | 0.9920 | 0.6354 | 0.4066 | 0.1550 | fails |
| `t200|DM|mean|we|first|tau0.8|a0.8` (ref.) | 0.5435 | +0.0000 | 0.9920 | 0.6564 | 0.3708 | 0.1550 | — |
