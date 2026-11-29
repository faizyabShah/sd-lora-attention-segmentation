# Run 66: re-seeding and edge refinement on all benchmarks (`PLAN.md`)

Class-macro mIoU at 0.55; paired photo / image bootstrap (50). Gated seed unless marked 'no gate'. VOC-Sim: 2 items; PASCAL VOC: 3 items.

## 1. mIoU

| Read-out | VOC-Sim | PASCAL VOC |
|---|---:|---:|
| V0 (paper 2) | 0.867 | 0.751 |
| V0 + guided filter | 0.867 | 0.764 |
| V0 + DenseCRF | 0.899 | 0.628 |
| D1 | 0.841 | 0.759 |
| D1 + guided filter | 0.844 | 0.750 |
| R2 (re-seeding) | 0.866 | 0.726 |
| R2 + guided filter | 0.892 | 0.724 |
| R2 + DenseCRF | 0.930 | 0.662 |
| no gate: V0 | 0.809 | 0.728 |
| no gate: R2 | 0.871 | 0.735 |
| no gate: R2 + guided | 0.897 | 0.738 |
| gated seed only | 0.659 | 0.559 |
| NERVE (run 44) | — | 0.768 |
| iSeg (run 44) | — | 0.703 |

## 2. Differences [95%]

| Contrast | VOC-Sim | PASCAL VOC |
|---|---|---|
| R2 − V0 | -0.001 [-0.081, +0.042] | -0.025 [-0.075, +0.009] |
| R2 + g − V0 | +0.025 [-0.049, +0.064] | -0.028 [-0.084, +0.013] |
| R2 + g − V0 + g | +0.025 [-0.069, +0.074] | -0.040 [-0.115, +0.009] |
| R2 − D1 | +0.025 [-0.063, +0.073] | -0.032 [-0.095, +0.005] |
| D1 − V0 | -0.026 [-0.031, -0.017] | +0.007 [-0.000, +0.021] |
| V0 + g − V0 | +0.000 [-0.009, +0.020] | +0.013 [+0.002, +0.031] |
| R2 + crf − V0 + crf | +0.031 [+0.022, +0.035] | +0.035 [-0.023, +0.116] |
| R2 + g − NERVE | — | -0.044 [-0.167, +0.110] |

## 3. Small (< 5% of the image) / not small: R2 + g − V0

