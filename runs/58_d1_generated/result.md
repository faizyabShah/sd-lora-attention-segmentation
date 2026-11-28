# Run 58: D1 vs V0 on the generated benchmarks (`PREREG.md`)

One regeneration of run 43's images: VOC-Sim 490, COCO-Cap 707 (word in prompt 465, not 242). Run 43's split and half-split profiles, MK4-LR γ 1, fixed 0.55. Class-macro mIoU, 95% paired image bootstrap (2000).

## 1. Primary: D1 − V0 (gated, raw 0.55)

| Set | V0 | D1 | Δ [95%] | reading |
|---|---:|---:|---|---|
| VOC-Sim | 0.801 | 0.780 | -0.020 [-0.027, -0.014] | **hurts** |
| COCO-Cap | 0.736 | 0.734 | -0.002 [-0.010, +0.007] | not resolved |

## 2. Paper Table 2 rows (mIoU)

| Row | VOC-Sim | COCO-Cap | COCO-Cap, word in prompt | COCO-Cap, word not in prompt |
|---|---:|---:|---:|---:|
| No gate (D1) | 0.753 | 0.658 | 0.677 | 0.624 |
| Ours (D1), raw | 0.780 | 0.734 | 0.746 | 0.705 |
| Ours (D1) + DenseCRF | 0.788 | 0.746 | 0.758 | 0.719 |
| No gate (V0) | 0.782 | 0.662 | 0.673 | 0.639 |
| V0, raw | 0.801 | 0.736 | 0.746 | 0.717 |
| V0 + DenseCRF | 0.805 | 0.744 | 0.753 | 0.728 |
| No gate (D1) + DenseCRF | 0.761 | 0.669 | 0.688 | 0.634 |
| gated seed | 0.597 | 0.515 | 0.526 | 0.507 |
| run 43: V0, raw | 0.801 | 0.736 | 0.746 | 0.717 |
| run 43: V0 + DenseCRF | 0.805 | 0.744 | 0.753 | 0.728 |
| run 43: NERVE | 0.805 | 0.702 | 0.738 | 0.615 |
| run 43: SCLIP | 0.719 | 0.583 | 0.616 | 0.514 |

## 3. Differences (descriptive)

| Contrast | VOC-Sim | COCO-Cap | COCO-Cap, word in prompt | COCO-Cap, word not in prompt |
|---|---|---|---|---|
| D1 − V0 (gated, raw) | -0.020 [-0.027, -0.014] | -0.002 [-0.010, +0.007] | -0.001 [-0.009, +0.007] | -0.012 [-0.023, -0.001] |
| D1 − V0 (+ DenseCRF) | -0.017 [-0.024, -0.009] | +0.002 [-0.007, +0.012] | +0.004 [-0.005, +0.013] | -0.009 [-0.022, +0.004] |
| D1 − V0 (no gate) | -0.029 [-0.037, -0.021] | -0.004 [-0.012, +0.005] | +0.003 [-0.008, +0.016] | -0.015 [-0.029, -0.002] |
| gate with D1 | +0.027 [+0.017, +0.038] | +0.076 [+0.060, +0.091] | +0.069 [+0.050, +0.087] | +0.081 [+0.055, +0.104] |
| D1 − run 43's NERVE | -0.025 [-0.038, -0.011] | +0.032 [+0.005, +0.057] | +0.008 [-0.016, +0.035] | +0.090 [+0.034, +0.134] |
| D1 + CRF − run 43's NERVE | -0.017 [-0.031, -0.002] | +0.044 [+0.017, +0.071] | +0.020 [-0.005, +0.049] | +0.104 [+0.048, +0.150] |
| V0 here − V0 in run 43 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

## 4. Regeneration vs run 43

- VOC-Sim: max |V0 map − run 43's| median 7.3e-04, max 1.7e-03; mean |pixel − run 43's PNG| median 0.00.
- COCO-Cap: max |V0 map − run 43's| median 6.7e-04, max 1.5e-03; mean |pixel − run 43's PNG| median 0.00.

NERVE and SCLIP rows are run 43's, on run 43's regeneration of the same prompts and seeds (descriptive).

