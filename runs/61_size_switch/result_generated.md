# Run 61, generated part: size-switched temperature on half H2 (`PREREG.md`)

| Set | n | fires (a ≥ 0.20) | D1 | τ 1.0 | S | V0 | S − D1 [95%] | one-sided p | S − V0 [95%] | τ1 − D1 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| VOC-Sim | 237 | 0.74 | 0.781 | 0.810 | 0.802 | 0.804 | +0.021 [+0.014, +0.029] | 0.0000 | -0.002 [-0.009, +0.004] | +0.029 [+0.020, +0.038] |
| COCO-Cap | 351 | 0.46 | 0.729 | 0.741 | 0.738 | 0.733 | +0.010 [-0.001, +0.021] | 0.0520 | +0.005 [-0.010, +0.019] | +0.013 [-0.001, +0.026] |
| COCO-Cap, word in prompt | 220 | 0.45 | 0.732 | 0.750 | 0.746 | 0.738 | +0.013 [+0.000, +0.026] | 0.0205 | +0.008 [-0.010, +0.026] | +0.018 [-0.001, +0.033] |
| COCO-Cap, word not in prompt | 131 | 0.47 | 0.701 | 0.709 | 0.702 | 0.710 | +0.001 [-0.007, +0.010] | 0.3695 | -0.009 [-0.024, +0.001] | +0.008 [-0.002, +0.023] |

**Test G:** VOC-Sim one-sided p 0.0000 (< 0.025: yes); COCO-Cap point Δ +0.010 (≥ 0: yes) → **PASS**.

Regeneration, VOC-Sim: D1 here vs run 58's saved D1, max |Δ| of min-max maps: median 8.1e-04, max 2.8e-01.

Regeneration, COCO-Cap: D1 here vs run 58's saved D1, max |Δ| of min-max maps: median 9.2e-04, max 2.9e-01.
