# Run 121: half-split gate profiles on the generated sets (`PLAN.md`, exploratory)

Class-macro mIoU (%), threshold 0.55, R2 + guided filter; paired image bootstrap (2000). One capture per image: `n` no gate, `ours` real-photo profiles (NEGATE), `half` profiles from the other half of the same set.

| Arm | VOC-Sim | COCO-Cap | COCO-Cap, word in prompt | COCO-Cap, word not in prompt |
|---|---:|---:|---:|---:|
| No gate | 71.5 | 66.1 | 66.7 | 63.2 |
| Real-photo profiles (NEGATE) | 80.6 | 74.7 | 75.6 | 70.5 |
| Half-split profiles | 76.9 | 74.7 | 74.7 | 71.3 |

| Contrast [95%] | VOC-Sim | COCO-Cap | COCO-Cap, word in prompt | COCO-Cap, word not in prompt |
|---|---|---|---|---|
| half − real-photo | -3.7 [-5.1, -2.1] | -0.0 [-1.4, +1.3] | -0.9 [-3.0, +1.3] | +0.8 [-1.5, +1.9] |
| half − no gate | +5.4 [+3.8, +6.8] | +8.6 [+6.6, +10.5] | +8.0 [+5.8, +10.2] | +8.2 [+2.0, +10.5] |
| real-photo − no gate | +9.1 [+7.2, +10.8] | +8.6 [+6.5, +10.7] | +8.9 [+6.2, +11.7] | +7.3 [+2.7, +9.8] |

Check (real-photo arm vs run 118's capture): VOC-Sim run 118 NEGATE 80.6 vs this capture 80.6; COCO-Cap run 118 NEGATE 74.7 vs this capture 74.7.
