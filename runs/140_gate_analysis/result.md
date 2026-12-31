# Run 140 result (in progress)

## Round 1 (dev; PLAN.md) — no arm selected

mIoU, isg decoder, gm10 pipeline with only the gate changed; [95% paired bootstrap CI] vs `cur`. Full output: `dev_round1.txt`.

| Arm | Context dev | VOC v13 | COCO dev | min |
|---|---|---|---|---|
| cur (gm10) | 50.0 | 79.0 | 53.4 | |
| oG perfect gate (oracle) | +26.6 [+22.6, +28.0] | +11.3 [+8.1, +13.6] | +16.3 [+12.3, +17.2] | |
| oP true in-photo positives (oracle) | +21.1 [+17.5, +22.5] | +6.9 [+4.5, +8.9] | +8.6 [+6.2, +10.1] | |
| oN true in-photo negatives (oracle) | +13.1 [+9.8, +14.7] | +3.0 [−0.3, +5.3] | +5.8 [+3.6, +7.1] | |
| oPN both (oracle) | +22.8 | +7.2 | +11.1 | |
| L listed negatives | +3.8 [+2.6, +5.3] | −0.7 [−1.6, +0.1] | −0.4 [−0.9, +1.1] | −0.7 |
| IN in-image negatives | +1.1 | −0.2 | −1.3 | −1.3 |
| IP in-image positives | +0.1 | −0.9 | −0.5 | −0.9 |
| INP | −0.0 | −1.2 | −1.7 | −1.7 |
| g2 | −1.2 | −0.7 | +0.3 | −1.2 |
| g8 | −0.1 | +0.4 | −1.0 | −1.0 |
| JQ joint-pass gate | +0.2 [−0.1, +0.4] | +0.3 [−0.0, +0.8] | +0.1 [−0.1, +0.6] | +0.1 |

Rule (min ≥ +0.3): nothing selected. Fresh sets stay unscored.

Diagnosis (gate AUC, true class vs other listed classes / vs rest; cur): Context 0.88 / 0.87, VOC 0.96 / 0.97, COCO 0.90 / 0.94.
Mean gate on the true class only 0.61 / 0.75 / 0.68. The positives are the main bottleneck (oP closes most of the oracle
gap; the reference profile is the mean of each photo's top-5% most-attended queries). Most-leaked pairs are co-occurring
classes: platform→train, dining table→plate/food, grass→cow/horse, road↔sidewalk, chair↔sofa, sink↔toilet, cup→bowl.
L raises AUC vs other listed classes (0.88→0.93 Context) but lowers AUC vs the rest (0.97→0.96 VOC, 0.94→0.91 COCO).
