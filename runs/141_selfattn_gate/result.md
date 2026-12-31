# Run 141 result: SApr8 selected on dev, fresh test FAILED narrowly (VOC −0.1)

## Round 1 (`dev_round1.txt`): nothing selected

Gain over `cur` (gm10), mIoU isg:

| Arm | Context dev | VOC v13 | COCO dev | min |
|---|---|---|---|---|
| LcPg8 (run 140) | +3.1 | −0.1 | +0.9 | −0.1 |
| SAp one step | −0.4 | +0.2 | −0.7 | −0.7 |
| SAp2 two steps | −0.8 | −1.5 | −1.6 | −1.6 |
| SAw walk on the gate | −3.5 | −3.0 | −2.1 | −3.5 |
| SAx support | −0.3 | +0.7 | −0.4 | −0.4 |
| SAseg segment gate | −0.9 | −2.7 | −3.3 | −3.3 |
| SAp8 SAp + LcPg8 | +2.5 | +0.1 | +0.0 | +0.0 |

Self-attention makes the gate separate the object from the rest better (AUC vs rest: Context 0.871 → 0.894, VOC
0.974 → 0.984, COCO 0.941 → 0.953 for SAp) but flattens it (gate on the true class 0.61 → 0.57 Context, 0.75 → 0.68 VOC),
and the competition uses the gate's level, so mIoU falls. Segments (16 k-means) cut across objects (AUC vs other 0.80 COCO).

## Round 2 (amendment 1; `dev_round2.txt`): SApr8 SELECTED

| Arm | Context dev | VOC v13 | COCO dev | min |
|---|---|---|---|---|
| LcPg8 (reference) | +3.1 | −0.1 | +0.9 | −0.1 |
| SAx (repeat) | −0.3 | +0.7 | −0.4 | −0.4 |
| SApr propagation rescaled | −1.0 | +0.7 | −0.4 | −1.0 |
| SAxr support rescaled | −0.6 | +0.9 | −0.1 | −0.6 |
| SAmax max(G, A2 G) | +0.2 | +0.3 | −0.0 | −0.0 |
| SAp2r two steps rescaled | −1.6 | −2.4 | −1.4 | −2.4 |
| **SApr8** SApr + LcPg8 | **+2.5** [+1.6, +3.7] | **+0.4** [−1.0, +1.6] | **+0.5** [−0.3, +1.7] | **+0.4** |

Rule (largest minimum ≥ +0.3): **SApr8 selected** (vs LcPg8: −0.6 / +0.4 / −0.4). Next: registered fresh test on new
Context `conf3`, COCO `coco_conf3`, VOC `vconf`.

## Fresh test (`fresh.txt`): FAILED (needs > 0 on each)

| Fresh set | cur | SApr8 | gain [95% CI] |
|---|---:|---:|---|
| Context conf3 (new) | 50.7 | 54.1 | **+3.3** [+2.2, +4.6] |
| VOC vconf | 75.9 | 75.8 | −0.1 [−1.3, +1.5] |
| COCO coco_conf3 (new) | 53.9 | 54.7 | +0.7 [−0.5, +1.5] |

Context and COCO gains hold on new photos; VOC is flat (−0.1, CI centred on zero), which fails the registered rule.
gm10 stays the method unless the owner decides otherwise.
