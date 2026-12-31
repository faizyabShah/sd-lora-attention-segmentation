# Run 141 result (in progress)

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
