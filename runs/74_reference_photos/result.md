# Run 74: paper 2 reference-photo table (`PLAN.md`)

Class-macro mIoU at 0.55; paired photo bootstrap (2000); one capture per item. COCO, VOC classes: 5414 items; COCO, other 60: 4402 items.

Reference photos available per class (run 42 `npos`): {'aeroplane': 100, 'bicycle': 100, 'bird': 100, 'boat': 100, 'bottle': 100, 'bus': 100, 'car': 100, 'cat': 100, 'chair': 100, 'cow': 100, 'dining table': 100, 'dog': 100, 'horse': 100, 'motorbike': 100, 'person': 100, 'potted plant': 100, 'sheep': 100, 'sofa': 100, 'train': 100, 'tv': 100, 'truck': 100, 'traffic light': 100, 'fire hydrant': 100, 'stop sign': 100, 'parking meter': 100, 'bench': 100, 'elephant': 100, 'bear': 100, 'zebra': 100, 'giraffe': 100, 'backpack': 100, 'umbrella': 100, 'handbag': 100, 'tie': 100, 'suitcase': 100, 'frisbee': 100, 'skis': 100, 'snowboard': 100, 'sports ball': 100, 'kite': 100, 'baseball bat': 100, 'baseball glove': 100, 'skateboard': 100, 'surfboard': 100, 'tennis racket': 100, 'wine glass': 100, 'cup': 100, 'fork': 100, 'knife': 100, 'spoon': 100, 'bowl': 100, 'banana': 100, 'apple': 100, 'sandwich': 100, 'orange': 100, 'broccoli': 100, 'carrot': 100, 'hot dog': 100, 'pizza': 100, 'donut': 100, 'cake': 100, 'bed': 100, 'toilet': 100, 'laptop': 100, 'mouse': 100, 'remote': 100, 'keyboard': 100, 'cell phone': 100, 'microwave': 100, 'oven': 100, 'toaster': 100, 'sink': 100, 'refrigerator': 100, 'book': 100, 'clock': 100, 'vase': 100, 'scissors': 100, 'teddy bear': 100, 'hair drier': 86, 'toothbrush': 100}

## mIoU, R2 + filter (method read-out)

| Gate | COCO, VOC classes | COCO, other 60 |
|---|---:|---:|
| None | 0.508 | 0.482 |
| Per-module gate, 20 photos | 0.547 | 0.490 |
| Low-res. consensus, 5 photos | 0.590 | 0.499 |
| Low-res. consensus, 20 photos (method) | 0.600 | 0.505 |
| Low-res. consensus, 100 photos | 0.604 | 0.505 |

## Differences [95%], R2 + filter (method read-out)

| | COCO, VOC classes | COCO, other 60 |
|---|---|---|
| per-module, 20 − none | +0.039 [+0.029, +0.051] | +0.008 [-0.003, +0.018] |
| consensus, 5 − none | +0.082 [+0.072, +0.092] | +0.017 [+0.005, +0.028] |
| consensus, 20 − none | +0.092 [+0.082, +0.102] | +0.022 [+0.011, +0.033] |
| consensus, 100 − none | +0.096 [+0.086, +0.105] | +0.023 [+0.011, +0.033] |
| consensus, 5 − 20 | -0.010 [-0.015, -0.004] | -0.005 [-0.013, +0.003] |
| consensus, 100 − 20 | +0.004 [+0.000, +0.007] | +0.000 [-0.004, +0.004] |
| consensus, 20 − per-module, 20 | +0.053 [+0.046, +0.060] | +0.014 [+0.005, +0.023] |

## mIoU, R2 raw

| Gate | COCO, VOC classes | COCO, other 60 |
|---|---:|---:|
| None | 0.506 | 0.480 |
| Per-module gate, 20 photos | 0.546 | 0.489 |
| Low-res. consensus, 5 photos | 0.589 | 0.499 |
| Low-res. consensus, 20 photos (method) | 0.599 | 0.504 |
| Low-res. consensus, 100 photos | 0.602 | 0.504 |

## Differences [95%], R2 raw

| | COCO, VOC classes | COCO, other 60 |
|---|---|---|
| per-module, 20 − none | +0.040 [+0.029, +0.051] | +0.009 [-0.002, +0.019] |
| consensus, 5 − none | +0.083 [+0.073, +0.092] | +0.019 [+0.007, +0.029] |
| consensus, 20 − none | +0.093 [+0.083, +0.102] | +0.024 [+0.013, +0.034] |
| consensus, 100 − none | +0.096 [+0.086, +0.106] | +0.024 [+0.013, +0.034] |
| consensus, 5 − 20 | -0.010 [-0.015, -0.005] | -0.005 [-0.013, +0.002] |
| consensus, 100 − 20 | +0.003 [+0.000, +0.007] | -0.000 [-0.005, +0.004] |
| consensus, 20 − per-module, 20 | +0.053 [+0.046, +0.060] | +0.015 [+0.006, +0.023] |


## Checks

- **Reproduction (set-level, as pre-registered for V100):** all three capture shards ran on wald (V100). First-item differences against run 66 were up to 2.5e-3 (seed) and 4.5e-2 (R2, `coco_val000000000139_15`, the same item as runs 72 and 73). The set-level check (`/home/shafa/sg_comp/tmp/r71/agree74.py`) passes:

| Set | 20-photo consensus R2 + filter, run 74 | run 66 uL\|R2 + filter | \|diff\| |
|---|---:|---:|---:|
| COCO, VOC classes (5414) | 0.6000 | 0.6000 | 2.4e-05 |
| COCO, other 60 (4402) | 0.5046 | 0.5046 | 3.0e-06 |

- Reference photos: 79 of 80 classes have 100; hair drier has 86 (so its "100" profile uses 86).
