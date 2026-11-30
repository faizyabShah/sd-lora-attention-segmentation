# Run 74: paper 2 reference-photo table (`PLAN.md`)

Class-macro mIoU at 0.55; paired photo bootstrap (50); one capture per item. COCO, VOC classes: 2 items; COCO, other 60: 2 items.

Reference photos available per class (run 42 `npos`): {'aeroplane': 100, 'bicycle': 100, 'bird': 100, 'boat': 100, 'bottle': 100, 'bus': 100, 'car': 100, 'cat': 100, 'chair': 100, 'cow': 100, 'dining table': 100, 'dog': 100, 'horse': 100, 'motorbike': 100, 'person': 100, 'potted plant': 100, 'sheep': 100, 'sofa': 100, 'train': 100, 'tv': 100, 'truck': 100, 'traffic light': 100, 'fire hydrant': 100, 'stop sign': 100, 'parking meter': 100, 'bench': 100, 'elephant': 100, 'bear': 100, 'zebra': 100, 'giraffe': 100, 'backpack': 100, 'umbrella': 100, 'handbag': 100, 'tie': 100, 'suitcase': 100, 'frisbee': 100, 'skis': 100, 'snowboard': 100, 'sports ball': 100, 'kite': 100, 'baseball bat': 100, 'baseball glove': 100, 'skateboard': 100, 'surfboard': 100, 'tennis racket': 100, 'wine glass': 100, 'cup': 100, 'fork': 100, 'knife': 100, 'spoon': 100, 'bowl': 100, 'banana': 100, 'apple': 100, 'sandwich': 100, 'orange': 100, 'broccoli': 100, 'carrot': 100, 'hot dog': 100, 'pizza': 100, 'donut': 100, 'cake': 100, 'bed': 100, 'toilet': 100, 'laptop': 100, 'mouse': 100, 'remote': 100, 'keyboard': 100, 'cell phone': 100, 'microwave': 100, 'oven': 100, 'toaster': 100, 'sink': 100, 'refrigerator': 100, 'book': 100, 'clock': 100, 'vase': 100, 'scissors': 100, 'teddy bear': 100, 'hair drier': 86, 'toothbrush': 100}

## mIoU, R2 + filter (method read-out)

| Gate | COCO, VOC classes | COCO, other 60 |
|---|---:|---:|
| None | 0.375 | 0.052 |
| Per-module gate, 20 photos | 0.424 | 0.089 |
| Low-res. consensus, 5 photos | 0.514 | 0.076 |
| Low-res. consensus, 20 photos (method) | 0.513 | 0.068 |
| Low-res. consensus, 100 photos | 0.508 | 0.056 |

## Differences [95%], R2 + filter (method read-out)

| | COCO, VOC classes | COCO, other 60 |
|---|---|---|
| per-module, 20 − none | +0.049 [+0.015, +0.082] | +0.037 [+0.002, +0.073] |
| consensus, 5 − none | +0.138 [+0.018, +0.259] | +0.024 [+0.002, +0.046] |
| consensus, 20 − none | +0.138 [+0.015, +0.261] | +0.016 [-0.001, +0.033] |
| consensus, 100 − none | +0.133 [+0.018, +0.248] | +0.004 [-0.002, +0.009] |
| consensus, 5 − 20 | +0.000 [-0.002, +0.002] | +0.008 [+0.003, +0.014] |
| consensus, 100 − 20 | -0.005 [-0.014, +0.003] | -0.012 [-0.023, -0.001] |
| consensus, 20 − per-module, 20 | +0.089 [-0.000, +0.179] | -0.021 [-0.040, -0.003] |

## mIoU, R2 raw

| Gate | COCO, VOC classes | COCO, other 60 |
|---|---:|---:|
| None | 0.379 | 0.057 |
| Per-module gate, 20 photos | 0.426 | 0.096 |
| Low-res. consensus, 5 photos | 0.523 | 0.075 |
| Low-res. consensus, 20 photos (method) | 0.521 | 0.068 |
| Low-res. consensus, 100 photos | 0.518 | 0.056 |

## Differences [95%], R2 raw

| | COCO, VOC classes | COCO, other 60 |
|---|---|---|
| per-module, 20 − none | +0.047 [+0.010, +0.083] | +0.039 [+0.004, +0.074] |
| consensus, 5 − none | +0.144 [+0.021, +0.266] | +0.017 [+0.003, +0.032] |
| consensus, 20 − none | +0.141 [+0.015, +0.268] | +0.010 [+0.001, +0.020] |
| consensus, 100 − none | +0.139 [+0.011, +0.266] | -0.002 [-0.002, -0.001] |
| consensus, 5 − 20 | +0.002 [-0.002, +0.006] | +0.007 [+0.002, +0.012] |
| consensus, 100 − 20 | -0.003 [-0.004, -0.002] | -0.012 [-0.022, -0.002] |
| consensus, 20 − per-module, 20 | +0.095 [+0.005, +0.185] | -0.029 [-0.054, -0.003] |

