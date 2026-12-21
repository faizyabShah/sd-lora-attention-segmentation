# Run 100, part A: SD 1.5 (paper 2 settings) in the scaling paper's setting (`PLAN.md`)

Every present class given (from the label map); one map per class from our pipeline (one pass per word, R2 walk, guided filter); per-pixel argmax over the photo's classes, background where the top map is below the threshold; semantic mIoU over the classes plus background, pixels summed over the set, void excluded. Photo bootstrap (1000).

| | PASCAL VOC (1449 photos) | PASCAL Context (5104 photos) | COCO-Object (4752 photos) |
|---|---:|---:|---:|
| Ours SD 1.5, no gate, threshold 0.55 (fixed) | 64.0 [62.4, 65.7] | 28.7 [27.9, 29.4] | 36.3 [35.0, 37.5] |
| Ours SD 1.5, no gate, best threshold per set (uses labels, as GoCA's sweep) | 64.4 [62.9, 65.9] (thr 0.45) | 31.0 [30.2, 31.7] (thr 0.3) | 36.3 [34.9, 37.4] (thr 0.5) |
| Ours SD 1.5, NEGATE, threshold 0.55 (fixed) | 73.8 [72.4, 75.3] | 37.3 [36.4, 38.0] | 40.4 [39.1, 41.4] |
| Ours SD 1.5, NEGATE, best threshold per set (uses labels, as GoCA's sweep) | 73.8 [72.4, 75.3] (thr 0.55) | 38.6 [37.7, 39.3] (thr 0.3) | 40.4 [39.1, 41.4] (thr 0.5) |
| GoCA SD 1.5 (their paper, their photos and protocol) | 60.7 | 40.4 | 39.2 |
| GoCA SDXL (their paper, their photos and protocol) | 65.6 | 42.3 | 44.3 |
| GoCA Flux (their paper, their photos and protocol) | 70.7 | 51.1 | 48.1 |

## Gate − no gate (same capture), threshold 0.55

| | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|
| mIoU incl. background | +9.8 [+8.4, +11.2] | +8.6 [+7.8, +9.3] | +4.1 [+3.2, +5.0] |

## Foreground classes only (background excluded from the mean), threshold 0.55

| | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|
| no gate | 62.9 [61.2, 64.7] | 29.0 [28.2, 29.7] | 35.9 [34.5, 37.0] |
| NEGATE | 72.8 [71.4, 74.4] | 37.6 [36.8, 38.4] | 39.9 [38.5, 40.9] |

## mIoU (incl. background) at every threshold

| Arm | Set | 0.3 | 0.35 | 0.4 | 0.45 | 0.5 | 0.55 | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| new-n|R2 | voc | 61.0 | 63.1 | 64.2 | 64.4 | 64.3 | 64.0 | 63.4 | 62.3 | 60.5 | 57.8 | 53.5 |
| new-n|R2 | context | 31.0 | 30.6 | 30.1 | 29.6 | 29.2 | 28.7 | 28.1 | 27.4 | 26.4 | 25.2 | 23.3 |
| new-n|R2 | coco | 33.7 | 35.0 | 35.7 | 36.1 | 36.3 | 36.3 | 36.1 | 35.6 | 34.8 | 33.5 | 31.5 |
| new-g|R2 | voc | 68.0 | 70.8 | 72.4 | 73.3 | 73.7 | 73.8 | 73.3 | 72.3 | 70.6 | 67.6 | 62.8 |
| new-g|R2 | context | 38.6 | 38.3 | 38.1 | 37.9 | 37.6 | 37.3 | 36.8 | 36.1 | 35.2 | 33.9 | 31.8 |
| new-g|R2 | coco | 37.7 | 39.0 | 39.8 | 40.2 | 40.4 | 40.4 | 40.2 | 39.6 | 38.6 | 37.1 | 34.6 |
