# Run 100, part A: SD 1.5 (paper 2 settings) in the scaling paper's setting (`PLAN.md`)

Every present class given (from the label map); one map per class from our pipeline (one pass per word, R2 walk, guided filter); per-pixel argmax over the photo's classes, background where the top map is below the threshold; semantic mIoU over the classes plus background, pixels summed over the set, void excluded. Photo bootstrap (50).

| | PASCAL VOC (12 photos) | PASCAL Context (12 photos) | COCO-Object (12 photos) |
|---|---:|---:|---:|
| Ours SD 1.5, no gate, threshold 0.55 (fixed) | 61.5 [49.5, 71.7] | 26.6 [17.8, 33.7] | 51.7 [43.8, 68.6] |
| Ours SD 1.5, no gate, best threshold per set (uses labels, as GoCA's sweep) | 64.2 [52.8, 73.1] (thr 0.45) | 27.3 [17.9, 34.4] (thr 0.45) | 53.6 [44.3, 71.4] (thr 0.4) |
| Ours SD 1.5, NEGATE, threshold 0.55 (fixed) | 72.0 [62.4, 87.2] | 39.1 [32.6, 47.7] | 55.3 [47.2, 73.3] |
| Ours SD 1.5, NEGATE, best threshold per set (uses labels, as GoCA's sweep) | 72.7 [63.2, 87.9] (thr 0.5) | 41.7 [35.5, 49.8] (thr 0.3) | 57.7 [49.8, 74.1] (thr 0.4) |
| GoCA SD 1.5 (their paper, their photos and protocol) | 60.7 | 40.4 | 39.2 |
| GoCA SDXL (their paper, their photos and protocol) | 65.6 | 42.3 | 44.3 |
| GoCA Flux (their paper, their photos and protocol) | 70.7 | 51.1 | 48.1 |

## Gate − no gate (same capture), threshold 0.55

| | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|
| mIoU incl. background | +10.6 [+5.8, +22.2] | +12.4 [+6.2, +23.9] | +3.6 [+1.2, +5.9] |

## Foreground classes only (background excluded from the mean), threshold 0.55

| | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|
| no gate | 59.9 [45.9, 70.5] | 27.3 [18.4, 34.9] | 50.1 [41.8, 66.1] |
| NEGATE | 70.3 [58.9, 86.5] | 40.0 [33.7, 48.7] | 53.7 [45.3, 71.1] |

## mIoU (incl. background) at every threshold

| Arm | Set | 0.3 | 0.35 | 0.4 | 0.45 | 0.5 | 0.55 | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| new-n|R2 | voc | 58.9 | 62.0 | 64.2 | 64.2 | 63.1 | 61.5 | 59.6 | 57.1 | 54.2 | 50.5 | 45.3 |
| new-n|R2 | context | 26.7 | 26.9 | 27.1 | 27.3 | 27.1 | 26.6 | 26.0 | 25.2 | 24.2 | 22.7 | 20.6 |
| new-n|R2 | coco | 51.1 | 52.9 | 53.6 | 53.3 | 52.7 | 51.7 | 50.0 | 48.2 | 45.7 | 42.1 | 37.9 |
| new-g|R2 | voc | 65.8 | 70.1 | 72.1 | 72.7 | 72.7 | 72.0 | 70.5 | 68.1 | 64.7 | 59.8 | 52.7 |
| new-g|R2 | context | 41.7 | 41.4 | 40.5 | 40.0 | 39.6 | 39.1 | 38.4 | 37.6 | 36.4 | 35.0 | 32.9 |
| new-g|R2 | coco | 55.9 | 57.6 | 57.7 | 57.3 | 56.5 | 55.3 | 53.6 | 51.4 | 48.5 | 45.0 | 40.3 |
