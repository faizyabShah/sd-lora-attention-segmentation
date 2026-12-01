# Run 75: paper 2 backbone table (`PLAN.md`)

Class-macro mIoU at 0.55, method read-out (walk + two re-seeding rounds + edge-aware filter). SD 1.5 rows: run 73 (same items and read-out). 'none' and NEGATE come from the same pass per backbone; paired photo bootstrap (50) for the differences.

## 1. mIoU

| Backbone | Resolution | Gate | VOC val | COCO, 20 VOC classes | COCO, 60 other classes | items |
|---|---|---|---:|---:|---:|---|
| SD 1.5 | 512 | none | 0.650 | 0.508 | 0.482 | 1947 / 5414 / 4402 |
| | | NEGATE | 0.749 | 0.600 | 0.505 | |
| SD 2.1-base | 512 | none | 0.504 | 0.328 | 0.172 | 2 / 2 / 2 |
| | | NEGATE | 0.612 | 0.482 | 0.112 | |
| SDXL | 1024 | none | 0.608 | 0.438 | 0.016 | 2 / 2 / 2 |
| | | NEGATE | 0.608 | 0.438 | 0.016 | |

## 2. NEGATE − none [95%]

| Backbone | VOC val | COCO, 20 VOC classes | COCO, 60 other classes |
|---|---|---|---|
| SD 1.5 | +0.099 [+0.082, +0.112] | +0.092 [+0.082, +0.099] | +0.022 [+0.011, +0.033] |
| SD 2.1-base | +0.108 [+0.017, +0.199] | +0.154 [+0.078, +0.230] | -0.060 [-0.119, -0.001] |
| SDXL | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
