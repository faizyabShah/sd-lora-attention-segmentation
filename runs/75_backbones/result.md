# Run 75: paper 2 backbone table (`PLAN.md`)

Class-macro mIoU at 0.55, method read-out (walk + two re-seeding rounds + edge-aware filter). SD 1.5 rows: run 73 (same items and read-out). 'none' and NEGATE come from the same pass per backbone; paired photo bootstrap (2000) for the differences.

## 1. mIoU

| Backbone | Resolution | Gate | VOC val | COCO, 20 VOC classes | COCO, 60 other classes | items |
|---|---|---|---:|---:|---:|---|
| SD 1.5 | 512 | none | 0.650 | 0.508 | 0.482 | 1947 / 5414 / 4402 |
| | | NEGATE | 0.749 | 0.600 | 0.505 | |
| SD 2.1-base | 512 | none | 0.583 | 0.464 | 0.462 | 1947 / 5414 / 4402 |
| | | NEGATE | 0.715 | 0.579 | 0.492 | |
| SDXL | 1024 | none | 0.472 | 0.365 | 0.292 | 1947 / 5414 / 4402 |
| | | NEGATE | 0.490 | 0.365 | 0.235 | |

## 2. NEGATE − none [95%]

| Backbone | VOC val | COCO, 20 VOC classes | COCO, 60 other classes |
|---|---|---|---|
| SD 1.5 | +0.099 [+0.085, +0.113] | +0.092 [+0.082, +0.102] | +0.022 [+0.011, +0.033] |
| SD 2.1-base | +0.132 [+0.119, +0.145] | +0.115 [+0.106, +0.124] | +0.030 [+0.018, +0.043] |
| SDXL | +0.018 [-0.000, +0.034] | -0.000 [-0.012, +0.012] | -0.057 [-0.065, -0.047] |
