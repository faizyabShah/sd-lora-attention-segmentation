# Run 90: contamination of the gate's negatives (`PLAN.md`)

## Part 1: measurement (descriptive)

Negatives = the word's top-1% queries in its negative photos (captions without the word). On region = the word's COCO-Stuff region covers ≥ 50% of the query cell. Chance = share of cells on region in the same photos and modules.

| Context word | profile source | negative photos | photos containing region | negative queries on region | chance | ratio | positive queries on region |
|---|---|---:|---:|---:|---:|---:|---:|
| aeroplane | run 42 | 480 | 0% | 0.0% | 0.0% | nan× | 26% |
| bed | run 42 | 480 | 1% | 0.0% | 0.1% | 0.9× | 34% |
| bench | run 42 | 480 | 0% | 0.1% | 0.0% | 3.0× | 14% |
| bicycle | run 42 | 480 | 0% | 0.0% | 0.0% | 1.8× | 8% |
| bird | run 42 | 480 | 0% | 0.0% | 0.0% | 0.0× | 12% |
| boat | run 42 | 480 | 0% | 0.0% | 0.0% | 4.1× | 27% |
| book | run 42 | 480 | 2% | 0.2% | 0.1% | 2.1× | 19% |
| bottle | run 42 | 480 | 3% | 0.2% | 0.1% | 2.0× | 9% |
| bus | run 42 | 480 | 0% | 0.0% | 0.0% | 0.8× | 47% |
| car | run 42 | 480 | 3% | 0.3% | 0.1% | 2.7× | 13% |
| cat | run 42 | 480 | 0% | 0.0% | 0.0% | nan× | 11% |
| chair | run 42 | 480 | 6% | 0.4% | 0.3% | 1.3× | 14% |
| cow | run 42 | 480 | 0% | 0.0% | 0.0% | nan× | 24% |
| cup | run 42 | 480 | 2% | 0.1% | 0.1% | 1.3× | 6% |
| dog | run 42 | 480 | 0% | 0.0% | 0.0% | nan× | 6% |
| horse | run 42 | 480 | 0% | 0.0% | 0.0% | nan× | 13% |
| keyboard | run 42 | 480 | 1% | 0.2% | 0.1% | 2.7× | 28% |
| motorbike | run 42 | 480 | 0% | 0.0% | 0.0% | 3.6× | 33% |
| mouse | run 42 | 480 | 0% | 0.0% | 0.0% | 1.4× | 4% |
| person | run 42 | 480 | 5% | 0.3% | 0.4% | 0.9× | 31% |
| potted plant | run 42 | 480 | 2% | 0.2% | 0.1% | 1.9× | 8% |
| sheep | run 42 | 480 | 0% | 0.0% | 0.0% | nan× | 21% |
| sofa | run 42 | 480 | 2% | 0.2% | 0.1% | 1.3× | 14% |
| train | run 42 | 480 | 0% | 0.0% | 0.0% | nan× | 20% |
| truck | run 42 | 480 | 1% | 0.1% | 0.0% | 4.5× | 43% |
| tv | run 42 | 480 | 1% | 0.1% | 0.0% | 1.9× | 14% |
| bag | run 44 | 480 | 2% | 0.1% | 0.1% | 1.8× | 13% |
| bedclothes | run 44 | 480 | 0% | 0.0% | 0.1% | 0.6× | 4% |
| building | run 44 | 480 | 15% | 2.8% | 1.7% | 1.7× | 28% |
| cabinet | run 44 | 480 | 6% | 0.9% | 0.7% | 1.2× | 25% |
| ceiling | run 44 | 480 | 8% | 1.0% | 0.9% | 1.1× | 24% |
| cloth | run 44 | 480 | 1% | 0.1% | 0.1% | 0.7× | 2% |
| computer | run 44 | 480 | 0% | 0.0% | 0.0% | 2.8× | 18% |
| curtain | run 44 | 480 | 2% | 0.2% | 0.2% | 0.9× | 20% |
| dining table | run 44 | 480 | 7% | 1.1% | 1.1% | 1.1× | 19% |
| door | run 44 | 480 | 6% | 0.5% | 0.4% | 1.3× | 10% |
| fence | run 44 | 480 | 6% | 0.7% | 0.5% | 1.5× | 16% |
| floor | run 44 | 480 | 14% | 2.1% | 1.8% | 1.1× | 16% |
| flower | run 44 | 480 | 1% | 0.1% | 0.1% | 1.6× | 4% |
| food | run 44 | 480 | 11% | 3.3% | 2.9% | 1.2× | 18% |
| grass | run 44 | 480 | 8% | 0.8% | 1.3% | 0.6× | 23% |
| ground | run 44 | 480 | 12% | 1.4% | 2.0% | 0.7× | 12% |
| light | run 44 | 480 | 5% | 0.4% | 0.2% | 2.8× | 1% |
| mountain | run 44 | 480 | 1% | 0.1% | 0.1% | 1.5× | 17% |
| plate | run 44 | 480 | 0% | 0.0% | 0.0% | nan× | 0% |
| platform | run 44 | 480 | 0% | 0.0% | 0.0% | 1.1× | 9% |
| road | run 44 | 480 | 3% | 0.3% | 0.4% | 0.8× | 7% |
| rock | run 44 | 480 | 1% | 0.0% | 0.0% | 1.2× | 16% |
| shelves | run 44 | 480 | 3% | 0.3% | 0.2% | 1.5× | 8% |
| sidewalk | run 44 | 480 | 10% | 1.0% | 1.3% | 0.8× | 14% |
| sign | run 44 | 480 | 0% | 0.0% | 0.0% | 1.3× | 5% |
| sky | run 44 | 480 | 17% | 3.1% | 4.3% | 0.7× | 30% |
| snow | run 44 | 480 | 0% | 0.1% | 0.1% | 1.0× | 31% |
| track | run 44 | 480 | 0% | 0.1% | 0.1% | 1.5× | 15% |
| tree | run 44 | 480 | 19% | 2.2% | 3.1% | 0.7× | 25% |
| wall | run 44 | 480 | 42% | 7.4% | 8.8% | 0.8× | 41% |
| water | run 44 | 480 | 1% | 0.1% | 0.1% | 1.1× | 30% |
| window | run 44 | 480 | 9% | 1.2% | 0.9% | 1.3× | 8% |
| wood | run 44 | 480 | 4% | 0.3% | 0.3% | 1.1× | 1% |

- Pooled, run 44's words (mostly stuff): photos containing region 7%; negative queries on region 1.0%.

- Pooled, COCO-word Context classes: photos containing region 1%; negative queries on region 0.1%.
- Control, all 80 COCO words (run 42): photos containing the object 1%; negative queries on the object 0.1%.

## Part 2: Context train (22579 items, 4999 photos), class-macro mIoU at 0.55 after R2 + edge-aware filter

| Arm | mIoU | Δ vs L [95%] |
|---|---:|---|
| u- | 0.370 | -0.083 [-0.089, -0.077] |
| L (method) | 0.453 | — |
| N | 0.453 | +0.000 [+0.000, +0.000] |
| OQ | 0.470 | +0.017 [+0.016, +0.019] |
| OP | 0.470 | +0.017 [+0.016, +0.018] |
| F | 0.476 | +0.023 [+0.020, +0.025] |

### Rules (pre-registered)

1. Check Δ(N − L) within ±0.003: +0.0000 → **holds** (centroids N vs method max |diff| 0.0e+00).
2. Better oracle: **OQ**, Δ +0.017 [+0.016, +0.019] → **contamination costs ≥ +0.010**.
3. Label-free F: Δ +0.023 [+0.020, +0.025] → **PASS: confirmation on Context val, VOC, COCO (amendment)**.

**run 44's 33 words** (15050 items): L 0.332; u- -0.083 [-0.091, -0.076]; N +0.000 [+0.000, +0.000]; OQ +0.030 [+0.028, +0.032]; OP +0.029 [+0.027, +0.031]; F +0.039 [+0.035, +0.043]

**the 26 COCO-word classes** (7529 items): L 0.606; u- -0.082 [-0.094, -0.072]; N +0.000 [+0.000, +0.000]; OQ +0.001 [-0.001, +0.003]; OP +0.002 [+0.000, +0.004]; F +0.002 [-0.001, +0.005]

### Per class, OQ − L (descriptive)

| Class | items | L | OQ − L |
|---|---:|---:|---:|
| aeroplane | 272 | 0.778 | +0.000 |
| bag | 95 | 0.194 | +0.020 |
| bed | 58 | 0.602 | +0.012 |
| bedclothes | 133 | 0.677 | -0.003 |
| bench | 35 | 0.467 | -0.005 |
| bicycle | 222 | 0.595 | +0.002 |
| bird | 295 | 0.834 | +0.000 |
| boat | 203 | 0.599 | -0.002 |
| book | 147 | 0.246 | +0.014 |
| bottle | 226 | 0.490 | -0.007 |
| building | 1399 | 0.381 | +0.042 |
| bus | 191 | 0.800 | +0.000 |
| cabinet | 242 | 0.403 | +0.007 |
| car | 511 | 0.668 | +0.001 |
| cat | 500 | 0.890 | +0.000 |
| ceiling | 253 | 0.461 | +0.057 |
| chair | 608 | 0.428 | +0.014 |
| cloth | 326 | 0.330 | +0.005 |
| computer | 52 | 0.200 | +0.024 |
| cow | 122 | 0.830 | +0.000 |
| cup | 110 | 0.298 | +0.009 |
| curtain | 195 | 0.619 | +0.004 |
| dining table | 726 | 0.257 | +0.005 |
| dog | 568 | 0.824 | +0.000 |
| door | 225 | 0.348 | +0.012 |
| fence | 453 | 0.458 | -0.001 |
| floor | 874 | 0.380 | +0.086 |
| flower | 76 | 0.449 | -0.000 |
| food | 95 | 0.500 | +0.023 |
| grass | 1223 | 0.331 | +0.032 |
| ground | 1393 | 0.253 | +0.052 |
| horse | 207 | 0.812 | +0.000 |
| keyboard | 60 | 0.473 | -0.011 |
| light | 161 | 0.089 | -0.004 |
| motorbike | 219 | 0.779 | +0.000 |
| mountain | 302 | 0.488 | +0.014 |
| mouse | 8 | 0.078 | +0.004 |
| person | 1650 | 0.673 | +0.001 |
| plate | 116 | 0.266 | +0.000 |
| platform | 81 | 0.049 | +0.000 |
| potted plant | 238 | 0.472 | -0.002 |
| road | 540 | 0.074 | +0.002 |
| rock | 137 | 0.406 | +0.000 |
| sheep | 147 | 0.846 | +0.000 |
| shelves | 224 | 0.214 | +0.011 |
| sidewalk | 170 | 0.204 | +0.024 |
| sign | 112 | 0.375 | +0.000 |
| sky | 1497 | 0.137 | +0.099 |
| snow | 72 | 0.678 | +0.007 |
| sofa | 400 | 0.730 | -0.003 |
| track | 167 | 0.217 | +0.001 |
| train | 227 | 0.763 | +0.000 |
| tree | 1414 | 0.193 | +0.214 |
| truck | 55 | 0.263 | -0.007 |
| tv | 250 | 0.523 | +0.005 |
| wall | 1338 | 0.198 | +0.270 |
| water | 442 | 0.471 | -0.024 |
| window | 354 | 0.373 | +0.007 |
| wood | 163 | 0.300 | +0.007 |

### Queries removed (all modules)

| Word | OQ removes | OP removes | F removes | F precision (removed on region) | F recall (on-region removed) |
|---|---:|---:|---:|---:|---:|
| aeroplane | 0% | 0% | 30% | 0% | 0% |
| bag | 0% | 2% | 37% | 0% | 55% |
| bed | 0% | 1% | 31% | 0% | 37% |
| bedclothes | 0% | 0% | 26% | 0% | 10% |
| bench | 0% | 0% | 30% | 0% | 40% |
| bicycle | 0% | 0% | 31% | 0% | 88% |
| bird | 0% | 0% | 23% | 0% | 0% |
| boat | 0% | 0% | 25% | 0% | 54% |
| book | 0% | 3% | 38% | 0% | 34% |
| bottle | 0% | 3% | 32% | 0% | 40% |
| building | 3% | 15% | 37% | 3% | 42% |
| bus | 0% | 0% | 33% | 0% | 100% |
| cabinet | 1% | 6% | 32% | 1% | 40% |
| car | 0% | 3% | 38% | 0% | 46% |
| cat | 0% | 0% | 27% | 0% | 0% |
| ceiling | 1% | 8% | 37% | 1% | 50% |
| chair | 0% | 6% | 37% | 0% | 52% |
| cloth | 0% | 1% | 39% | 0% | 46% |
| computer | 0% | 0% | 42% | 0% | 56% |
| cow | 0% | 0% | 12% | 0% | 0% |
| cup | 0% | 2% | 32% | 0% | 56% |
| curtain | 0% | 2% | 33% | 0% | 50% |
| dog | 0% | 0% | 32% | 0% | 0% |
| door | 0% | 6% | 34% | 1% | 42% |
| fence | 1% | 6% | 31% | 1% | 27% |
| floor | 2% | 14% | 36% | 2% | 40% |
| flower | 0% | 1% | 32% | 0% | 41% |
| food | 3% | 11% | 33% | 4% | 41% |
| grass | 1% | 8% | 14% | 2% | 29% |
| ground | 1% | 12% | 30% | 2% | 49% |
| horse | 0% | 0% | 32% | 0% | 0% |
| keyboard | 0% | 1% | 39% | 0% | 20% |
| light | 0% | 5% | 38% | 0% | 28% |
| motorbike | 0% | 0% | 26% | 0% | 12% |
| mountain | 0% | 1% | 13% | 0% | 40% |
| mouse | 0% | 0% | 40% | 0% | 27% |
| person | 0% | 5% | 31% | 0% | 41% |
| plate | 0% | 0% | 23% | 0% | 0% |
| platform | 0% | 0% | 35% | 0% | 58% |
| potted plant | 0% | 2% | 24% | 0% | 41% |
| road | 0% | 3% | 31% | 0% | 45% |
| rock | 0% | 1% | 18% | 0% | 40% |
| sheep | 0% | 0% | 19% | 0% | 0% |
| shelves | 0% | 3% | 38% | 0% | 43% |
| sidewalk | 1% | 10% | 32% | 1% | 44% |
| sign | 0% | 0% | 38% | 0% | 100% |
| sky | 3% | 17% | 30% | 5% | 48% |
| snow | 0% | 0% | 23% | 0% | 31% |
| sofa | 0% | 2% | 30% | 0% | 46% |
| table | 1% | 7% | 36% | 1% | 38% |
| track | 0% | 0% | 30% | 0% | 53% |
| train | 0% | 0% | 36% | 0% | 0% |
| tree | 2% | 19% | 16% | 6% | 40% |
| truck | 0% | 1% | 30% | 0% | 47% |
| tv | 0% | 1% | 37% | 0% | 42% |
| wall | 7% | 42% | 33% | 8% | 36% |
| water | 0% | 1% | 21% | 0% | 50% |
| window | 1% | 9% | 36% | 1% | 31% |
| wood | 0% | 4% | 36% | 0% | 44% |
