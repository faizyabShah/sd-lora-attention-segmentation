# Run 90: contamination of the gate's negatives (`PLAN.md`)

## Part 1: measurement (descriptive)

Negatives = the word's top-1% queries in its negative photos (captions without the word). On region = the word's COCO-Stuff region covers ≥ 50% of the query cell. Chance = share of cells on region in the same photos and modules.

| Context word | profile source | negative photos | photos containing region | negative queries on region | chance | ratio | positive queries on region |
|---|---|---:|---:|---:|---:|---:|---:|
| aeroplane | run 42 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| bed | run 42 | — | — | — | — | — | — |
| bench | run 42 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| bicycle | run 42 | — | — | — | — | — | — |
| bird | run 42 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| boat | run 42 | — | — | — | — | — | — |
| book | run 42 | — | — | — | — | — | — |
| bottle | run 42 | — | — | — | — | — | — |
| bus | run 42 | 2 | 0% | 0.0% | 0.0% | nan× | nan% |
| car | run 42 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| cat | run 42 | — | — | — | — | — | — |
| chair | run 42 | — | — | — | — | — | — |
| cow | run 42 | — | — | — | — | — | — |
| cup | run 42 | — | — | — | — | — | — |
| dog | run 42 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| horse | run 42 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| keyboard | run 42 | — | — | — | — | — | — |
| motorbike | run 42 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| mouse | run 42 | — | — | — | — | — | — |
| person | run 42 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| potted plant | run 42 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| sheep | run 42 | — | — | — | — | — | — |
| sofa | run 42 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| train | run 42 | — | — | — | — | — | — |
| truck | run 42 | — | — | — | — | — | — |
| tv | run 42 | 2 | 0% | 0.0% | 0.0% | nan× | nan% |
| bag | run 44 | — | — | — | — | — | — |
| bedclothes | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| building | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| cabinet | run 44 | — | — | — | — | — | — |
| ceiling | run 44 | 2 | 0% | 0.0% | 0.0% | nan× | nan% |
| cloth | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| computer | run 44 | — | — | — | — | — | — |
| curtain | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| dining table | run 44 | 2 | 0% | 0.0% | 0.0% | nan× | nan% |
| door | run 44 | — | — | — | — | — | — |
| fence | run 44 | 2 | 0% | 0.0% | 0.3% | 0.0× | nan% |
| floor | run 44 | — | — | — | — | — | — |
| flower | run 44 | — | — | — | — | — | — |
| food | run 44 | — | — | — | — | — | — |
| grass | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| ground | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | 0% |
| light | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| mountain | run 44 | 2 | 0% | 0.0% | 0.0% | nan× | nan% |
| plate | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| platform | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| road | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| rock | run 44 | 2 | 0% | 0.0% | 0.0% | nan× | nan% |
| shelves | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| sidewalk | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| sign | run 44 | 2 | 0% | 0.0% | 0.0% | nan× | nan% |
| sky | run 44 | — | — | — | — | — | — |
| snow | run 44 | 3 | 0% | 0.0% | 0.0% | nan× | nan% |
| track | run 44 | 2 | 0% | 0.0% | 0.0% | nan× | nan% |
| tree | run 44 | 3 | 33% | 0.5% | 1.0% | 0.4× | nan% |
| wall | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | nan% |
| water | run 44 | 1 | 0% | 0.0% | 0.0% | nan× | 18% |
| window | run 44 | — | — | — | — | — | — |
| wood | run 44 | 2 | 0% | 0.0% | 0.0% | nan× | nan% |

- Pooled, run 44's words (mostly stuff): photos containing region 3%; negative queries on region 0.0%.

- Pooled, COCO-word Context classes: photos containing region 0%; negative queries on region 0.0%.
- Control, all 80 COCO words (run 42): photos containing the object 0%; negative queries on the object 0.0%.

## Part 2: Context train (4 items, 1 photos), class-macro mIoU at 0.55 after R2 + edge-aware filter

| Arm | mIoU | Δ vs L [95%] |
|---|---:|---|
| u- | 0.315 | -0.159 [-0.159, -0.159] |
| L (method) | 0.474 | — |
| N | 0.364 | -0.110 [-0.110, -0.110] |
| OQ | 0.364 | -0.110 [-0.110, -0.110] |
| OP | 0.364 | -0.110 [-0.110, -0.110] |
| F | 0.364 | -0.110 [-0.110, -0.110] |

### Rules (pre-registered)

1. Check Δ(N − L) within ±0.003: -0.1098 → **FAILS** (centroids N vs method max |diff| 0.0e+00).
2. Better oracle: **OQ**, Δ -0.110 [-0.110, -0.110] → **below +0.010: contamination does not cost measurable accuracy; run 90 closes.**
3. Label-free F: Δ -0.110 [-0.110, -0.110] → not taken further (rule 2); descriptive.

**run 44's 33 words** (2 items): L 0.425; u- -0.023 [-0.023, -0.023]; N -0.028 [-0.028, -0.028]; OQ -0.028 [-0.028, -0.028]; OP -0.028 [-0.028, -0.028]; F -0.028 [-0.028, -0.028]

**the 26 COCO-word classes** (2 items): L 0.523; u- -0.295 [-0.295, -0.295]; N -0.192 [-0.192, -0.192]; OQ -0.192 [-0.192, -0.192]; OP -0.192 [-0.192, -0.192]; F -0.192 [-0.192, -0.192]

### Per class, OQ − L (descriptive)

| Class | items | L | OQ − L |
|---|---:|---:|---:|
| fence | 1 | 0.836 | -0.056 |
| horse | 1 | 0.779 | -0.192 |
| person | 1 | 0.268 | -0.191 |
| sky | 1 | 0.013 | +0.000 |

### Queries removed (all modules)

| Word | OQ removes | OP removes | F removes | F precision (removed on region) | F recall (on-region removed) |
|---|---:|---:|---:|---:|---:|
| aeroplane | 0% | 0% | 0% | 0% | 0% |
| bedclothes | 0% | 0% | 0% | 0% | 0% |
| bench | 0% | 0% | 0% | 0% | 0% |
| bird | 0% | 0% | 0% | 0% | 0% |
| building | 0% | 0% | 0% | 0% | 0% |
| bus | 0% | 0% | 0% | 0% | 0% |
| car | 0% | 0% | 0% | 0% | 0% |
| ceiling | 0% | 0% | 0% | 0% | 0% |
| cloth | 0% | 0% | 0% | 0% | 0% |
| curtain | 0% | 0% | 0% | 0% | 0% |
| dog | 0% | 0% | 0% | 0% | 0% |
| fence | 0% | 0% | 0% | 0% | 0% |
| grass | 0% | 0% | 0% | 0% | 0% |
| ground | 0% | 0% | 24% | 0% | 0% |
| horse | 0% | 0% | 0% | 0% | 0% |
| light | 0% | 0% | 0% | 0% | 0% |
| motorbike | 0% | 0% | 0% | 0% | 0% |
| mountain | 0% | 0% | 0% | 0% | 0% |
| person | 0% | 0% | 0% | 0% | 0% |
| plate | 0% | 0% | 0% | 0% | 0% |
| platform | 0% | 0% | 0% | 0% | 0% |
| potted plant | 0% | 0% | 0% | 0% | 0% |
| road | 0% | 0% | 0% | 0% | 0% |
| rock | 0% | 0% | 0% | 0% | 0% |
| shelves | 0% | 0% | 0% | 0% | 0% |
| sidewalk | 0% | 0% | 0% | 0% | 0% |
| sign | 0% | 0% | 0% | 0% | 0% |
| snow | 0% | 0% | 0% | 0% | 0% |
| sofa | 0% | 0% | 0% | 0% | 0% |
| table | 0% | 0% | 0% | 0% | 0% |
| track | 0% | 0% | 0% | 0% | 0% |
| tree | 0% | 33% | 0% | 0% | 0% |
| tv | 0% | 0% | 0% | 0% | 0% |
| wall | 0% | 0% | 0% | 0% | 0% |
| water | 0% | 0% | 39% | 0% | 0% |
| wood | 0% | 0% | 0% | 0% | 0% |
