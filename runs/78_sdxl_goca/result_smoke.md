# Run 78: GoCA's fixes on SDXL, dev78 (`PLAN.md`)

2 photos, 3 items (3 VOC, 0 COCO). Class-macro mIoU at 0.55 on the 64 x 64 map, no filter. R2 = walk + two re-seeding rounds. Δ vs U60 with the same gate state, paired photo bootstrap.

| Seed | Gate | seed VOC | seed COCO | R2 VOC | R2 COCO | mean | Δ R2 VOC [95%] | Δ R2 COCO [95%] |
|---|---|---:|---:|---:|---:|---:|---|---|
| U60 | none | 0.241 | nan | 0.187 | nan | nan | — | — |
| U60 | gate | 0.417 | nan | 0.367 | nan | nan | — | — |
| U60-Rc | none | 0.166 | nan | 0.135 | nan | nan | -0.052 [-0.082, -0.037] | +nan [+nan, +nan] |
| U60-Rc | gate | 0.382 | nan | 0.314 | nan | nan | -0.053 [-0.072, -0.015] | +nan [+nan, +nan] |
| U60-Rt | none | 0.201 | nan | 0.165 | nan | nan | -0.022 [-0.051, -0.008] | +nan [+nan, +nan] |
| U60-Rt | gate | 0.412 | nan | 0.342 | nan | nan | -0.024 [-0.026, -0.022] | +nan [+nan, +nan] |
| H60 | none | 0.289 | nan | 0.210 | nan | nan | +0.023 [-0.010, +0.088] | +nan [+nan, +nan] |
| H60 | gate | 0.427 | nan | 0.386 | nan | nan | +0.019 [+0.002, +0.053] | +nan [+nan, +nan] |
| G70 | none | 0.286 | nan | 0.262 | nan | nan | +0.075 [+0.006, +0.213] | +nan [+nan, +nan] |
| G70 | gate | 0.446 | nan | 0.390 | nan | nan | +0.024 [+0.003, +0.065] | +nan [+nan, +nan] |
| G70-Rc | none | 0.220 | nan | 0.181 | nan | nan | -0.007 [-0.028, +0.036] | +nan [+nan, +nan] |
| G70-Rc | gate | 0.406 | nan | 0.325 | nan | nan | -0.041 [-0.069, +0.015] | +nan [+nan, +nan] |
| G70-Rt | none | 0.252 | nan | 0.209 | nan | nan | +0.021 [-0.008, +0.080] | +nan [+nan, +nan] |
| G70-Rt | gate | 0.451 | nan | 0.360 | nan | nan | -0.007 [-0.029, +0.038] | +nan [+nan, +nan] |
| G60-Rc | none | 0.220 | nan | 0.187 | nan | nan | -0.001 [-0.018, +0.033] | +nan [+nan, +nan] |
| G60-Rc | gate | 0.432 | nan | 0.340 | nan | nan | -0.026 [-0.047, +0.016] | +nan [+nan, +nan] |

Arms: U60 = run 77's seed (60 low-level blocks, head mean, raw word probability); -Rc / -Rt = GoCA per-pixel rescaling over content-word tokens ('photograph' + the word) / all text tokens (no start, end or padding tokens), with GoCA's 5 x 5 blur; H60 = GoCA head weights only; G70 = GoCA head + layer aggregation over all 70 blocks (G70-Rc = GoCA's SDXL configuration); G60-Rc = the same over the 60 low-level blocks. Gate = run 77's chosen consensus gate (T5) on the seed.
