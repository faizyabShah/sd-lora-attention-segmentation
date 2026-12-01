# Run 78: GoCA's fixes on SDXL, dev78 (`PLAN.md`)

100 photos, 172 items (69 VOC, 103 COCO). Class-macro mIoU at 0.55 on the 64 x 64 map, no filter. R2 = walk + two re-seeding rounds. Δ vs U60 with the same gate state, paired photo bootstrap.

| Seed | Gate | seed VOC | seed COCO | R2 VOC | R2 COCO | mean | Δ R2 VOC [95%] | Δ R2 COCO [95%] |
|---|---|---:|---:|---:|---:|---:|---|---|
| U60 | none | 0.453 | 0.354 | 0.602 | 0.428 | 0.515 | — | — |
| U60 | gate | 0.553 | 0.423 | 0.734 | 0.507 | 0.620 | — | — |
| U60-Rc | none | 0.558 | 0.370 | 0.592 | 0.386 | 0.489 | -0.011 [-0.045, +0.023] | -0.042 [-0.070, -0.016] |
| U60-Rc | gate | 0.635 | 0.460 | 0.727 | 0.471 | 0.599 | -0.006 [-0.028, +0.005] | -0.035 [-0.050, -0.012] |
| U60-Rt | none | 0.519 | 0.372 | 0.603 | 0.405 | 0.504 | +0.000 [-0.026, +0.021] | -0.023 [-0.045, -0.000] |
| U60-Rt | gate | 0.597 | 0.455 | 0.723 | 0.506 | 0.615 | -0.011 [-0.030, -0.001] | -0.001 [-0.016, +0.012] |
| H60 | none | 0.436 | 0.379 | 0.591 | 0.448 | 0.519 | -0.011 [-0.027, +0.040] | +0.020 [+0.000, +0.037] |
| H60 | gate | 0.497 | 0.415 | 0.740 | 0.531 | 0.636 | +0.007 [-0.011, +0.028] | +0.025 [+0.002, +0.041] |
| G70 | none | 0.412 | 0.363 | 0.589 | 0.425 | 0.507 | -0.013 [-0.041, +0.040] | -0.003 [-0.027, +0.022] |
| G70 | gate | 0.473 | 0.404 | 0.730 | 0.518 | 0.624 | -0.004 [-0.021, +0.025] | +0.011 [-0.013, +0.031] |
| G70-Rc | none | 0.543 | 0.383 | 0.617 | 0.399 | 0.508 | +0.014 [-0.011, +0.045] | -0.029 [-0.054, -0.006] |
| G70-Rc | gate | 0.601 | 0.457 | 0.726 | 0.491 | 0.609 | -0.008 [-0.022, +0.015] | -0.015 [-0.042, +0.019] |
| G70-Rt | none | 0.484 | 0.394 | 0.604 | 0.421 | 0.513 | +0.002 [-0.021, +0.055] | -0.007 [-0.035, +0.015] |
| G70-Rt | gate | 0.540 | 0.442 | 0.721 | 0.501 | 0.611 | -0.013 [-0.034, +0.020] | -0.005 [-0.034, +0.022] |
| G60-Rc | none | 0.549 | 0.384 | 0.619 | 0.405 | 0.512 | +0.016 [-0.011, +0.048] | -0.023 [-0.047, +0.001] |
| G60-Rc | gate | 0.604 | 0.457 | 0.724 | 0.493 | 0.608 | -0.009 [-0.024, +0.013] | -0.014 [-0.042, +0.017] |

Arms: U60 = run 77's seed (60 low-level blocks, head mean, raw word probability); -Rc / -Rt = GoCA per-pixel rescaling over content-word tokens ('photograph' + the word) / all text tokens (no start, end or padding tokens), with GoCA's 5 x 5 blur; H60 = GoCA head weights only; G70 = GoCA head + layer aggregation over all 70 blocks (G70-Rc = GoCA's SDXL configuration); G60-Rc = the same over the 60 low-level blocks. Gate = run 77's chosen consensus gate (T5) on the seed.
