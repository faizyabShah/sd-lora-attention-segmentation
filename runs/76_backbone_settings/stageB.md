# Run 76 stage B: gate at the chosen configuration (dev76, `PLAN.md`)

Class-macro mIoU at 0.55, no filter. Score = mean of VOC and COCO columns. Rule B: higher score; ≤ 0.010 keeps C-low.

| Backbone | configuration | arm | seed VOC / COCO | R2 VOC | R2 COCO | score |
|---|---|---|---|---:|---:|---:|
| sd21 | t50_px512 · r8-16 · up3 | none | 0.399 / 0.391 | 0.660 | 0.588 | 0.624 |
| sd21 | t50_px512 · r8-16 · up3 | C-low | 0.461 / 0.416 | 0.774 | 0.624 | 0.699 |
| sd21 | t50_px512 · r8-16 · up3 | C-all | 0.449 / 0.409 | 0.750 | 0.616 | 0.683 |
| | **chosen (rule B): C-low** | | | | | |
| sdxl | t100_px1024 · low|all · first | none | 0.361 / 0.379 | 0.506 | 0.457 | 0.481 |
| sdxl | t100_px1024 · low|all · first | C-low | 0.406 / 0.250 | 0.491 | 0.279 | 0.385 |
| sdxl | t100_px1024 · low|all · first | C-all | 0.394 / 0.250 | 0.454 | 0.267 | 0.360 |
| | **chosen (rule B): C-low** | | | | | | both gates below none on dev76 |
