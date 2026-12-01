# Run 76 stage B: gate at the chosen configuration (dev76, `PLAN.md`)

Class-macro mIoU at 0.55, no filter. Score = mean of VOC and COCO columns. Rule B: higher score; ≤ 0.010 keeps C-low.

| Backbone | configuration | arm | seed VOC / COCO | R2 VOC | R2 COCO | score |
|---|---|---|---|---:|---:|---:|
| sd21 | t50_px512 · r8-16 · up3 | none | 0.554 / nan | 0.957 | nan | nan |
| sd21 | t50_px512 · r8-16 · up3 | C-low | 0.548 / nan | 0.832 | nan | nan |
| sd21 | t50_px512 · r8-16 · up3 | C-all | 0.545 / nan | 0.952 | nan | nan |
| | **chosen (rule B): C-low** | | | | | |
| sdxl | t100_px1024 · low|all · first | none | 0.733 / nan | 0.954 | nan | nan |
| sdxl | t100_px1024 · low|all · first | C-low | 0.611 / nan | 0.799 | nan | nan |
| sdxl | t100_px1024 · low|all · first | C-all | 0.494 / nan | 0.642 | nan | nan |
| | **chosen (rule B): C-low** | | | | | |
