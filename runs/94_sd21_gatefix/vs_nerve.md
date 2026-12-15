# SD 1.5 NEGATE, run 94 settings (adopted, protocol 144) vs paper settings vs NERVE (descriptive)

Same items. NERVE as released (SD 2.1-base, own binarisation; runs 43 / 44 scores). Class-macro mIoU; NEGATE at 0.55 with the guided filter; paired photo / image bootstrap (2000). Generated truth checked identical to run 43's. Script: vs_nerve.py.

| Set (items with NERVE / all) | NEGATE new | NEGATE before | NERVE | new − before | new − NERVE | before − NERVE |
|---|---:|---:|---:|---|---|---|
| PASCAL VOC (1947/1947) | 0.753 | 0.749 | 0.750 | +0.004 [-0.001, +0.010] | +0.003 [-0.011, +0.020] | -0.001 [-0.016, +0.015] |
| PASCAL Context (22691/22691) | 0.507 | 0.471 | 0.501 | +0.036 [+0.033, +0.039] | +0.006 [-0.004, +0.023] | -0.030 [-0.040, -0.013] |
| PASCAL Context: 20 VOC classes (7925/22691) | 0.704 | 0.692 | 0.632 | +0.012 [+0.009, +0.015] | +0.071 [+0.062, +0.081] | +0.060 [+0.050, +0.070] |
| PASCAL Context: other classes (14766/22691) | 0.406 | 0.358 | 0.433 | +0.049 [+0.044, +0.054] | -0.027 [-0.041, -0.002] | -0.076 [-0.091, -0.050] |
| COCO-Object (9816/9816) | 0.532 | 0.528 | 0.502 | +0.004 [-0.000, +0.009] | +0.030 [+0.017, +0.048] | +0.025 [+0.012, +0.044] |
| COCO-Object: 20 VOC classes (5414/9816) | 0.610 | 0.600 | 0.533 | +0.010 [+0.005, +0.014] | +0.077 [+0.063, +0.091] | +0.067 [+0.053, +0.082] |
| COCO-Object: other classes (4402/9816) | 0.506 | 0.504 | 0.492 | +0.003 [-0.003, +0.009] | +0.014 [-0.001, +0.038] | +0.012 [-0.005, +0.036] |
| COCO-Object: 30 held-out classes (2152/9816) | 0.508 | 0.513 | 0.480 | -0.006 [-0.015, +0.004] | +0.027 [+0.003, +0.058] | +0.033 [+0.007, +0.064] |
| VOC-Sim (490/490) | 0.812 | 0.799 | 0.805 | +0.013 [+0.003, +0.023] | +0.006 [-0.009, +0.022] | -0.007 [-0.026, +0.013] |
| COCO-Cap (707/707) | 0.738 | 0.735 | 0.702 | +0.003 [-0.005, +0.011] | +0.036 [+0.013, +0.061] | +0.033 [+0.010, +0.058] |
