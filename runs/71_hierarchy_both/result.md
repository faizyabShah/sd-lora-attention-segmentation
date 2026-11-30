# Run 71: BRACE's hierarchy with the gate, one capture, all five benchmarks (`PLAN.md`)

Class-macro mIoU at 0.55; paired photo / image bootstrap (2000). Every row of a column comes from the same capture. VOC-Sim: 490 items; COCO-Cap: 707 items; PASCAL VOC: 1947 items; PASCAL Context: 22691 items; COCO-Object: 9816 items. One-pass SA = the t = 100 pass over the image (real photos always; generated: run 70's recipe). Generation-time SA = the 11 recorded generation calls (BRACE as published; generated only).

## 1. mIoU

| | VOC-Sim | COCO-Cap | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|---:|---:|
| current method: gate + walk + re-seeding + filter | 0.818 | 0.753 | 0.749 | 0.472 | 0.528 |
| current, DenseCRF instead of filter | 0.817 | 0.754 | 0.736 | 0.459 | 0.520 |
| gate + walk (one walk) | 0.775 | 0.726 | 0.727 | 0.460 | 0.520 |
| gate + re-seeding (raw) | 0.805 | 0.744 | 0.748 | 0.471 | 0.528 |
| gate + hierarchy, one-pass SA (raw) | 0.826 | 0.741 | 0.680 | 0.399 | 0.417 |
| gate + hierarchy, one-pass SA + filter | 0.837 | 0.743 | 0.674 | 0.397 | 0.411 |
| gate + hierarchy, one-pass SA + DenseCRF | 0.841 | 0.756 | 0.680 | 0.400 | 0.417 |
| gate + hierarchy, generation-time SA (raw) | 0.828 | 0.732 | — | — | — |
| gate + hierarchy, generation-time SA + DenseCRF | 0.842 | 0.747 | — | — | — |
| **BRACE** (SA-weighted seed, hierarchy, DenseCRF) | 0.832 | 0.708 | 0.636 | 0.362 | 0.394 |
| **BRACE + gate** | 0.845 | 0.753 | 0.690 | 0.412 | 0.427 |
| SA-weighted seed + gate, current propagation + filter | 0.809 | 0.748 | 0.744 | 0.477 | 0.539 |
| no gate: current propagation + filter | 0.786 | 0.671 | 0.650 | 0.378 | 0.489 |

## 2. Differences [95%]

| | VOC-Sim | COCO-Cap | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|---:|---:|
| 1. BRACE + gate − current | +0.027 [+0.017, +0.039] | -0.000 [-0.021, +0.020] | -0.058 [-0.071, -0.046] | -0.060 [-0.067, -0.049] | -0.102 [-0.109, -0.092] |
| 2. BRACE − current | +0.015 [+0.002, +0.028] | -0.045 [-0.068, -0.022] | -0.113 [-0.128, -0.097] | -0.110 [-0.115, -0.096] | -0.134 [-0.142, -0.123] |
| 3a. hierarchy − one walk (gate, raw, one-pass SA) | +0.051 [+0.041, +0.062] | +0.014 [-0.008, +0.035] | -0.047 [-0.062, -0.035] | -0.061 [-0.067, -0.048] | -0.103 [-0.112, -0.093] |
| 3b. hierarchy − re-seeding (gate, raw, one-pass SA) | +0.021 [+0.012, +0.031] | -0.003 [-0.024, +0.015] | -0.068 [-0.081, -0.056] | -0.071 [-0.077, -0.059] | -0.111 [-0.120, -0.102] |
| 3c. hierarchy + DenseCRF − current | +0.024 [+0.015, +0.033] | +0.003 [-0.018, +0.023] | -0.069 [-0.082, -0.057] | -0.072 [-0.079, -0.060] | -0.112 [-0.120, -0.102] |
| 3d. generation-time − one-pass hierarchy (raw) | +0.002 [-0.002, +0.006] | -0.009 [-0.015, -0.003] | — | — | — |
| 4. SA-weighted − uniform seed (current propagation + filter) | -0.009 [-0.014, -0.002] | -0.005 [-0.013, +0.003] | -0.004 [-0.010, +0.001] | +0.005 [+0.003, +0.007] | +0.010 [+0.006, +0.014] |
| 5. DenseCRF − filter on the hierarchy | +0.004 [+0.002, +0.007] | +0.013 [+0.011, +0.016] | +0.005 [+0.003, +0.008] | +0.003 [+0.002, +0.004] | +0.005 [+0.004, +0.007] |

## 3. Contrast 1 by size (BRACE + gate − current)

- VOC-Sim, not small (486): +0.028 [+0.017, +0.039]
- COCO-Cap, small (75): -0.144 [-0.221, -0.087]
- COCO-Cap, not small (632): +0.021 [+0.002, +0.038]
- PASCAL VOC, small (454): -0.233 [-0.259, -0.189]
- PASCAL VOC, not small (1493): -0.023 [-0.035, -0.011]
- PASCAL Context, small (5506): -0.100 [-0.111, -0.087]
- PASCAL Context, not small (17185): -0.026 [-0.031, -0.020]
- COCO-Object, small (3682): -0.138 [-0.153, -0.128]
- COCO-Object, not small (6134): -0.041 [-0.054, -0.031]
