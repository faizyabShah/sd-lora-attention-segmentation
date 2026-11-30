# Run 71: BRACE's hierarchy with the gate, one capture, all five benchmarks (`PLAN.md`)

Class-macro mIoU at 0.55; paired photo / image bootstrap (20). Every row of a column comes from the same capture. VOC-Sim: 2 items; PASCAL VOC: 2 items. One-pass SA = the t = 100 pass over the image (real photos always; generated: run 70's recipe). Generation-time SA = the 11 recorded generation calls (BRACE as published; generated only).

## 1. mIoU

| | VOC-Sim | PASCAL VOC |
|---|---:|---:|
| current method: gate + walk + re-seeding + filter | 0.941 | 0.895 |
| current, DenseCRF instead of filter | 0.961 | 0.835 |
| gate + walk (one walk) | 0.871 | 0.889 |
| gate + re-seeding (raw) | 0.895 | 0.894 |
| gate + hierarchy, one-pass SA (raw) | 0.894 | 0.850 |
| gate + hierarchy, one-pass SA + filter | 0.937 | 0.852 |
| gate + hierarchy, one-pass SA + DenseCRF | 0.966 | 0.826 |
| gate + hierarchy, generation-time SA (raw) | 0.885 | — |
| gate + hierarchy, generation-time SA + DenseCRF | 0.948 | — |
| **BRACE** (SA-weighted seed, hierarchy, DenseCRF) | 0.945 | 0.753 |
| **BRACE + gate** | 0.945 | 0.817 |
| SA-weighted seed + gate, current propagation + filter | 0.935 | 0.886 |
| no gate: current propagation + filter | 0.945 | 0.919 |

## 2. Differences [95%]

| | VOC-Sim | PASCAL VOC |
|---|---:|---:|
| 1. BRACE + gate − current | +0.004 [-0.021, +0.055] | -0.078 [-0.093, -0.063] |
| 2. BRACE − current | +0.004 [-0.022, +0.055] | -0.142 [-0.146, -0.137] |
| 3a. hierarchy − one walk (gate, raw, one-pass SA) | +0.022 [-0.060, +0.068] | -0.038 [-0.039, -0.038] |
| 3b. hierarchy − re-seeding (gate, raw, one-pass SA) | -0.001 [-0.009, +0.005] | -0.044 [-0.047, -0.040] |
| 3c. hierarchy + DenseCRF − current | +0.024 [+0.003, +0.066] | -0.069 [-0.078, -0.060] |
| 3d. generation-time − one-pass hierarchy (raw) | -0.009 [-0.017, +0.006] | — |
| 4. SA-weighted − uniform seed (current propagation + filter) | -0.006 [-0.006, -0.005] | -0.010 [-0.018, -0.001] |
| 5. DenseCRF − filter on the hierarchy | +0.028 [-0.002, +0.082] | -0.025 [-0.027, -0.024] |

## 3. Contrast 1 by size (BRACE + gate − current)

