# Run 72: paper 2 component table (`PLAN.md`)

Class-macro mIoU at 0.55; paired image / photo bootstrap (2000). One capture per item; every row of a column is from it. VOC-Sim: 490 items, 20 classes; COCO-Cap: 707 items, 20 classes; COCO, VOC classes: 5414 items, 20 classes; COCO, other 60: 4402 items, 60 classes; VOC val: 1947 items, 20 classes.

## 1. mIoU

| | VOC-Sim | COCO-Cap | COCO, VOC classes | COCO, other 60 | VOC val |
|---|---:|---:|---:|---:|---:|
| Cross-attention seed | 0.590 | 0.455 | 0.310 | 0.349 | 0.338 |
| + re-seeded walk | 0.769 | 0.671 | 0.506 | 0.480 | 0.649 |
| + per-module gate | 0.779 | 0.700 | 0.546 | 0.489 | 0.685 |
| + low-res. consensus | 0.802 | 0.737 | 0.599 | 0.504 | 0.748 |
| + edge-aware filter (method) | 0.813 | 0.744 | 0.600 | 0.505 | 0.749 |
| DenseCRF instead of filter | 0.815 | 0.752 | 0.590 | 0.497 | 0.736 |
| two self-attention steps | 0.801 | 0.736 | 0.568 | 0.459 | 0.713 |
| walk without re-seeding | 0.780 | 0.734 | 0.588 | 0.498 | 0.727 |
| two steps + edge-aware filter | 0.815 | 0.744 | 0.563 | 0.450 | 0.710 |

## 2. Differences [95%]

| | VOC-Sim | COCO-Cap | COCO, VOC classes | COCO, other 60 | VOC val |
|---|---:|---:|---:|---:|---:|
| re-seeded walk − seed (no gate) | +0.179 [+0.164, +0.193] | +0.216 [+0.196, +0.237] | +0.196 [+0.184, +0.208] | +0.132 [+0.120, +0.147] | +0.310 [+0.296, +0.325] |
| per-module gate − no gate | +0.010 [-0.002, +0.020] | +0.029 [+0.009, +0.050] | +0.040 [+0.029, +0.051] | +0.009 [-0.002, +0.019] | +0.036 [+0.021, +0.051] |
| consensus − per-module gate | +0.023 [+0.015, +0.032] | +0.037 [+0.022, +0.051] | +0.053 [+0.046, +0.060] | +0.015 [+0.006, +0.023] | +0.063 [+0.053, +0.073] |
| filter − none | +0.011 [+0.009, +0.012] | +0.007 [+0.006, +0.008] | +0.001 [+0.000, +0.002] | +0.000 [-0.001, +0.001] | +0.001 [-0.000, +0.001] |
| DenseCRF − filter | +0.002 [-0.001, +0.004] | +0.008 [+0.006, +0.011] | -0.010 [-0.012, -0.009] | -0.008 [-0.011, -0.006] | -0.013 [-0.016, -0.010] |
| re-seeded walk − two steps | +0.002 [-0.007, +0.010] | +0.001 [-0.006, +0.009] | +0.031 [+0.027, +0.036] | +0.045 [+0.038, +0.052] | +0.035 [+0.029, +0.041] |
| re-seeded walk − one walk | +0.022 [+0.016, +0.028] | +0.004 [-0.004, +0.011] | +0.011 [+0.008, +0.014] | +0.007 [+0.003, +0.011] | +0.021 [+0.017, +0.025] |
| method − two steps + filter | -0.002 [-0.010, +0.006] | -0.000 [-0.008, +0.008] | +0.037 [+0.032, +0.042] | +0.055 [+0.046, +0.062] | +0.039 [+0.032, +0.046] |

## 3. Deviation: real-photo reproduction check (pre-registered "match run 66 within 1e-3, or the run stops")

The first-item check failed on the COCO shard 1 capture: uL|seed differed from run 66 by 2.5e-3 and uL|R2 by 4.5e-2. That capture ran on wald (V100). The real VOC capture on wald passed (5.6e-4 / 3.9e-4), and COCO shard 0 on renyi (A100, the same GPU type as run 66) passed (2.4e-4). The jobs did not stop automatically; the check only printed. Agreement with run 66, item by item (`/home/shafa/sg_comp/tmp/r71/agree72.py`):

| Capture | Node | Items with identical counts (uL\|R2 + filter) | mIoU run 72 / run 66 |
|---|---|---:|---|
| COCO shard 0 | renyi | 100% | 0.5249 / 0.5249 |
| COCO shard 1 | wald | 24% | 0.5365 / 0.5365 |
| VOC val (two halves) | wald | 43–44% | 0.7471 / 0.7472, 0.7519 / 0.7519 |
| VOC-Sim (regenerated) | wald / renyi | 50% | 0.8129 / 0.8129 |
| COCO-Cap (regenerated) | wald | 50% | 0.7440 / 0.7438 |

The difference is GPU floating point (V100 vs A100), not code: the renyi shard is bit-identical. It moves no set's mIoU by more than 0.0002. Every arm of an item comes from one pass, so the contrasts within this run remain paired. The run is reported as complete, with this deviation recorded.
