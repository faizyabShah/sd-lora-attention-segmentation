# Component ladder on all benchmarks, with paper 2 and BRACE (descriptive, owner request)

Class-macro mIoU at 0.55. Steps are paired within one capture (image / photo bootstrap 2000). Generated, current: graph from one t = 100 pass over the image (run 70). Generated, paper 2: generation-time graph (run 66, same images and seeds). Real: run 66 (real photos already use the one-pass graph). BRACE and NERVE on generated come from run 43's regeneration (identical truth masks, images differ by ~0.24/255), so they are not paired with the ladder; no BRACE run exists on the real benchmarks.

## 1. Ladder of the current method (mIoU; step Δ vs the row above [95%])

| | VOC-Sim | COCO-Cap | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|---:|---:|
| cross-attention only (no gate) | 0.590 | 0.455 | 0.338 | 0.191 | 0.339 |
| + self-attention walk | 0.747 (+0.156 [+0.146, +0.166]) | 0.642 (+0.186 [+0.171, +0.202]) | 0.617 (+0.279 [+0.265, +0.291]) | 0.361 (+0.170 [+0.166, +0.179]) | 0.476 (+0.137 [+0.130, +0.147]) |
| + gate | 0.775 (+0.028 [+0.018, +0.038]) | 0.726 (+0.084 [+0.068, +0.101]) | 0.727 (+0.110 [+0.097, +0.124]) | 0.460 (+0.099 [+0.085, +0.104]) | 0.520 (+0.044 [+0.036, +0.052]) |
| + re-seeding | 0.806 (+0.031 [+0.025, +0.036]) | 0.743 (+0.017 [+0.012, +0.023]) | 0.748 (+0.021 [+0.017, +0.025]) | 0.471 (+0.010 [+0.009, +0.011]) | 0.528 (+0.008 [+0.005, +0.011]) |
| + guided filter (= current method) | 0.819 (+0.013 [+0.012, +0.014]) | 0.753 (+0.009 [+0.008, +0.011]) | 0.749 (+0.001 [-0.000, +0.001]) | 0.472 (+0.002 [+0.001, +0.003]) | 0.528 (+0.001 [-0.000, +0.001]) |

## 2. Current method vs paper 2 and BRACE (mIoU)

| | VOC-Sim | COCO-Cap | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|---:|---:|
| **current method** (one-pass graph everywhere) | **0.819** | **0.753** | **0.749** | **0.472** | **0.528** |
| paper 2 now (generation-time graph on generated) | 0.813 | 0.744 | 0.749 | 0.472 | 0.528 |
| paper 2 now, DenseCRF instead of filter | 0.815 | 0.752 | 0.736 | 0.459 | 0.520 |
| paper 2 earlier (gated seed + two-step propagation) | 0.801 | 0.736 | 0.713 | 0.447 | 0.486 |
| BRACE (CA seed + hierarchy + DenseCRF) | 0.832 | 0.708 | — | — | — |
| BRACE without DenseCRF | 0.819 | 0.693 | — | — | — |
| BRACE + gate | 0.845 | 0.753 | — | — | — |
| NERVE (as released) | 0.805 | 0.702 | 0.750 | 0.501 | 0.502 |
| iSeg (as released) | — | — | 0.705 | 0.401 | 0.476 |
| SCLIP | 0.719 | 0.583 | — | — | — |

## 3. Paired differences of the current method [95%]

| | VOC-Sim | COCO-Cap | PASCAL VOC | PASCAL Context | COCO-Object |
|---|---:|---:|---:|---:|---:|
| − paper 2 now | +0.006 [-0.001, +0.013] | +0.009 [-0.002, +0.021] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| − paper 2 earlier | +0.018 [+0.009, +0.027] | +0.017 [+0.007, +0.029] | +0.035 [+0.030, +0.041] | +0.025 [+0.023, +0.028] | +0.042 [+0.037, +0.048] |
| − paper 2 now with DenseCRF | +0.004 [-0.004, +0.011] | +0.001 [-0.011, +0.012] | +0.013 [+0.010, +0.016] | +0.014 [+0.008, +0.023] | +0.009 [+0.007, +0.011] |
