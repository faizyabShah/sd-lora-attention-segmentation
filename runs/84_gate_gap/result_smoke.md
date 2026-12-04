# Run 84: why the gate adds less on the 60 held-out COCO classes (`PLAN.md`)

Descriptive diagnosis. Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap (50). The oracle arm reads the ground truth and is a diagnostic bound, never a method. VOC val: 2 items; COCO, VOC classes: 2 items.

## 1. Gate gain and oracle headroom (R2 + filter)

| | VOC val | COCO, VOC classes |
|---|---:|---:|
| no gate | 0.919 | 0.028 |
| gate (method) | 0.895 | 0.144 |
| oracle gate | 0.933 | 0.494 |
| gate − no gate | -0.024 [-0.033, -0.015] | +0.116 [+0.116, +0.116] |
| oracle − no gate | +0.014 [-0.018, +0.045] | +0.466 [+0.466, +0.466] |
| oracle − gate | +0.038 [+0.016, +0.060] | +0.350 [+0.350, +0.350] |
| share of oracle headroom the gate realises | -1.76 | 0.25 |

## 2. Where the ungated seed's mass is, and how the gate separates (class-macro means)

| Quantity | VOC val | COCO, VOC classes |
|---|---:|---:|
| ungated seed: mass on the object | 0.530 | 0.021 |
| ungated seed: mass on other annotated objects | 0.000 | 0.118 |
| ungated seed: mass on background | 0.409 | 0.861 |
| gated seed: mass on the object | 0.627 | 0.034 |
| gated seed: mass on other annotated objects | 0.000 | 0.120 |
| gated seed: mass on background | 0.301 | 0.845 |
| ungated seed AUROC (object vs rest) | 0.925 | 0.753 |
| gated seed AUROC (object vs rest) | 0.960 | 0.902 |
| gate AUROC (object vs rest) | 0.957 | 0.896 |
| gate AUROC (object vs far background) | 0.997 | 0.919 |
| gate mean on the object | 0.716 | 0.572 |
| gate mean on other annotated objects | nan | 0.352 |
| gate mean on background | 0.359 | 0.350 |
| share of off-object seed mass the gate removes | 0.263 | 0.014 |
| share of off-object mass on other annotated objects (ungated) | 0.000 | 0.120 |

## 3. Object size: gate − no gate by area (R2 + filter) [95%]

| Area | VOC val | COCO, VOC classes |
|---|---|---|
| < 5% | — | — |
| 5–20% | — | — |
| ≥ 20% | — | — |

## 4. Profile geometry (run 42 fit, low- and high-resolution modules, class means)

| Quantity | COCO, VOC classes | COCO, other 60 |
|---|---:|---:|
| max cosine, object profile vs negative centroids | 0.956 | 0.952 |
| centroids kept | 4.000 | 3.999 |

## 5. Per class (COCO): what goes with the gate's gain (Spearman across the 80 classes)

| Diagnostic | ρ with gate gain | ρ within the other 60 |
|---|---:|---:|
| oracle headroom | +1.00 | +nan |
| ungated mIoU | -1.00 | +nan |
| median object area | +1.00 | +nan |
| ungated mass on other objects | -1.00 | +nan |
| ungated mass on background | +1.00 | +nan |
| gate AUROC | +1.00 | +nan |
| ungated seed AUROC | -1.00 | +nan |

| Class | VOC | items | gate gain | oracle gain | ungated IoU | median area | mass other obj. | mass background | gate AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| person | yes | 1 | -0.029 | +0.391 | 0.056 | 0.013 | 0.125 | 0.857 | 0.804 |
| chair | yes | 1 | +0.261 | +0.541 | 0.000 | 0.022 | 0.111 | 0.865 | 0.989 |
