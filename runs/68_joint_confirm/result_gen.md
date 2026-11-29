# Run 68, generated part (descriptive): caption-joint attribution prompt on COCO-Cap

| Subset | Images | R2g (paper 2) | JT | Δ [95%] |
|---|---:|---:|---:|---|
| COCO-Cap, all | 707 | 0.744 | 0.743 | -0.000 [-0.002, +0.001] |
| caption names another VOC class | 208 | 0.722 | 0.705 | -0.016 [-0.025, +0.001] |
| word in prompt | 465 | 0.758 | 0.757 | -0.001 [-0.003, +0.001] |
| word not in prompt | 242 | 0.718 | 0.719 | +0.000 [-0.001, +0.002] |
| with competitors, word in prompt | 141 | 0.765 | 0.754 | -0.011 [-0.023, +0.001] |
| with competitors, word not in prompt | 67 | 0.674 | 0.665 | -0.009 [-0.013, +0.004] |

VOC-Sim: no caption names a second VOC class, so JT = R2g on every image (Δ = 0).
