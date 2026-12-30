# Run 131 result (interim: VOC val and COCO; Context running)

Standard multi-class mIoU (classes + background); both methods get each image's primary class list.

| Set | iSeg (SD 2.1, released) | ours K=1 bgc | **ours K=8 bgc (primary)** | difference [95% CI] |
|---|---:|---:|---:|---|
| VOC val (1,409) | 76.6 | 77.2 | **78.0** | +1.4 [−0.1, +2.9] |
| COCO (4,571) | 52.1 | 51.6 | **52.3** | +0.1 [−1.3, +1.2] |

**Paper task (Task 1):**

| Set | ours | iSeg |
|---|---:|---:|
| VOC val | 77.1 | 76.2 |
| COCO | 50.8 | 52.3 |

**Status:** neither set passes the committed CI-above-0 bar yet; Context is still running. On these two sets we are level with iSeg, not past it.

## Side research (VOC train, exploratory)

- **Run 132 (failed):** joint-prompt seed × multi-scale.
- **Run 133:** multi-class DenseCRF on the final maps adds at most +0.5 on dev, so it was not pursued.
