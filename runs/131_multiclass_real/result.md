# Run 131 result: FAILED (VOC +1.4 n.s., COCO +0.1, Context −9.6)

Standard multi-class mIoU (classes + background); both methods get each image's primary class list.

| Set | iSeg (SD 2.1, released) | ours K=1 bgc | **ours K=8 bgc (primary)** | difference [95% CI] |
|---|---:|---:|---:|---|
| VOC val (1,409) | 76.6 | 77.2 | **78.0** | +1.4 [−0.1, +2.9] |
| COCO (4,571) | 52.1 | 51.6 | **52.3** | +0.1 [−1.3, +1.2] |
| Context (5,104) | 50.8 | 41.1 | **41.1** | **−9.6 [−10.5, −8.7]** |

**Paper task (Task 1):**

| Set | ours | iSeg |
|---|---:|---:|
| VOC val | 77.1 | 76.2 |
| COCO | 50.8 | 52.3 |
| Context | 40.6 | 49.8 |

**Status: FAILED.** No set passes the committed CI-above-0 bar.
- We are level with iSeg on VOC and COCO, and far behind on Context.
- **Context, descriptive:** the isg decoder recovers half the gap (K8 isg 46.0, −4.7 [−5.6, −3.9]).
- **Likely cause:** Context's 59 classes include stuff (sky, grass, wall, road). Our background seed (1 − max gate) competes with stuff classes that cover most of the image. Noise draws add nothing on Context.

## Side research (VOC train, exploratory)

- **Run 132 (failed):** joint-prompt seed × multi-scale.
- **Run 133:** multi-class DenseCRF on the final maps adds at most +0.5 on dev, so it was not pursued.
