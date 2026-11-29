# Run 67: why iSeg with given classes beats us on real photos (exploratory, in-sample)

Development photos only: run 59's dev + conf + conf2 (240 photos, 643 items; 555 items are in photos with ≥ 2 dev classes).
Reference R2g = paper 2's method (re-seeding + guided filter), 0.550. GPUs: erdos / wald / neumann V100s (renyi was taken by another user).
"Tags given" means the photo's other dev classes are used as competing words. That is the information iSeg's "class given" row uses: image-level labels, no masks. It is not label-free and must be reported as a separate setting.

## Where iSeg's edge comes from (lab 16, iSeg as released, SD 2.1, same items)

| | mIoU | Δ vs ours [95%] | small | not small |
|---|---:|---|---:|---:|
| ours R2g | 0.550 | — | | |
| iSeg, all true classes in one prompt | 0.568 | +0.018 [−0.010, +0.039] | +0.066 | −0.029 |
| iSeg, queried class only | 0.500 | −0.050 [−0.074, −0.029] | −0.051 | −0.069 |

- iSeg's attention machinery on its own is worse than ours. Its edge is the competition between the true class words in one prompt, which helps small objects and hurts large ones.
- Generated lab subset, iSeg single vs ours: VOC-Sim +0.012 [−0.035, +0.064]; COCO-Cap −0.061 [−0.095, −0.006].

## Competition in our pipeline

| Lab | Read-out | Δ vs R2g [95%] | small | not small |
|---|---|---|---:|---:|
| 15 | hard argmax between separately min-maxed maps | −0.078 | −0.014 | −0.118 |
| 15 | competitive re-seeding (K5) | +0.008 [−0.002, +0.017] | +0.041 | −0.013 |
| 17 | joint softmax rebuilt from separate passes (odds) | +0.005 [+0.002, +0.009] | +0.003 | +0.006 |
| **18** | **real joint prompt, "A photograph of a c1 and a c2 …" (JT)** | **+0.013 [+0.003, +0.026]** | +0.027 | +0.001 |
| 18 | JT + " and other object and background" | +0.012 | +0.027 | +0.001 |
| 18 | JT + hard argmax on the common scale | −0.079 | −0.007 | −0.150 |
| 18 | single class + background words (label-free) | +0.001 [−0.002, +0.004] | | |
| 19 | JT + explicit suppression (subtract, share, margin, K5) | −0.014 … +0.013 | +0.02 … +0.06 | −0.06 … +0.00 |

JT on dev is 0.563, against iSeg-given's 0.568.

Every explicit suppression trades small-object gain for large-object loss (as in run 51). Competition through the cross-attention softmax of a joint prompt is the only form that helps without hurting large objects.

## Not settled

- Everything above is in-sample and adaptive.
- JT needs confirmation on fresh photos: conf4 is drawn and uncaptured.
- JT then needs a joint pass plus gates and graphs on the real benchmarks, reported as a "classes given" row next to iSeg's.
- Generated images: VOC-Sim prompts name one class (0 images with competitors). COCO-Cap captions name another VOC class in 208 of 707 images, so a caption-based (label-free) joint prompt could act on at most 29% of COCO-Cap. Untested.
