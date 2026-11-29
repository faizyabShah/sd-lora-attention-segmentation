# Run 65 summary (exploratory, in-sample; renyi only)

Data:
- **Real:** 240 development photos (643 items).
- **Generated:** the 140-image H1 lab subset.
- **Reference:** V0, paper 2's method (real 0.509, VOC-Sim 0.796, COCO-Cap 0.762).

| Lab | Tested | Outcome (Δ vs V0) |
|---|---|---|
| 11 | gate as walk barrier, gate-weighted graph, Otsu, guided filter, CRF on re-seeding | **guided filter on the re-seeded map is the first read-out at or above V0 in both domains**; CRF helps generated but costs real small objects; gate barriers help VOC-Sim and hurt COCO-Cap |
| 12 | re-seeding refinements (convergence, gated mask, soft gate restart, add-only, mean of rounds) | all within ±0.005 of two rounds |
| 13 | guided-filter grid; the filter on V0 and D1 as controls | plateau at radius 1–2%, eps-insensitive; the filter alone lifts V0 on generated images by +0.005 (interval above 0), so re-seeding by itself is level with V0 there |
| 14 | gate exponent γ in the seed; threshold sweep | 0.55 is the shared optimum for re-seeding + filter (V0 prefers 0.45–0.5 on generated images); γ 1.5 ≈ γ 1 (real +0.002, COCO-Cap +0.010, VOC-Sim −0.009) |

## Best both-domain read-out: R2g

R2g = re-seeding (2 rounds) + guided filter (gray guide, radius 2% of the short side, eps 1e-3), γ 1, threshold 0.55.

| Set | Δ vs V0 [95%] | Notes |
|---|---|---|
| Real | +0.041 [+0.031, +0.051] | small +0.035, not small +0.044 |
| VOC-Sim | +0.012 [−0.009, +0.033] | |
| COCO-Cap | +0.006 [−0.007, +0.019] | |

**Decomposition:**
- **Re-seeding:** about +0.04 on real photos and level on generated images.
- **Filter:** about +0.005 on generated images and level on real photos.
