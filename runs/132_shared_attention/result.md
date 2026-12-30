# Run 132 result: FAILED (exploratory)

The combination on dev 400–600 (in-sample) scored 76.8 vs base 74.8 with bgc.

Fresh VOC train 700–900 (200 images), bgc decoder:

| Variant | Task 2 | Task 1 |
|---|---:|---:|
| base | 77.9 | 76.7 |
| jseed (joint-prompt seed) | 78.5 | 77.8 |
| ms (512 + 768) | 77.4 | 76.1 |
| **jseed_ms (primary)** | **78.2** | **77.4** |

- **Primary:** jseed_ms − base = **+0.3 [−1.2, +1.7]**. Failed.
- **Secondary:**
  - jseed − base: +0.5 [−0.9, +2.0];
  - ms − base: −0.5;
  - with iSeg's background rule, jseed_ms − base: +1.5 [−0.3, +3.1].
- **Joint-prompt seed:** a small positive lean on both decoders and on Task 1 (+1.1), but not significant.
- **Multi-scale:** did not transfer.
