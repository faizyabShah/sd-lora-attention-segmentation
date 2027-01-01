# Run 144 result: nothing selected (no arm reaches +0.3 on every pooled dev set)

Gain over `cur` (gm10), mIoU isg, pooled dev: Context 800, VOC 364, COCO 800 photos (`dev.txt`).

| Arm | Context | VOC | COCO | min |
|---|---|---|---|---|
| LcPg8 (reference) | +3.0 [+2.3, +3.7] | +0.1 | +0.2 | +0.1 |
| CW confusion-weighted (raw reference pixels) | +1.8 [+1.4, +2.3] | +0.3 [−0.2, +0.9] | +0.2 [−0.3, +0.9] | **+0.2** |
| CWp confusion from mean profile | +2.2 | +0.3 | +0.1 | +0.1 |
| CWn normalised confusion | +2.3 | +0.3 | +0.0 | +0.0 |
| CWnS CWn + winner-safe | +1.6 | +0.2 | −0.1 | −0.1 |
| WS winner-safe LcPg8 | +1.8 | +0.0 | −0.0 | −0.0 |
| CWS CW + winner-safe | +1.2 | +0.2 | −0.0 | −0.0 |
| PC pairwise coupling | +3.2 [+2.6, +4.0] | +0.0 | +0.0 | +0.0 |

Rule (largest minimum ≥ +0.3): **nothing selected**; no real-set confirmation run.

Notes:
- Every arm gains on Context; on VOC / COCO (about 1.5–2 listed classes per photo) every arm is within ±0.3 of gm10.
- Confusion weighting keeps most of the Context gain while moving the VOC / COCO gate least (CW gate on own class
  VOC 0.741 vs cur 0.745 vs LcPg8 0.728); it is the best-balanced arm (min +0.2) but misses the +0.3 bar.
- The pooled dev did not show LcPg8's real-set losses (dev +0.1 / +0.2 vs real −0.2 / −0.3 on VOC / COCO), so dev
  cannot separate "no loss" from "small loss" on VOC / COCO at this size.
- Pairwise coupling suppresses hardest (gate on other listed classes 0.35 → 0.15) and has the largest Context gain.
