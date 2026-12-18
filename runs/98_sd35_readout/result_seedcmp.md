# Run 98 follow-up: seed maps before the walk, SD 3.5 vs SD 1.5 (`scripts/jc_d98c.py`, descriptive)

No gate, no guided filter, class-macro mIoU. "best thr" = best threshold per set chosen on the same data (in-sample, upper bound
on calibration). SD 3.5 from run 98's capture (W = output-space seed, A = attention-map seed); SD 1.5 from run 94's capture
(adopted settings). Same items in every column.

| Set | SD 3.5 W seed @0.55 (best thr) | SD 3.5 A seed @0.55 (best thr) | SD 1.5 seed @0.55 (best thr) | SD 1.5 after walk + filter @0.55 |
|---|---|---|---|---|
| PASCAL VOC | 0.533 (0.547) | 0.415 (0.556) | 0.338 (0.561) | 0.649 |
| PASCAL Context | 0.328 (0.330) | 0.249 (0.334) | 0.191 (0.325) | 0.377 |
| COCO-Object | 0.365 (0.368) | 0.357 (0.370) | 0.339 (0.420) | 0.483 |
| VOC-Sim | 0.635 (0.708) | 0.469 (0.712) | 0.312 (0.697) | 0.715 |
| COCO-Cap | 0.561 (0.591) | 0.397 (0.578) | 0.331 (0.580) | 0.661 |

At each set's best threshold the three seeds are about level (VOC, Context, generated) and SD 1.5's is better on COCO (+0.05).
The fixed-0.55 advantage of W is mostly calibration. SD 1.5's walk adds +0.09–0.15; SD 3.5's walk adds much less.
