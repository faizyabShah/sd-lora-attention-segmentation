# Run 139 component ablation (descriptive)

Requested by the owner on 2026-12-31 after the full real-set result. Descriptive only:
no selection and no change to the frozen method (gm10, isg decoder, K = 1).

One new capture (xr4.py) of all arms on the same real sets (VOC val 1,409, COCO 4,571,
Context 5,104), so every comparison is within one capture. On the smoke images, base / cm10 / gm10
were bit-identical to the run 139 capture (xr3).

Arms (all K = 1, isg decoder unless noted):
- base_nw (bgc): our single-prompt gated seed, no walk, our background class (gate-based)
- base: + iSeg walk (8, 0.015)
- mb: + joint-prompt seed, (single + joint)/2, both gated per module
- cm10: + per-pixel competition over listed words, no gate inside
- gm10: + gate inside the competition (the method)
- gb10: gm10 without the joint-prompt seed
- ug: cm10 with ungated seeds (no gate anywhere, isg decoder)
- gm10_nw: gm10 without the walk

Reported: additive ladder base_nw bgc -> base bgc -> base isg -> mb -> cm10 -> gm10, and
leave-one-out from gm10 (gb10, mb, ug, gm10_nw, gm10 bgc). Paired-image bootstrap, 2,000
resamples, standard mIoU (classes + background). Ladder gains depend on order; leave-one-out
gains are reported with them.
