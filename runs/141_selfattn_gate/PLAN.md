# Run 141: self-attention in the gate (owner idea; registered 2026-12-31, before scoring)

Owner: "why can't we use self attention in the gating? to make sure that we gate within the object almost fully and not
outside of it at all?" Run 140 judged the gate pixel by pixel. Here the gate of each listed word is made object-coherent
with the photo's own self-attention graph A2 (the graph iSeg's walk uses, from the word's single-prompt pass), inside the
adopted method gm10 (protocol 145). Everything else as gm10; the new 64-res gate is used in the competition and, area
down-sampled, as the per-module seed / joint-column gate.

Arms (`code/xg141.py`, one capture; `cur` = gm10, `LcPg8` = run 140 round 5):
- `SAp` one propagation step: G' = A2 · G (attention-weighted mean of the gate over the pixels each pixel attends to;
  rows of A2 sum to 1, so the gate's scale is kept)
- `SAp2` two steps
- `SAw` iSeg's walk (8, 0.015) on the gate, rescaled to the gate's max
- `SAx` support: G' = sqrt(G · A2 G) (a pixel keeps its gate only if the region it attends to agrees)
- `SAseg` one gate value per self-attention segment (16 spherical k-means segments of the rows of the mean graph)
- `SAp8` SAp for the seeds and SAp on LcPg8's suppressed gate for the competition

Dev sets: Context `dev`, VOC `v13`, COCO `coco_dev` (as runs 139–140). Selection: largest minimum gain over `cur` among
the six SA arms, needs ≥ +0.3 mIoU (isg decoder). Confirmation of a selected arm on NEW fresh train sets: Context `conf3`
(seed-2026 shuffle [600:800]) and COCO `coco_conf3` (200 new train2017 images disjoint from all earlier sets), drawn only
if needed, plus VOC `vconf` (its `cur` score was seen in run 140; no unused VOC train images remain). Pass: gain over `cur`
> 0 on each. A pass leads to a full real-set run, registered separately; adoption is the owner's call.

## Amendment 1 (2026-12-31, after round 1 selected nothing; before any round 2 scoring)

Round 1: self-attention improves the gate's ranking (AUC vs rest up on all sets) but lowers its level. Round 2 keeps the
level (`code/xg141b.py`): `SApr` / `SAp2r` one / two propagation steps rescaled to the word's own gate range (min / max),
`SAxr` support rescaled, `SAmax` max(G, A2·G), `SAx` repeat, `SApr8` SApr + LcPg8. Same dev sets, same rule (largest
minimum gain over `cur`, needs ≥ +0.3), same fresh test. Last dev round of run 141.

## Fresh sets drawn (2026-12-31, after SApr8's selection was committed, before any fresh capture)
Context `conf3` = seed-2026 shuffle [600:800] (200 images, mean 4.5 classes; disjoint from Context dev / conf / conf2;
7 of its photos are also in the VOC-task set `voc_conf`). COCO `coco_conf3` = next 200 train2017 images after `coco_conf2`
in the same shuffle (mean 1.9 classes; disjoint from all earlier COCO sets; replay of the earlier sets verified).
Builders: `code/make3.py`, `code/make_coco3.py`.
