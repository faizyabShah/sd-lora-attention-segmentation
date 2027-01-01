# Run 142: selective self-attention in the gate (owner idea; registered 2027-01-01, before scoring)

Owner: "maybe the self attention should have been used a bit cleverly and not as raw by using everything in the self
attention range? ... like the top 5% activations we use for class profile, and then in their self attention
neighbourhood the 5% more?" Run 141 propagated each word's gate over every pixel's whole attention row (dense). Here
only the strongest attention is used. Everything else is gm10 (protocol 145). The new 64-res gate is used in the
competition and, area down-sampled, as the per-module seed / joint-column gate (as run 141).

Per listed word: anchors = top-5% pixels of its gm10 gate; neighbourhood = top-5% pixels by the anchors' mean
self-attention (A2, the graph of iSeg's walk); region R = anchors + neighbourhood.

Arms (`code/xg142.py`, one capture; references cur = gm10, LcPg8 = run 140, SApr8 = run 141's selected arm):
- `NBf` fill: inside R the gate is raised to the anchors' mean gate; outside unchanged
- `NBfs` fill + fade: outside R the gate is scaled by (attention from R / median attention from R inside R), clipped to 1
- `NBg3`, `NBg3s` three growth rounds (each adds the top-5% new pixels by the region's mean attention), fill / fill + fade
- `NBs` NBfs with anchors = top-5% of gm10's gated competition map (gate × seed)
- `NBa` adaptive region: grow (top-5% new pixels per round, up to 12) while the added pixels' mean gate ≥ half the anchors'
  mean gate; then fill + fade
- `SPk` sparse propagation: each pixel = mean of the gate over its own top-5% attended pixels, rescaled to the gate's range
- `SPk8`, `NBfs8`, `NBa8` the same + LcPg8's listed-word suppression in the competition (as SApr8)

Smoke check (4 Context dev photos): cur, LcPg8, SApr8 bit-identical to run 141's capture.

Dev sets: Context `dev`, VOC `v13`, COCO `coco_dev` (as runs 139–141). Selection: largest minimum gain over `cur` among
the ten new arms (isg decoder), needs ≥ +0.3 mIoU. One dev round. A selected arm goes to a fresh test on NEW sets drawn
only if needed and only after the selection is committed: Context `conf4` (seed-2026 shuffle [800:1000]) and COCO
`coco_conf4` (next 200 train2017 images after `coco_conf3`), plus VOC `vconf` (reused: no unused VOC train images remain;
its cur score has been seen). Pass: gain over `cur` > 0 on each. A pass leads to a full real-set run, registered
separately; adoption is the owner's call. SApr8 is reported alongside for comparison only.
