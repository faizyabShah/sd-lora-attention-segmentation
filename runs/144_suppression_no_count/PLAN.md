# Run 144: listed-word suppression without class-count rules (owner request; registered 2027-01-01, before scoring)

Run 143: LcPg8 (listed word i suppresses word j in the competition where i's gate is high and the pairwise j-vs-i gate
says "more like i") gains on Context val (+2.7) but loses on VOC val (−0.2) and COCO val (−0.3). Owner: no heuristics like
"suppression on only with 4+ classes"; test principled alternatives. All arms act in the competition only (seeds and
joint column keep gm10's gate), per gate module, then the usual consensus (`code/xg144.py`):

- `CW` confusion-weighted: i may suppress j only as much as j's gate is known to fire on i, c_ji = mean gate_j over i's raw
  top-5% reference pixels (run 117 reference photos, the pixels the profiles come from):
  gate_j ← min(gate_j, 1 − c_ji · gate_i · (1 − pairwise_ji)). `CWp`: c_ji from i's mean profile instead.
- `CWn` c normalised: (c_ji − j's mean rate on all other classes' reference pixels) / (j's rate on its own reference pixels −
  that mean), clipped to [0, 1]. `CWnS` CWn + winner-safe.
- `WS` winner-safe LcPg8: no suppression where j already has the highest raw gate of the listed words (only losers yield).
- `CWS` CW + winner-safe.
- `PC` pairwise coupling (Price et al. 1994): pairwise gates combined into a per-pixel share q_j; gate_j ← gate_j · q_j / max q.
- References: `cur` (gm10), `LcPg8`.

Smoke (4 Context dev photos): cur and LcPg8 bit-identical to run 142's capture. The confusion weights are small (raw c
0.17–0.45), so the CW arms move the gate far less than LcPg8; reported as is.

Dev (larger than before, all previously used train sets pooled per dataset): Context dev + conf + conf2 + conf3 (800),
VOC v13 + vconf (364), COCO coco_dev + coco_conf + coco_conf2 + coco_conf3 (800). Selection: largest minimum gain over
`cur` across the three pooled sets (isg), needs ≥ +0.3. Confirmation of a selected arm: the full real val sets (run 139's;
new arms never scored there; LcPg8's real result was seen and motivated this run). Pass: gain over gm10 > 0 on each set
(CIs reported). Adoption is the owner's call.
