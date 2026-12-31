# Run 140: what the gate does in the multi-class method, and gate changes (registered 2026-12-31, before scoring)

Owner request: analyse the gate (positives, negatives) in the adopted multi-class method (protocol 145, gated competition
`gm10`) and try to improve it. Everything else in gm10 is fixed: only the gate changes, and it is used where gm10 uses it
(seed, joint column, competition). One noise draw, isg decoder, standard mIoU (classes + background).

Code: `code/xg140.py` (capture). The `cur` arm reproduces run 139's dev gm10 (max diff ≤ 0.0015 on 4 smoke images).

## Arms
Diagnostic (use ground truth, never a method): `oG` perfect gate (true area fraction), `oP` in-image true positive
profile, `oN` in-image true negatives (4 centroids of off-class queries), `oPN` both.

Label-free candidates:
- `L` other listed words' profiles added as negatives
- `IN` in-image negatives: mean query of pixels each other listed word wins under cur (pre-walk, > 0.5)
- `IP` profile = (reference profile + mean query of pixels the word wins) / 2
- `INP` IN + IP
- `g2`, `g8` sigmoid gain 2 / 8 (current 4)
- `JQ` mean of the single-prompt gate and the same gate on the joint-prompt pass's queries

## Sets
Dev (run 139's dev sets, train images): Context `dev`, VOC `v13`, COCO `coco_dev` (200 each).
Fresh confirmation (captured now, scored only after the selection is committed): Context `conf2`, COCO `coco_conf2`
(both never scored), VOC `vconf` (run 139's VOC fresh set; never used to choose a gate). VOC train has no unused images.

## Selection (dev)
Among the label-free arms, pick the one with the largest minimum gain over `cur` across the three dev sets. It is
selected only if that minimum is ≥ +0.3 mIoU; otherwise nothing is selected and run 140 reports the diagnosis only.

## Confirmation (fresh)
The selected arm passes if its gain over `cur` is > 0 on each of the three fresh sets. Passing leads to a full real-set
run (VOC val, COCO val2017, Context val) vs gm10 and iSeg, registered separately. Adoption is the owner's call.

## Diagnostics reported
Per arm: gate AUC (true class pixels vs other listed classes' pixels; vs unlisted / background), mean gate on the true
class, and the most-leaked class pairs; oracle arms give the headroom left in the gate (perfect gate; positives vs negatives).

## Amendment 1 (2026-12-31, after round 1 selected nothing; before any round 2 scoring)

Round 1 showed the positives are the bottleneck and that `L` helps Context but lowers separation from the rest.
Round 2 arms (`code/xg140b.py`; positive fits `code/xpk140.py` on the same reference photos, current profile reproduced
to 6e-8):
- `mo10` profile = mean of each reference photo's top-10% queries (current: top 5%)
- `P2`, `P4` gate = max over 2 / 4 positive prototypes (centroids of the top-5% queries), current negatives
- `Lmin` suppress-only listed negatives: min(current gate, pairwise gate vs each other listed word's profile)
- `P4Lmin`, `mo10Lmin` combinations
Same dev sets, same selection rule (largest minimum gain over `cur`, needs ≥ +0.3), same fresh test; fresh sets
still unscored.

## Amendment 2 (2026-12-31, after round 2 selected nothing; before any round 3 scoring)

Round 2 (`dev_round2.txt`): broader / multi-prototype positives give nothing (min −1.5 to −0.1); listed-word suppression
again helps Context (+3.8 to +4.3) and costs VOC / COCO (−0.3 to −2.6). Leaking pairs all have profile cosine 0.85–0.97,
so similarity cannot pick them; every leak list fits "the larger region (grass, table, platform, sofa) spills onto the
smaller object on it" (as run 69: stuff words pulled to the foreground thing).
Round 3 arms (`code/xg140c.py`):
- `Lmin` (repeat), `Lc` Lmin gate in the competition only, `Lg2` pairwise gain 2
- `LA` area-asymmetric suppression: word j is suppressed by listed word i only if j's current gate area > i's
- `LAc` LA in the competition only
- `S32` gate consensus over 8+up16 plus the three 32-res up modules
Same dev sets, same rule (largest minimum gain over `cur`, needs ≥ +0.3), same fresh test; fresh sets still unscored.

## Amendment 3 (2026-12-31, after round 3 selected nothing; before any round 4 scoring)

Round 3 (`dev_round3.txt`): `Lc` (suppression in the competition only) Context +3.2, VOC −0.1, COCO +0.6 (min −0.1);
area-asymmetric `LA` and the 32-res gate `S32` are worse. Round 4 refines Lc only (`code/xg140d.py`):
`Lc` (repeat), `Lch` competition gate = (cur + Lmin) / 2, `Lcg2` / `Lcg1` pairwise gain 2 / 1, `LcJQ` JQ gate everywhere
plus Lc on it. Same dev sets, same rule (needs min ≥ +0.3), same fresh test. This is the last dev round of run 140: if
nothing passes, run 140 closes with the diagnosis and the fresh sets stay unscored.

## Amendment 4 (2026-12-31, owner request after closing; before any scoring of these arms or the fresh sets)

**(a) Owner exception: fresh test of `Lcg2`.** Lcg2 missed the dev rule (min +0.2 < +0.3); the owner asked for its fresh
test anyway. This is an exception, not a registered promotion, and is reported as such. Fresh sets: Context `conf2`,
COCO `coco_conf2`, VOC `vconf`. Lcg2 passes if its gain over `cur` is > 0 on each of the three.

**(b) Round 5: fixes to Lcg2 (dev).** Lcg2's suppression acts wherever another listed word's profile wins, even where
that word is absent, which removes true object pixels (gate on own drops). Arms (`code/xg140e.py`):
`Lcg2`, `Lcg3` (pairwise gain 3), `LcPg2` / `LcPg4` / `LcPg8` presence-weighted suppression: listed word i suppresses j
only where i's own gate is high, suppression = min(gate_j, pairwise_ji + 1 − gate_i), pairwise gain 2 / 4 / 8.
Selection on the dev sets as before: largest minimum gain over `cur` among Lcg3 / LcPg2 / LcPg4 / LcPg8, needs ≥ +0.3.
The selected arm is confirmed on the same three fresh sets (gain > 0 on each). Fresh scoring of round 5 arms happens only
after the dev selection is committed; until then only `cur` and `Lcg2` are scored on the fresh sets.

## Amendment 5 (2026-12-31, owner: "work more on the positives before we test LcPg8"; before any round 6 scoring)

Round 6 (`code/xg140f.py`; raw reference positives saved by `code/xpk140r.py`). Positive changes, each used for the
gate everywhere (seeds, joint column, competition) and with LcPg8's suppression on top:
- `RP8` retrieval positives: per word and module, the 25% of the word's reference positive queries most similar to this
  photo's top-10% gated-attention pixels; profile = their mean (reference knowledge, matched to this photo's appearance)
- `RPc` RP without the suppression (isolates the positives)
- `TP8` profile = (reference + this photo's top-5% gated-attention pixels) / 2
- `WP8` profile = (reference + pixels the word wins in LcPg8's final walked, decoded map) / 2
- `LcPg8` and `cur` in the same capture.
Selection on the dev sets: largest minimum gain over `cur` among RP8 / RPc / TP8 / WP8, needs ≥ +0.3 (gains vs LcPg8
reported too). Confirmation of a selected arm: NEW fresh sets Context train `conf3` and COCO train `coco_conf3` (200 each,
disjoint from every earlier set, drawn only if needed) plus VOC `vconf` (its `cur` / Lcg2 scores were seen in amendment 4;
disclosed). Pass: gain over `cur` > 0 on each.

## Amendment 6 (2026-12-31, after round 6 selected nothing; before any round 7 scoring)

In-photo positives (WP) help Context but raise the gate on the background. Round 7 adds in-photo background negatives
(`code/xg140g.py`), all with LcPg8's suppression: `WP8` (repeat), `B8` negatives += 2 centroids of pixels LcPg8's final map
calls background, `WPB8` WP + B, `WP25B8` positives weight 0.25 + B. Same selection rule (vs `cur`, needs min ≥ +0.3) and
the same confirmation as amendment 5.

## Amendment 7 (2026-12-31, owner: test LcPg8 after the positives work; before scoring LcPg8 on any fresh set)

**Owner exception: fresh test of `LcPg8`** (presence-weighted competition suppression, gain 8; round 5 dev
+3.1 / −0.1 / +0.9, below the +0.3 rule). Maps come from the round 5 capture (`xg140e`, same capture as `cur`) on Context
`conf2`, COCO `coco_conf2`, VOC `vconf`; their `cur` and Lcg2 scores were already seen (amendment 4), LcPg8's were not.
Criterion (proposed by Claude, owner exception): gain over `cur` > 0 on Context and COCO, and ≥ −0.3 on VOC (no loss;
most VOC photos list 1–2 classes, so little to suppress). The strict reading (> 0 on all three) is reported too.
A pass leads to a full real-set run vs gm10 and iSeg, registered separately; adoption is the owner's call.
