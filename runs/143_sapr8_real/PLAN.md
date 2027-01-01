# Run 143: SApr8 on the full real sets — OWNER EXCEPTION (registered 2027-01-01, before capture)

SApr8 (run 141: gate propagated one step over the word's self-attention graph, rescaled to the gate's range, plus
LcPg8's presence-weighted listed-word suppression in the competition) was selected on dev but FAILED its registered fresh
test (Context +3.3, VOC −0.1, COCO +0.7; rule > 0 on each). Run 142 showed its dev gain comes mainly from LcPg8.
Faiz asked for the full real-set run anyway ("Yes, full real run"). This is an owner exception, not a registered
promotion; adoption stays the owner's call and the failed fresh test is reported alongside.

Sets: run 139's real sets (VOC val 1,449 → 1,409 with listed classes, COCO val 4,571, Context val 5,104), class list given,
isg decoder. One capture (`code/xg143.py`) with arms `cur` (= gm10; smoke check on 3 VOC photos: bit-identical to run
139's gm10 maps), `LcPg8`, `SApr8`. Scorer `code/xrs143.py` (standard mIoU, classes + background, paired bootstrap 2,000).

Primary: SApr8 − cur per set. Also reported: SApr8 − iSeg given, cur − iSeg given, LcPg8 − cur. Reading: SApr8 counts as
better than gm10 only if SApr8 − cur > 0 with the 95% CI above 0 on every set; anything else is a report, not a change.
