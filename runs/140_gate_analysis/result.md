# Run 140 result: CLOSED, no gate change selected or confirmed (diagnosis only)

## Round 1 (dev; PLAN.md) — no arm selected

mIoU, isg decoder, gm10 pipeline with only the gate changed; [95% paired bootstrap CI] vs `cur`. Full output: `dev_round1.txt`.

| Arm | Context dev | VOC v13 | COCO dev | min |
|---|---|---|---|---|
| cur (gm10) | 50.0 | 79.0 | 53.4 | |
| oG perfect gate (oracle) | +26.6 [+22.6, +28.0] | +11.3 [+8.1, +13.6] | +16.3 [+12.3, +17.2] | |
| oP true in-photo positives (oracle) | +21.1 [+17.5, +22.5] | +6.9 [+4.5, +8.9] | +8.6 [+6.2, +10.1] | |
| oN true in-photo negatives (oracle) | +13.1 [+9.8, +14.7] | +3.0 [−0.3, +5.3] | +5.8 [+3.6, +7.1] | |
| oPN both (oracle) | +22.8 | +7.2 | +11.1 | |
| L listed negatives | +3.8 [+2.6, +5.3] | −0.7 [−1.6, +0.1] | −0.4 [−0.9, +1.1] | −0.7 |
| IN in-image negatives | +1.1 | −0.2 | −1.3 | −1.3 |
| IP in-image positives | +0.1 | −0.9 | −0.5 | −0.9 |
| INP | −0.0 | −1.2 | −1.7 | −1.7 |
| g2 | −1.2 | −0.7 | +0.3 | −1.2 |
| g8 | −0.1 | +0.4 | −1.0 | −1.0 |
| JQ joint-pass gate | +0.2 [−0.1, +0.4] | +0.3 [−0.0, +0.8] | +0.1 [−0.1, +0.6] | +0.1 |

Rule (min ≥ +0.3): nothing selected. Fresh sets stay unscored.

Diagnosis (gate AUC, true class vs other listed classes / vs rest; cur): Context 0.88 / 0.87, VOC 0.96 / 0.97, COCO 0.90 / 0.94.
Mean gate on the true class only 0.61 / 0.75 / 0.68. The positives are the main bottleneck (oP closes most of the oracle
gap; the reference profile is the mean of each photo's top-5% most-attended queries). Most-leaked pairs are co-occurring
classes: platform→train, dining table→plate/food, grass→cow/horse, road↔sidewalk, chair↔sofa, sink↔toilet, cup→bowl.
L raises AUC vs other listed classes (0.88→0.93 Context) but lowers AUC vs the rest (0.97→0.96 VOC, 0.94→0.91 COCO).

## Rounds 2–4 (amendments 1–3) — no arm selected

Gain over `cur` (mIoU, isg; [95% CI] where useful). Full output: `dev_round2.txt` … `dev_round4.txt`.

| Arm | Context dev | VOC v13 | COCO dev | min |
|---|---|---|---|---|
| mo10 broader positives (top 10%) | +0.2 | −1.5 | −1.4 | −1.5 |
| P2 / P4 positive prototypes | +1.5 / +0.1 | −0.1 / −2.6 | −0.1 / −0.9 | −0.1 / −2.6 |
| Lmin suppress-only listed negatives | +3.8 [+2.6, +5.1] | −0.7 | −0.3 | −0.7 |
| P4Lmin / mo10Lmin | +4.3 / +4.2 | −2.4 / −2.6 | −0.9 / −1.2 | −2.6 |
| Lg2 (Lmin, pairwise gain 2) | +3.3 | −0.4 | +0.0 | −0.4 |
| LA area-asymmetric suppression | +2.5 | −0.0 | −1.0 | −1.0 |
| LAc (LA in the competition only) | +2.3 | −0.2 | −0.2 | −0.2 |
| S32 gate + 32-res modules | −1.0 | −3.2 | −1.6 | −3.2 |
| Lc Lmin in the competition only | +3.2 [+2.2, +4.2] (repeat +3.1) | −0.1 | +0.6 | −0.1 |
| Lch competition gate (cur + Lmin)/2 | +1.7 | +0.0 | +0.5 | +0.0 |
| **Lcg2** Lc with pairwise gain 2 | +1.9 [+1.1, +2.8] | +0.2 [−0.3, +0.7] | +0.7 [+0.1, +1.5] | **+0.2** |
| Lcg1 Lc with pairwise gain 1 | +0.1 | +0.3 | +0.7 | +0.1 |
| LcJQ | +3.1 | −0.1 | +0.6 | −0.1 |

Best minimum +0.2 (Lcg2) < +0.3: nothing selected; per amendment 3 run 140 closes and the fresh sets (Context conf2,
COCO coco_conf2, VOC vconf) stay unscored.

## What we learned about the gate
- Headroom is large: a perfect gate adds +26.6 / +11.3 / +16.3 (Context / VOC / COCO dev).
- Positives are the bottleneck: this photo's true positive profile alone recovers +21 / +7 / +9. Reference positives
  are each photo's top-5% most-attended queries; broadening them (10%) or splitting them into prototypes does not help,
  and positives estimated from our own predictions (IP) do not either.
- Leaks are co-occurring pairs (grass→cow, table→plate/food, platform→train, chair↔sofa, sink↔toilet); their profiles
  are highly similar (cosine 0.85–0.97).
- Suppressing a word where another listed word's profile wins is worth +3 to +4 on Context; applied inside the
  competition only and softened (gain 2) it is positive on all three dev sets (+1.9 / +0.2 / +0.7) but below the bar.

## Amendment 4 results

**(a) Lcg2 fresh test (owner exception): FAILED.** Gain over `cur` (`fresh_lcg2.txt`):
Context conf2 +3.0 [+1.4, +4.1], VOC vconf +0.3 [−0.4, +1.0], COCO coco_conf2 −0.4 [−0.8, +0.8]. Needs > 0 on all three.

**(b) Round 5 (dev; `dev_round5.txt`): nothing selected.**

| Arm | Context dev | VOC v13 | COCO dev | min |
|---|---|---|---|---|
| Lcg2 (repeat) | +1.9 | +0.2 | +0.7 | +0.2 |
| Lcg3 | +2.8 | −0.1 | +0.7 | −0.1 |
| LcPg2 presence-weighted, gain 2 | +2.3 | −0.0 [−0.1, +0.1] | +0.4 | −0.0 |
| LcPg4 | +3.0 [+2.1, +4.0] | −0.0 [−0.2, +0.1] | +0.7 [+0.1, +1.5] | −0.0 |
| LcPg8 | +3.1 [+2.1, +4.1] | −0.1 [−0.3, +0.2] | +0.9 [+0.2, +1.8] | −0.1 |

Presence weighting does what it was meant to: VOC becomes neutral (most VOC photos list 1–2 classes, so there is little
to suppress) while Context keeps +3. But no arm reaches +0.3 on VOC, and Lcg2's fresh COCO result (−0.4) shows the COCO
dev gain does not reliably carry over. Fresh sets not scored for round 5 arms.

## Round 6 (amendment 5; `dev_round6.txt`): positives — nothing selected

| Arm | Context dev | VOC v13 | COCO dev | min | vs LcPg8 (Ctx / VOC / COCO) |
|---|---|---|---|---|---|
| LcPg8 | +3.1 | −0.1 | +0.9 | −0.1 | |
| RP8 retrieval positives | +2.2 | −1.8 | −0.2 | −1.8 | −0.9 / −1.7 / −1.1 |
| RPc (no suppression) | −0.8 | −1.7 | −0.7 | −1.7 | |
| TP8 top-5% in-photo positives | +1.6 | −2.7 | −0.6 | −2.7 | −1.5 / −2.6 / −1.5 |
| WP8 final-map in-photo positives | +4.7 [+3.1, +5.8] | −0.6 | +0.6 | −0.6 | +1.6 / −0.5 / −0.3 |

In-photo positives raise the gate on the true class (VOC 0.75 → 0.86) but also on the rest (0.32 → 0.36): AUC vs rest
falls. Retrieval positives rank better on Context / COCO (AUC vs rest 0.871 → 0.896 RPc) but lower the gate overall.

## Round 7 (amendment 6; `dev_round7.txt`): in-photo background negatives — nothing selected

| Arm | Context dev | VOC v13 | COCO dev | min | vs LcPg8 (Ctx / VOC / COCO) |
|---|---|---|---|---|---|
| LcPg8 | +3.1 | −0.1 | +0.9 | −0.1 | |
| WP8 (repeat) | +4.7 | −0.6 | +0.6 | −0.6 | +1.6 / −0.5 / −0.3 |
| B8 background negatives | +0.3 | −1.5 | +0.1 | −1.5 | −2.7 / −1.4 / −0.7 |
| WPB8 WP + background negatives | +2.6 | −0.0 | +1.0 | −0.0 | −0.5 / +0.0 / +0.1 |
| WP25B8 | +1.7 | −0.3 | +1.1 | −0.3 | −1.3 / −0.2 / +0.2 |

Background negatives fix WP's background leak (gate on the rest 0.36 → 0.18 on VOC) but take away its Context gain.
No positive-side change (7 label-free variants, rounds 6–7) improves on LcPg8 across the three sets.

## Amendment 7: LcPg8 fresh test (owner exception) — FAILED

Gain over `cur` (`fresh_lcpg8.txt`): Context conf2 +3.5 [+1.9, +4.9], VOC vconf +0.3 [−0.8, +1.9],
COCO coco_conf2 −0.8 [−1.4, +0.7]. Fails both the exception criterion (COCO must be > 0) and the strict one.

Like Lcg2 (COCO −0.4 fresh), the COCO dev gain of listed-word suppression does not carry to fresh COCO photos; the
Context gain does (+3.0 / +3.5 fresh). Run 140 ends with gm10 unchanged.
