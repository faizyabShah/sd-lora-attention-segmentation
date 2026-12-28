# Lab 116: cheap changes to the adopted SD 1.5 NEGATE, and a size-switched gate sharpness (exploratory → lab confirmation)

Owner asked (2026-12-28) to look at the method from other angles with short labs. All screening is on development photographs
(dev94: VOC train, Context train, COCO train VOC classes, COCO train 30 dev classes; 1460 items). No evaluation benchmark is used.

## Screens already run (in-sample, dev94; `lab116.py`, `lab116b.py`; aggregates `agg.py`, `aggb.py`)

Class-macro mIoU difference vs the adopted method (inc), VOC / Context / COCO VOC cl. / COCO 30 dev cl.:
- post-walk gating ×g^0.5: −0.9 / −0.2 / −1.2 / −0.5; ×g: −3.4 / −1.1 / −3.9 / −1.4
- re-seeding only inside the gate (hard / soft): −0.6 / +0.8 / −0.3 / +0.5; +0.0 / +0.5 / −0.4 / −0.2
- graph columns gated: −3.0 / −0.5 / −3.6 / +1.8
- flip TTA +0.3 / +0.5 / +0.2 / +0.2; second noise draw +0.1 / +0.5 / −0.5 / −0.9; both +0.4 / +0.5 / −0.5 / −0.1
- seed from low-res modules only: −3.4 / +0.2 / −4.3 / +4.1; 64×64 modules weighted 0.5: −1.7 / +0.7 / −1.7 / +2.9
- gate exponent γ 1.5 / 2 / 3: −1.2 / +1.6 / −0.5 / +1.5; −2.4 / +2.2 / −1.4 / +3.0; −7.3 / +2.6 / −4.7 / +3.2
- per-item oracle threshold (headroom only): +6.6 / +5.9 / +6.0 / +6.3

Per-item switching rules over 7 label-free signals × 8 variants × 9 quantiles × 2 sides (in-sample, ~1000 rules): the best
family is "γ = 2 when the ungated low-res seed is compact" (signal `low_frac` = fraction of 64×64 cells with min-max
ungated low-res seed ≥ 0.5): consistent across quantiles 0.3–0.6 (mean +1.0 to +1.1), e.g. q0.4: −0.2 / +1.1 / +0.6 / +2.6.

## Confirmation (registered here before any confirmation score)

Items: `lab116c/items.json` — COCO train photos disjoint from every earlier lab/dev/run set and from the profile photos
(150 photos VOC classes, 250 photos 30 dev classes; held-out 30 classes excluded), plus VOC train (lab113vtall, 1104 photos)
and Context train (lab113ct, 250 photos; held-out-30 names dropped), all image-disjoint from dev94.

Variants: inc (adopted), γ 2. Rule (fixed thresholds from dev94 quantiles of `low_frac`):
- **Primary R40:** γ 2 if low_frac < 0.0681, else γ 1.
- Secondary R30 (< 0.0510), R50 (< 0.0859), and always-γ2 (descriptive).

Score: class-macro mIoU at 0.55 with the guided filter, per group (VOC, Context, COCO VOC cl., COCO 30 dev cl.).
**Primary passes** if the mean of the four group differences R40 − inc has a 95% image-bootstrap lower bound > 0 and no group
is below −0.5. Passing makes it a candidate for a registered run on the evaluation benchmarks; adoption is the owner's call.
