# Run 55: label-free per-item calibration lab (pre-registration)

Committed before any conf2 dump is read. Faiz asked for this lab (2026-11-28). Cluster. Paper 2's frozen method is not
changed by this run.

## 1. Why

In run 54, the per-item oracle threshold was worth +0.106 on dev, and the oracle cut tracked true object size
(ρ −0.44). Every label-free read-out tried (robust max, median, hysteresis, mass cut, Otsu, conductance sweep) failed.
The fixed 0.55 cut after min-max over-cuts large objects and under-cuts small ones.

## 2. Sets

- **Development:** run 54's dev and conf sets (160 photos, 422 items; VOC / Context / COCO train). Run 54's conf was
  scored once, for D1/D2, and is development data from now on.
- **Confirmation:** `conf2`, the next 80 photos in each pool after run 54's sets (27 VOC train, 27 Context train,
  26 COCO train2017; 221 items, 53 small). It is built and captured with `scripts/jc_lab54.py --set conf2`, is
  disjoint from dev and conf (checked), and uses the same exclusions as run 54.
- Pass, words and profiles: run 44's (one SD 1.5 pass, MK4-LR gate at γ = 1).

## 3. What may be tried (development only)

Per-item threshold or normalisation rules on V0 (frozen) and on run 54's D1. Inference must stay label-free: a rule may
use only the pass's attention, gates, maps and the photo.

A rule may have at most 3 global parameters fitted on the development labels, the same way the fixed 0.55 threshold
was chosen on labelled data. A fitted rule must be reported with its out-of-fold value: 5-fold by photo on
development.

## 4. Freeze and confirmation

At most 3 candidates are frozen in `runs/55_calib/FREEZE.md` (a commit) before conf2 is read, with every parameter
fixed. Conf2 is scored once (`scripts/lab55_conf.py`).

A candidate is **confirmed** if all of the following hold on conf2, vs `uL|V0` at 0.55 (class key (column, class),
class-macro mIoU, 2,000-sample paired photo bootstrap):
1. Δ ≥ +0.02 overall, Holm over the candidates (one-sided bootstrap p, α = 0.025);
2. point Δ ≥ 0 in each of VOC, Context and COCO;
3. not-small Δ ≥ −0.005.

D1 at 0.55 is reported on conf2 as a descriptive second test of run 54's lead.
