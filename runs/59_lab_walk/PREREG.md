# Run 59: lab to refine D1 and look for new label-free ideas (pre-registration)

Committed before any lab score. Paper 2's method (D1, Section 140) is not changed by this run unless a candidate is confirmed here and then passes a separate pre-registered run on the real benchmarks.

## 1. Sets

- **Development: dev + conf + conf2 of runs 54–56** (240 photos, 643 items).
  - All three have already been scored against D1: conf and conf2 each once, in the confirmations of runs 54 and 56.
  - From now on they are development photos only.
  - Dumps: `jc_lab54/{dev,conf,conf2}/dump`.
- **Confirmation: conf3**, 80 fresh photos drawn the same way.
  - 27 VOC train, 27 Context train, 26 COCO train2017.
  - They continue each shuffle after conf2, with the same exclusions as run 54.
  - conf3 is drawn and captured now, but none of its maps is computed or scored before the freeze.

## 2. Reference and lab

- **Reference:** D1 (paper 2's method) with our gated seed.
  - V0 and run 52's RWR are reported beside it.
- **Lab:** in-sample on the development photos, adaptive, not evidence. Directions:
  - the walk's graph: which and how many layers, including encoder and 32×32 layers lifted to 64×64; symmetric and doubly-stochastic normalisation; degree or hub correction (dividing by the walk's stationary mass);
  - combining the walk with the gate after propagation, or with the seed's own support;
  - competing walks (target vs other prompt tokens or vs a background seed);
  - graphs from other features (values, outputs) instead of attention;
  - anything new the diagnosis suggests.
- **Diagnosis:** where D1 still fails, by column, size, wrong object vs extent, and precision vs recall.

## 3. Freeze and confirmation

- **Freeze:** at most 3 candidates in `runs/59_lab_walk/FREEZE.md` (a commit), with all settings fixed, chosen from the centre of a plateau rather than its maximum.
- **Confirmation:** conf3 is scored once.
- **A candidate is confirmed if all of the following hold:**
  1. Δ vs D1 ≥ +0.015 overall, and its one-sided paired-bootstrap p < 0.025 after Holm over the candidates;
  2. its point Δ ≥ 0 in each of the 3 columns;
  3. its not-small Δ ≥ −0.005.
- **After confirmation:** a confirmed candidate would go to the real benchmarks in a separate pre-registered run, which would be their third use; this will be stated.
- **If nothing is frozen:** conf3 stays fresh.

## Note added 2026-11-29 (after labs 01-04, before any conf3 score)

conf3 is used by run 61 (size-switched temperature, `runs/61_size_switch/PREREG.md`). A run 59 candidate (e.g. lab 04's area-gated competitor subtraction, +0.014 in-sample) would need another fresh set to be confirmed.
