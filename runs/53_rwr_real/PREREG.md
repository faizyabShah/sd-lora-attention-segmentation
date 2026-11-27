# Run 53: run 52's walk with restart on the real benchmarks (pre-registration)

Committed before the full capture; the 3-item-per-column smoke (`jc_real44/rwr53_smoke`) only checked that the chain
runs and its numbers are not used. Driver: `scripts/jc_rwr53.py`. Cluster (SLURM); every compared map comes from this
capture. Paper 2's frozen method is not changed by this run.

## 1. Question

Run 52 confirmed on 50 fresh COCO train2017 photos that replacing V0 with a random walk with restart on sharpened
self-attention (C2) improves our maps (+0.038 [+0.020, +0.051]). Does it transfer to run 44's real benchmarks?

## 2. Items, pass, seed (run 44's, unchanged)

| Column | Classes | Photos | Primary items |
|---|---:|---:|---:|
| PASCAL VOC 2012 val | 20 | 1,409 | 1,947 |
| PASCAL Context val | 59 | 5,104 | 22,691 |
| COCO-Object (val2017 minus the Section 136 set) | 80 | 4,571 | 9,816 |

- One SD 1.5 pass per item, t = 100, noise seed 0, "A photograph of a {word}", run 44's words and profiles.
- Seeds: uL (MK4-LR, γ = 1) and u- (no gate).
- VOC val was seen in development (runs 32–37); COCO val2017's VOC classes in runs 40–42. PASCAL Context was not.
- Smoke check: this capture's uL|V0 matches run 44's saved maps to 7e-4.

## 3. Maps (from the same pass)

- **V0** (ours, frozen): two head-wise steps of the 64 × 64 self-attention, head mean.
- **RWR** (run 52's C2, frozen; no setting changed): the same layer's attention at temperature 0.6,
  r = Σ_{n=1..60} 0.95ⁿ Hₜⁿ s, head-wise, head mean.
- Read-out: min-max, fixed 0.55 (raw, primary); DenseCRF R2 at 0.55 (secondary).

## 4. Decision

**Primary:** RWR − V0 with the uL seed, raw 0.55, class-macro mIoU, 2,000-sample paired photo bootstrap, per column.
- A column **helps** if the 95% interval is above 0, and **hurts** if it is below 0.
- RWR **transfers** if at least 2 of the 3 columns help and none hurts.

**Secondary (descriptive):**
- the same contrast with DenseCRF;
- the contrast without the gate;
- the gate's effect with RWR;
- RWR vs NERVE and iSeg (run 44's outputs, same items);
- small (< 5%) and not-small items;
- the VOC and non-VOC classes on Context and COCO.

A transfer does not change the paper by itself: replacing V0 in paper 2 is a separate decision for Faiz.
