# Run 57: run 54's D1 on the real benchmarks (pre-registration)

Committed before the full capture. The 3-item-per-column smoke (`jc_real44/d157_smoke`) only checked that the chain
runs; its numbers are not used. Driver: `scripts/jc_d157.py` (run 53's driver, with RWR replaced by D1). Cluster
(SLURM); every compared map comes from this capture. Paper 2's frozen method is not changed by this run.

## 1. Question

D1 is a walk with restart on the mean of the 3 decoder 64 × 64 self-attention layers. It was confirmed on 80 fresh
VOC / Context / COCO train photos in run 56 (+0.025 [+0.013, +0.037]); pooled over 160 fresh photos it gives +0.020. Does
it transfer to run 44's real benchmarks?

**These benchmarks are on their second use.** Run 53 tested run 52's RWR on them (it did not transfer). D1 was designed
on train photos only; nothing in D1 was chosen from run 53's numbers, except that run 53's failure motivated run 54's
benchmark-domain lab.

## 2. Items, pass, seed (run 44's, unchanged)

| Column | Classes | Photos | Primary items |
|---|---:|---:|---:|
| PASCAL VOC 2012 val | 20 | 1,409 | 1,947 |
| PASCAL Context val | 59 | 5,104 | 22,691 |
| COCO-Object (val2017 minus the Section 136 set) | 80 | 4,571 | 9,816 |

One SD 1.5 pass per item: t = 100, noise seed 0, "A photograph of a {word}", run 44's words and profiles. Seeds: uL
(MK4-LR, γ = 1) and u- (no gate). Smoke check: this capture's uL|V0 matches run 44's saved maps to 2.4e-4.

## 3. Maps (from the same pass)

- **V0** (ours, frozen): two head-wise steps of up_blocks.3.attentions.2 attn1, head mean.
- **D1** (run 54, frozen; no setting changed):
  - G = the mean over up_blocks.3.attentions.0/1/2 attn1 of softmax(qkᵀ / (0.6 √d));
  - r = Σ_{n=1..60} 0.9ⁿ Gⁿ s, head-wise, head mean.
- Read-out: min-max, fixed 0.55 (raw, primary); DenseCRF R2 at 0.55 (secondary).

## 4. Decision (as run 53)

**Primary:** D1 − V0 with the uL seed, raw 0.55, class-macro mIoU, 2,000-sample paired photo bootstrap, per column.
- A column **helps** if the 95% interval is above 0, and **hurts** if it is below 0.
- D1 **transfers** if at least 2 of the 3 columns help and none hurts.

**Secondary (descriptive):**
- the same contrast with DenseCRF;
- the contrast without the gate;
- the gate's effect with D1;
- D1 vs NERVE and iSeg (run 44's outputs, same items);
- small (< 5%) and not-small items;
- the VOC and non-VOC classes on Context and COCO.

A transfer does not change the paper by itself: replacing V0 in paper 2 is a separate decision for Faiz.
