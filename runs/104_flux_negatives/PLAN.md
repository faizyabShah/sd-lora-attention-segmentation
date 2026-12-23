# Run 104: are the gate's negatives the problem on Flux? (exploratory diagnostic, written 2026-12-23 before any run 104 number)

## Why

Run 103 failed: better layers and cleaner positives did not make the label-free gate work on Flux. Run 102's label prototypes
reach a high-seed AUC of 0.80–0.83 on Flux. They differ from the gate in two ways:

- **Positives:** true object tokens of other dev items of the class, vs the gate's profile from COCO photos.
- **Negatives:** real false activations (high seed, off the object) of other dev items, vs the gate's absent-word maps.

Run 103 changed the positives and the layers but kept the negatives. The owner said "Yes, test negatives" on 2026-12-23.

## What is measured (label-using, dev94[::2], 730 items; nothing here is a method choice)

**The score.** For each gate layer, we take the gate score s(u) for every image token u. We report its AUC among high-seed
tokens (ungated seed ≥ 0.4), object vs not object. This is run 102's measure of the gate's actual job.

The score has MK4's form: `jc_sd93.g_multi(u, positive, negatives, gain 4)`. With no negatives it is cos(u, positive).

**The 2 × 3 cells:**

| | no negatives | real false activations (FA) | absent-word centroids (AW) |
|---|---|---|---|
| **true object (L)** | L | L + FA (≈ run 102's upper bound) | L + AW |
| **label-free profile (P)** | P | P + FA | **P + AW = the gate used** |

- **L and FA** are leave-one-out means over the other dev items of the same class: object tokens, and high-seed
  off-object tokens (run 102's stage 1 sums).
- **P and AW** are the fitted profile and its K = 4 negative centroids.

**Gate layers.**

- **Flux:**
  - run 103's blocks d14, d16, d18 and s0 (q and o), with positives `seed` or `walk` and fit F or N;
  - run 101's blocks d3, d8, d13, d18, s9 and s28 (q, raw), fit N or F.
- **SD 1.5:** the 8 × 8 and 16 × 16 cross-attention modules with run 94's head-feature MK4 fits (the paper gate). We use
  their query features at the first gate step (run 102's dump). L and FA are computed in the same head-normalised space.

**Similarity diagnostics, per item and layer:**

- cos(FA, nearest AW centroid): do the absent-word negatives look like real false activations?
- cos(L, FA): how close the false activations are to the object.
- cos(P, L): how close the label-free profile is to the true object.

## Readings, fixed now

| Outcome | Reading |
|---|---|
| On Flux, L + AW is far below L + FA, but close to it on SD 1.5 | The negatives are the bottleneck on Flux. Next: label-free negatives closer to real false activations. |
| On Flux, P + FA is far below L + FA | The positives (profile) are also a bottleneck. |
| Both are close to L + FA on Flux | The gap is in how positives and negatives combine. |

"Far below" means a gap of ≥ 0.05 AUC (mean over the layers of the chosen run 103 / run 101 gates). Everything is
descriptive. A fix needs its own pre-registered run.

## Compute

- Flux: one forward per dev item on renyi (about 1 s each, 2 shards), reusing run 102's scan sums and seeds.
- SD 1.5: run 102's feature dump on any GPU, no model needed.
