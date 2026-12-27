# Run 111: where SD 2.1's gate is weak (diagnostic, pre-registered before any number)

Code: `scripts/jc_sd111.py`. Work: `/home/shafa/sg_comp/jc_sd111`. Logs: `/home/shafa/sg_comp/tmp/r111`. Owner asked for this run on 2026-12-27 ("Run the diagnostic").

## Why

- **SD 2.1 NEGATE is 0.030 below SD 1.5 NEGATE on the real sets.** Without the gate the two match, so the gap is the gate: SD 2.1's gate adds about half of SD 1.5's gain.
- **Already ruled out:**
  - the gate's design (run 94);
  - spatial smoothing (run 109);
  - where the gate reads its features (run 110).
- **What this run does:** like run 102 for Flux, it swaps the gate's parts for oracle parts built from ground truth. That shows which part is weak.
- **What stays fixed:** each backbone's run 94 choice. The gate formula, modules and consensus are the same as the method's.

## Gate variants (dev94, 1460 items; SD 2.1 and SD 1.5)

| Variant | Positive | Negatives |
|---|---|---|
| method | profile mean (reference photos) | profile clusters (reference photos) |
| oP | this photo's in-mask tokens, mean | profile clusters |
| oN | profile mean | this photo's out-of-mask tokens within the word's top-20% attention, 4 clusters |
| oPN | oracle | oracle (in-sample separability bound) |
| perfect | the gate is the mask fraction (headroom) | |
| none | ungated | |

**Measures:**
- dev mIoU per variant (run 94 scoring);
- the share of perfect-gate headroom each variant reaches;
- pixel AUC, in-mask vs out-of-mask tokens, on all tokens and on the word's top-30% "active" tokens:
  - of the consensus gate;
  - of the method and oPN gates at every module below 64 × 64.

**Check:** the method variant must reproduce the stored run 94 dev maps.

## Readings, fixed in advance (descriptive; nothing is promoted)

1. **Features or profiles.** Compare oPN consensus AUC (active tokens) between the backbones.
   - Within 0.02 of SD 1.5: SD 2.1's features can separate objects from false activations as well as SD 1.5's, and the weak part is the profiles.
   - Lower by more than 0.02: SD 2.1's representation itself limits the gate.
2. **Which profile part.** On SD 2.1, compare the dev mIoU gain over the method for oP and oN.
   - The variant with the larger gain names the bottleneck: positives (oP) or negatives (oN).
   - Read it against the same pattern on SD 1.5.
3. **Better modules.** Rank SD 2.1's modules by oracle AUC on active tokens. If any module outside `up_blocks.1` (the gate's current modules) is more than 0.02 above them, the gate reads the wrong layers.
4. **What follows.** The next pre-registered run targets the part named here. If no part stands out, report SD 2.1's ceiling with the current gate family.

## Order

1. dev: SD 2.1 and SD 1.5, 2 GPU shards each.
2. score.
3. report.

A smoke test on a few items runs first; its numbers are plumbing only.
