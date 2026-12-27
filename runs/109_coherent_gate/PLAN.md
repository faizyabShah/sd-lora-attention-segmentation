# Run 109: object-coherent gate — SD 2.1 and SDXL vs SD 1.5 NEGATE

Pre-registered 2026-12-27, before any run 109 number. Code: `scripts/jc_x109.py`. Owner asked for SD 2.1 and/or SDXL results at least as
good as SD 1.5 NEGATE and gave the go-ahead to design, register and submit.

## Why (descriptive, from saved run 94 / 107 / 108 scores and dev maps)

- **Without the gate, SD 2.1 already matches SD 1.5 on test**: VOC 0.657 vs 0.649, Context 0.373 vs 0.377, COCO 0.495 vs 0.483.
  Per item it is ahead on large objects (VOC > 30 % of the image +0.046).
- **The gap is the gate, mostly on large objects.** Gate gain on objects covering > 10 % of the image: VOC SD 1.5 +0.13/+0.18,
  SD 2.1 +0.07/+0.08; Context +0.23/+0.28 vs +0.14/+0.16; COCO +0.16/+0.16 vs +0.08/+0.08. After the gate, SD 2.1 has more
  false negatives (VOC 0.155 vs 0.118, Context 0.227 vs 0.175 of the union): it removes object pixels. SDXL shows the same
  pattern (run 108 diagnosis: large Context items gain +0.13 vs +0.28; false-negative share 0.30 vs 0.18).
- **Hypothesis:** SD 1.5's gate reads coarse 8 x 8 + 16 x 16 queries; SD 2.1's reads only 16 x 16 (its 8 x 8 queries collapse,
  run 93/94), SDXL's reads 32 x 32. A finer, noisier gate punches holes into large objects. Making the gate object-coherent
  should recover the large-object gain without losing the background suppression.
- **Ruled out on dev94 (saved maps, exploratory):** mixing SD 2.1 and SDXL final maps (best weight 0.7/0.3: +0.004 over SD 2.1
  alone; 0.5/0.5 −0.026). SDXL drags the mix down, so "both" by ensembling is not pursued.
- Run 108 found no base-map lever for SDXL and no better gate source; the perfect-gate bound (+0.30 vs +0.06) says the gate is
  the limit.

## Design

For each backbone separately, the incumbent stays fixed and only the gate is transformed before it multiplies the seed:

- Incumbents: SD 2.1 = run 94 choice `t200|r16|up16|mk4|tg200|k4|g1|tau0.6|a0.9`; SD 1.5 = run 94 choice
  `t100|r8-16-64|8+up16|mk4|tg100|k4|g1|tau0.8|a0.8` (control); SDXL = run 107 choice (run 108 C + T5 seed gate, k8, γ 1).
- Gate transforms, applied to the 64 x 64 consensus gate (then area-resized to each seed module):
  - `pS`: area-pool to S x S and bilinear back (S = 16, 8, 4).
  - `wN`: N steps along the seed-step self-attention graph (head mean, row-stochastic), g ← P g (N = 1, 3, 10).
  - `fA`: floor A + (1 − A) g (A = 0.25, 0.5).
  - `p8+f0.25`, `w3+f0.25`.
- Each transform (and none) at gate power γ 1 and 2; plus half sigmoid gain for none, w3, p8. 25 gated arms + no gate.
- Same capture for all arms of a backbone; identity check: the incumbent must reproduce the stored run 94 / 108 dev map
  (max |diff| < 0.05, other GPU allowed) and is compared with the stored test capture on the first items.

## Selection (dev94, 1460 items: voc 425, coco 267, context 518, coco60d 250; no held-out classes)

Per backbone, run 94's rule: an eligible gated arm replaces the incumbent if its mean over the four columns (class-macro mIoU,
guided filter, 0.55) is ≥ +0.005 better, the photo-bootstrap 95 % lower bound of the difference is > 0, and no column is more than
0.010 below. The incumbent is itself a candidate (kept if nothing qualifies). Then the threshold on the chosen arm: the best on
0.30–0.70 replaces 0.55 only if ≥ +0.005 better.

## Evaluation (once)

VOC val, Context val, COCO-Object val2017 (run 44 primary items), VOC-Sim, COCO-Cap. Per backbone one capture with no gate,
incumbent NEGATE and run 109 NEGATE. SD 1.5 is captured only if its selection adopts a change (descriptive control); otherwise SD 1.5
run 94's saved capture is the reference for every comparison. Class-macro mIoU, guided filter; photo/image bootstrap 2000.

## Tests (mean over the three real sets)

| Test | Comparison | Pass if |
|---|---|---|
| **Primary A** | SD 2.1 NEGATE (run 109) − SD 1.5 NEGATE (run 94) | 97.5 % lower bound > −0.010 |
| **Primary B** | SDXL NEGATE (run 109) − SD 1.5 NEGATE (run 94) | 97.5 % lower bound > −0.010 |
| Secondary 1 | SD 2.1 run 109 − run 94 NEGATE (same capture) | 95 % lower bound > 0 |
| Secondary 2 | SDXL run 109 − run 107 NEGATE (same capture) | 95 % lower bound > 0 |
| Secondary 3/4 | SD 2.1 / SDXL gate gain (run 109) | 95 % lower bound > 0 |
| Descriptive | SD 1.5 run 109 − run 94 and SD 2.1 run 109 − SD 1.5 run 109 (only if SD 1.5 adopts) | — |
| Descriptive | gate gain by object size per backbone | — |

The run succeeds if either primary passes (Bonferroni: each at 97.5 %). SD 1.5 run 94 is the fixed paper method; it is not re-tuned
for the primary.

## Readings (fixed now)

| Outcome | Reading |
|---|---|
| Primary A passes | SD 2.1 NEGATE matches SD 1.5 once the gate is object-coherent. |
| Primary B passes | Same for SDXL. |
| Primaries fail, secondary 1 or 2 passes | The transform helps the backbone but does not close the gap. |
| Nothing adopted on dev for SD 2.1 / SDXL | Gate incoherence is not the cause (or not fixable by smoothing); the large-object gap remains. |
| SD 1.5 adopts and gains as much | The transform is a general gate fix, not a backbone fix; the backbone gap stays (descriptive). |
| Adopted on dev, secondary fails on test | No transfer from dev. |
