# Run 98: SD 3.5 Medium read-outs (ConceptAttention-style), no gate (pre-registered 2026-12-17, before any run 98 map is scored)

## Why

Runs 95 and 96 read SD 3.5's seed from the joint attention map: each image token's attention to the word's text keys. That gave
SD 3.5 ungated −0.056 vs SD 1.5 ungated on the three real sets. Run 97 found that SD 3.5's features are only slightly weaker
than SD 1.5's (class AUC 0.869 vs 0.885). So the seed read-out, not the model, may be the problem.

ConceptAttention (Helbling et al., ICML 2025) reports that MMDiT models (Flux, SD 3.5) segment better when the map is read in the
attention **output** space. Its recipe:

1. Run extra *concept* tokens through the text stream. They attend to the image (and to each other), but the image does not
   attend to them, so the generated features do not change.
2. Score each image token's attention output against each concept's output (dot product).
3. Take a softmax across the concepts.

Run 95 tried only a stripped-down version (`cs`): a raw dot product with the prompt's own word-token outputs, with no separate
concept stream and no softmax across concepts. It scored 0.016–0.044 below the attention map on dev. Steps 1 and 3 were never
tested. The owner asked to test read-outs on SD 3.5 (weights on disk, V100s fit) before any other backbone (Flux etc.).

## What is tested (`scripts/jc_sd98.py`, on run 95 / 96 code)

Same as run 96 stage 1: dev94 (1460 items), noise seed 0, walk g12-23 / τ 0.6 / α 0.9 (R2 re-seeding), guided filter,
threshold 0.55, class-macro mIoU, mean of the four dev columns. **No gate anywhere.** Resolution 512 only (run 96's best
arms were all 512).

**Concept stream.** After the prompt's 154 text tokens, the content-token embeddings of each concept word are appended (taken
from the cached encoding of "A photograph of a ⟨concept⟩": its CLIP-copy and T5-copy tokens). An attention mask makes image and
prompt tokens ignore them; concept tokens attend to image and concept tokens. The image stream is therefore identical to a
pass without concepts (checked in the smoke test).

**Concept sets** (fixed lists, no labels):
- `k0`: the query word only (raw score, no softmax).
- `k1`: the query word + "background" (softmax).
- `k2`: the query word + 12 generic background words: background, sky, wall, floor, ground, grass, tree, water, road, building,
  ceiling, field (softmax). A word equal to the query word is dropped. Caveat: several are PASCAL Context class names; `k1` is
  the clean variant, and the eval reports both if they differ (see below).

**Read-out spaces:**
- `ao`: attention outputs before the output projection, dot product (ConceptAttention's score, pre-projection).
- `ap`: attention outputs after the output projections (image `to_out`, text `to_add_out`), dot product.
- `hs`: block output hidden states (residual stream), cosine similarity; softmax temperature 0.1 for `k1` / `k2`.

Each concept's vector is the mean of its tokens' vectors in the chosen encoder copy (`clip`, `t5`, `both`). Per block: score
(→ softmax over concepts for `k1` / `k2`, query word's channel), min-max, mean over the block group.

**Grid (eligible, 216 arms):** space {ao, ap, hs} × concepts {k0, k1, k2} × tokens {clip, t5, both} × blocks {b9, b7-11,
b12-22, b0-22} × noise level σ {0.25, 0.4}. Block 23 is excluded (its text stream has no output projection or block output).

**Reference A (not eligible):** run 96's best attention-map seed, `r512|s0.25|tn-clip|b9`, recomputed in the same capture.
**Diagnostic (not eligible):** `ap.k2-both` at σ 0.25 for every single block 0–22 (per-block profile).

## Selection (dev94, once)

- **W** = the eligible arm with the best dev score.
- **ALT** = the best eligible arm of the other family (softmax `k1`/`k2` if W is `k0`, else `k0`); it shows what the softmax
  across concepts adds.
- **K1** = the best eligible `k1` arm, evaluated only if W uses `k2` (checks the Context-word caveat).
- Dev W − A with a paired bootstrap is reported (descriptive).

## Evaluation (once, VOC / Context / COCO-Object val, VOC-Sim, COCO-Cap; same items as run 96)

Rows: A, W, ALT (and K1 if needed), seed-only versions of A and W, SD 1.5 no gate and SD 1.5 NEGATE (adopted, run 94 capture),
NERVE. Threshold 0.55 for every row.

**Primary:** W − A, mean over VOC / Context / COCO-Object (same capture). Passes if the bootstrap 95% lower bound is > 0
("an output-space read-out helps SD 3.5").

**Secondary:** W − SD 1.5 no gate (adopted), same mean. Passes if the lower bound is > 0 ("SD 3.5 with this read-out beats
SD 1.5 before any gate"). Also reported: the fraction of the ungated gap closed, (W − A) / (SD 1.5 no gate − A).

**Pre-registered recommendation (owner decides):**
- Primary passes and W closes at least half the ungated gap → recommend a Flux run with the same read-out, then the gate.
- Primary passes but closes less than half → report; Flux optional.
- Primary fails → the published read-out does not explain the gap for our task; report it as tested.

Everything else is descriptive.
