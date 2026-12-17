# Run 97: why the gate fails on SD 3.5 (diagnostic; pre-registered 2026-12-17, before anything is computed)

## Why

In runs 95 and 96, most of SD 3.5's gap to SD 1.5 came from the gate:

- Mean over the 3 real sets: −0.056 without the gate, −0.148 with it.
- On dev, every gated arm at full strength scored below no gate.

**Hypothesis.** In SD 3.5, a pixel's query features depend strongly on the prompt: the pooled text embedding modulates every block, and text and image tokens mix through joint attention. The gate's profiles of absent words come from passes with those words' own prompts, but at test time the same object is seen under another word's prompt. If the features move with the prompt, the profiles no longer match.

## Data and features (`scripts/jc_d97.py`)

**Photos.** dev94, restricted to classes with ≥ 4 photos, with at most 8 photos per class (seed 97). That gives 472 photos in 65 classes.

**Three passes per photo,** all with the prompt "A photograph of a ⟨w⟩" and the same noise:

- **own:** w = the photo's class word;
- **other:** w = a different VOC class word (seeded);
- **neutral:** w = "thing".

**Features.** Unit query vectors, raw and head-normalised.

- SD 1.5: t 100, 512 px, every cross-attention module below 64×64.
- SD 3.5: σ 0.25, 512 px (run 96's setting), image queries of every block.

## Measures

**Drift.** For the same token, 1 − cos(own vs other prompt), divided by 1 − cos of random token pairs under the own prompt. The same is computed for own vs neutral.

**AUC.** Object vs background tokens, scored by the cosine to a class prototype. The prototype is the mean object-token feature of the other photos of that class (leave one photo out).

- **A:** own-prompt prototype, own-prompt test.
- **B:** own-prompt prototype, other-prompt test. This is the gate's situation.
- **C:** neutral prompt for both. This is a fixed-prompt gate.

## Pre-registered comparison

SD 1.5's adopted gate modules (8×8 mid + up_blocks.1 16×16, averaged) are compared with SD 3.5's best single block by A, and with run 96's gate blocks (1, 4, 7, 10, 13, 16). Both feature types are reported.

**Readings:**

1. **Prompt dependence is the cause** if SD 3.5's A − B exceeds SD 1.5's by ≥ 0.05, and SD 3.5's drift is larger than SD 1.5's.
2. **A fixed-prompt gate is worth a run** if SD 3.5's C ≥ SD 3.5's A − 0.02, and C ≥ B + 0.03.
3. **SD 3.5's features carry less class information** if SD 3.5's A (best block) is ≥ 0.05 below SD 1.5's A. That points to stopping.

Readings 1 and 3 can both hold. Everything else is descriptive. No method is changed by this run.
