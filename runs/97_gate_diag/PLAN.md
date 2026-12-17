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

## Addendum (2026-12-17, written after the main result and before this check is computed)

**Main result.** None of the three pre-registered readings held:

- SD 3.5's prompt drift is smaller than SD 1.5's (0.010 vs 0.017).
- A − B is +0.003 for SD 3.5 vs +0.005 for SD 1.5.
- A at SD 3.5's best block is only 0.016 below SD 1.5's.

So prompt dependence does not explain the gate's failure, and SD 3.5's features carry nearly as much class information.

**Follow-up check (`spec`).** The gate's negative profiles are the top 1% tokens of an absent word's seed map. If that map lands on whatever object is present, the negatives profile real objects, and the gate suppresses true objects.

**Method.** For each photo, compute the adopted seed map for its own word and for a different VOC word (absent from the photo):

- SD 1.5: r8-16-64, t 100.
- SD 3.5: run 96's seed (tn, CLIP tokens, block 9, σ 0.25).

**Reported:**

- the map's object-vs-background AUC;
- the share of the map's top-1% tokens (on the gate grid) that lie on the photo's object.

**Reading.** "Absent words land on the object" if SD 3.5's absent-word AUC exceeds SD 1.5's by ≥ 0.05, or its absent-word top-1%-on-object share exceeds SD 1.5's by ≥ 0.10. This check is descriptive.
