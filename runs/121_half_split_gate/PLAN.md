# Run 121: half-split gate profiles on the generated sets (exploratory)

Owner request (2026-12-29): "just for exploration, let's start a run with our current method for the gate for voc-sim and coco-cap are built from the other half of each set, just to test how that gate would work?"

Code: `scripts/jc_r121.py`. Work: `/home/shafa/sg_comp/jc_r121`. Logs: `/home/shafa/sg_comp/tmp/r121`.

## What changes

- **Method:** the adopted method (run 94 SD 1.5, as in run 118) is otherwise unchanged:
  - head-normalised MK4 gate, p5q1F recipe, gate source 8×8 + up_blocks.1 consensus;
  - seed at t100, R2 walk, guided filter, threshold 0.55.
- **Only the gate profiles change.** For an image in half H1 of a set, the profiles come from the images of half H2 of the same set, and the other way round. The halves are run 43's.
  - **Positives for word w:** other-half images generated for w. For each, take the top 5% of queries by w's attention.
  - **Negatives for word w:** other-half images generated for another class whose generation prompt does not mention w. For each, take the top 1% of queries by w's attention. Then apply the F filter at the median positive cosine and fit 4 centroids.
  - This mirrors run 43's H rule, with the caption check replaced by the prompt check.
- **Queries** are read in the same t100 pass as evaluation ("A photograph of a <word>"), at the four gate modules only.

## Arms

All arms come from one capture per image, so they are paired:
- `n`: no gate.
- `ours`: real-photo profiles from the run 117 reference photos, which is NEGATE.
- `half`: half-split profiles.

**Check:** the `n` and `ours` seeds must reproduce run 118's capture on the first 5 images.

## Reported, fixed before any score

- **Columns:** mIoU at 0.55 after R2 + guided filter, on:
  - VOC-Sim (490);
  - COCO-Cap (707), split into word in prompt and word not in prompt.
- **Contrasts:** `half − ours`, `half − n` and `ours − n`, with a paired image bootstrap (2000).
- **Status:** exploratory and descriptive.
  - The half-split profiles are fitted on images from the evaluated set (in-domain), unlike the paper's protocol.
  - Nothing is promoted, and the paper is unchanged unless the owner decides otherwise.
  - Words with no positive in the other half fall back to no gate; their count is printed in the eval logs.
